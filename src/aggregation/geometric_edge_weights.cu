// SPDX-License-Identifier: BSD-3-Clause
#include <aggregation/geometric_edge_weights.h>
#include <thrust_wrapper.h>
#include <cmath>
#include <climits>
#include <array>
#include <atomic>

namespace amgx
{
namespace aggregation
{

// Numeric reuse freezes topology, not its pre-setup ordering. Build this cache
// lazily from the actual retained CSR and R after setup has completed.
struct RetainedRAPContributors
{
    GeometryMatrix::IVector offsets, entries;
    std::array<const int *, 9> keys;
    int fine_rows, fine_nnz, coarse_rows, blocks;

    RetainedRAPContributors(const GeometryMatrix &A, const GeometryMatrix &Ac,
                           const int *groups, const int *rr, const int *rc, int count) :
        offsets(count + 1, 0),
        entries(A.get_num_nz() + (A.hasProps(DIAG) ? A.get_num_rows() : 0)),
        keys{{A.row_offsets.raw(), A.col_indices.raw(), A.hasProps(DIAG) ? A.diag.raw() : nullptr,
              Ac.row_offsets.raw(), Ac.col_indices.raw(), Ac.hasProps(DIAG) ? Ac.diag.raw() : nullptr,
              groups, rr, rc}},
        fine_rows(A.get_num_rows()), fine_nnz(A.get_num_nz()), coarse_rows(Ac.get_num_rows()), blocks(count) {}

    bool matches(const GeometryMatrix &A, const GeometryMatrix &Ac, const int *groups,
                 const int *rr, const int *rc, int count) const
    {
        const std::array<const int *, 9> current{{A.row_offsets.raw(), A.col_indices.raw(),
            A.hasProps(DIAG) ? A.diag.raw() : nullptr, Ac.row_offsets.raw(), Ac.col_indices.raw(),
            Ac.hasProps(DIAG) ? Ac.diag.raw() : nullptr, groups, rr, rc}};
        return keys == current && fine_rows == A.get_num_rows() && fine_nnz == A.get_num_nz() &&
            coarse_rows == Ac.get_num_rows() && blocks == count;
    }
};

// Keep keys with FP64 strengths. A matrix may reorder its own columns during setup.
struct GeometricEdgeWeights
{
    GeometryMatrix::IVector rows, cols;
    Vector<GeometryMatrix::TConfig> weights;
    mutable std::shared_ptr<const RetainedRAPContributors> numeric_map;

    explicit GeometricEdgeWeights(const GeometryMatrix &A) :
        rows(A.row_offsets), cols(A.col_indices), weights(A.get_num_nz()) {}
};

namespace
{
#include <aggregation/selectors/edge_weight_perturbation.h>

__device__ double selectorWeight(double value, int, int) { return value; }
__device__ float selectorWeight(float value, int row, int col)
{
    float delta = scaling_factor<float>() * hash_val(min(row, col), max(row, col)) / float(UINT_MAX);
    return value + delta * value;
}

__device__ int columnSlot(const int *cols, int first, int last, int col)
{
    for (int k = first; k < last; ++k)
        if (cols[k] == col) return k;
    return -1;
}

const int threads = 128;

void checkedSetup(cudaStream_t stream, const GeometryMatrix::IVector &failure)
{
    int invalid = 0;
    cudaError_t e = cudaMemcpyAsync(&invalid, failure.raw(), sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) FatalError(cudaGetErrorString(e), AMGX_ERR_INTERNAL);
    if (invalid)
        FatalError("Invalid aggregation strength or incompatible block CSR topology", AMGX_ERR_BAD_PARAMETERS);
}

// Materialize scalar edges in the active physical CSR order. Explicit diagonal
// and separate-diagonal storage both yield zero diagonal weight. The common
// case has identical column ordering and requires one comparison per edge.
template<class Output>
__global__ void gatherStrength(int n, const int *rows, const int *cols, const int *saved_rows,
                               const int *saved_cols, const double *saved, Output *out, int *failure)
{
    int row = blockIdx.x;
    if (row >= n) return;
    const int first = saved_rows[row], last = saved_rows[row + 1];
    for (int k = rows[row] + threadIdx.x; k < rows[row + 1]; k += blockDim.x)
    {
        const int col = cols[k];
        if (col == row) { out[k] = 0; continue; }
        const int slot = (k >= first && k < last && saved_cols[k] == col)
            ? k : columnSlot(saved_cols, first, last, col);
        const Output value = slot < 0 ? Output(0) : selectorWeight(static_cast<Output>(saved[slot]), row, col);
        if (!(value > 0) || !isfinite(value) || col < 0 || col >= n)
            atomicExch(failure, 1);
        out[k] = value;
    }
}

template<class Output>
void readStrength(const GeometryMatrix &A, Output *out, cudaStream_t stream)
{
    if (!A.geometric_edge_weights || !A.is_matrix_singleGPU())
        FatalError("weight_formula=2 requires attached single-device geometric strengths", AMGX_ERR_BAD_PARAMETERS);
    const GeometricEdgeWeights &g = *A.geometric_edge_weights;
    if (g.rows.size() != size_t(A.get_num_rows()) + 1 || g.cols.size() < g.weights.size())
        FatalError("Geometric graph no longer matches matrix rows", AMGX_ERR_BAD_PARAMETERS);
    GeometryMatrix::IVector failure(1, 0);
    if (A.get_num_rows())
    {
        gatherStrength<<<A.get_num_rows(), threads, 0, stream>>>(A.get_num_rows(), A.row_offsets.raw(),
            A.col_indices.raw(), g.rows.raw(), g.cols.raw(), g.weights.raw(), out, failure.raw());
        cudaCheckError();
    }
    checkedSetup(stream, failure);
}

// R lists the fine rows of a coarse row. Each coarse edge owns one reduction,
// so multiple fine faces between a pair accumulate in a reproducible order.
__global__ void sumCrossingEdges(int n, const int *cr, const int *cc, double *coarse,
                                 const int *rr, const int *rc, const int *group,
                                 const int *fr, const int *fc, const double *fine, int *failure)
{
    const int i = blockIdx.x;
    for (int k = cr[i] + threadIdx.x; k < cr[i + 1]; k += blockDim.x)
    {
        const int j = cc[k];
        double sum = 0;
        if (i != j)
        {
            for (int r = rr[i]; r < rr[i + 1]; ++r)
                for (int e = fr[rc[r]]; e < fr[rc[r] + 1]; ++e)
                    if (group[fc[e]] == j) sum += fine[e];
            if (!(sum > 0) || !isfinite(sum) || j < 0 || j >= n)
                atomicExch(failure, 1);
        }
        coarse[k] = sum;
    }
}

// One CTA owns a coarse block row, one lane owns a matrix component. Traverse
// the actual retained CSR; no hash, pattern rebuild, floating-point atomic, or
// temporary matrix. Both layouts accumulate intra-aggregate couplings onto
// the coarse diagonal; a separate fine diagonal contributes exactly once.
__global__ void refreshRAP(int b, const int *fr, const int *fc, const int *fd, const double *av,
                           const int *cr, const int *cc, const int *cd, double *cv,
                           const int *rr, const int *rc, const int *group, int *failure)
{
    const int i = blockIdx.x, ncomp = b*b;
    const int first = cr[i], last = cr[i+1];
    for (int k = first; k < last; ++k)
        for (int c = threadIdx.x; c < ncomp; c += blockDim.x) cv[ncomp*k + c] = 0;
    if (cd)
        for (int c = threadIdx.x; c < ncomp; c += blockDim.x) cv[ncomp*cd[i] + c] = 0;
    for (int p = rr[i]; p < rr[i+1]; ++p)
    {
        const int f = rc[p];
        if (fd)
            for (int c = threadIdx.x; c < ncomp; c += blockDim.x)
                cv[ncomp*cd[i] + c] += av[ncomp*fd[f] + c];
        for (int e = fr[f]; e < fr[f+1]; ++e)
        {
            const int j = group[fc[e]];
            if (j < 0) continue;
            const int k = (cd && i == j) ? cd[i] : columnSlot(cc, first, last, j);
            if (k < 0) { if (threadIdx.x == 0) atomicExch(failure, 1); continue; }
            for (int c = threadIdx.x; c < ncomp; c += blockDim.x)
                cv[ncomp*k + c] += av[ncomp*e + c];
        }
    }
}

// One thread owns one coarse block. Count, then fill in exactly the traversal
// order of refreshRAP: R row order, fine diagonal, fine CSR order. Integer
// prefix sums are setup-only; no numeric atomics or per-refresh lookups remain.
template<bool Fill>
__global__ void buildRAPContributors(int fine_rows, int coarse_rows, int blocks, int capacity,
    const int *fr, const int *fc, const int *fd, const int *cr, const int *cc, const int *cd,
    const int *rr, const int *rc, const int *group, int *offsets, int *entries, int *failure)
{
    const int i = blockIdx.x, first = cr[i], last = cr[i + 1];
    // Verify once at cache construction that no fine contribution is silently
    // lost. Negative aggregate IDs have the same skip semantics as refreshRAP.
    if (!Fill && threadIdx.x == 0)
        for (int p = rr[i]; p < rr[i + 1]; ++p)
        {
            const int f = rc[p];
            if (f < 0 || f >= fine_rows) { atomicExch(failure, 1); continue; }
            for (int e = fr[f]; e < fr[f + 1]; ++e)
            {
                if (fc[e] < 0 || fc[e] >= fine_rows) { atomicExch(failure, 1); continue; }
                const int j = group[fc[e]];
                if (j >= coarse_rows || (j >= 0 && !(cd && j == i) && columnSlot(cc, first, last, j) < 0))
                    atomicExch(failure, 1);
            }
        }
    for (int position = first + threadIdx.x; position < last + (cd ? 1 : 0); position += blockDim.x)
    {
        const int k = position == last ? cd[i] : position;
        const int j = position == last ? i : cc[k];
        if (k < 0 || k >= blocks || j < 0 || j >= coarse_rows) { atomicExch(failure, 1); continue; }
        // With separate diagonal storage, the native traversal accumulates
        // every intra-aggregate edge into cd[i], never a CSR diagonal slot.
        if (cd && position != last && i == j) continue;
        int cursor = Fill ? offsets[k] : 0;
        for (int p = rr[i]; p < rr[i + 1]; ++p)
        {
            const int f = rc[p];
            if (f < 0 || f >= fine_rows) continue;
            if (fd && i == j)
            {
                if (Fill)
                {
                    if (cursor < capacity) entries[cursor] = fd[f];
                    else atomicExch(failure, 1);
                }
                ++cursor;
            }
            for (int e = fr[f]; e < fr[f + 1]; ++e)
                if (fc[e] >= 0 && fc[e] < fine_rows && group[fc[e]] == j)
                {
                    if (Fill)
                    {
                        if (cursor < capacity) entries[cursor] = e;
                        else atomicExch(failure, 1);
                    }
                    ++cursor;
                }
        }
        if (!Fill) offsets[k] = cursor;
        else if (cursor != offsets[k + 1]) atomicExch(failure, 1);
    }
}

template<int B>
__global__ void gatherRAP(int blocks, const int *offsets, const int *entries, const double *av, double *cv)
{
    constexpr int group = 8, slots = (B * B + group - 1) / group;
    const int lane = threadIdx.x % group;
    for (int k = (blockIdx.x * blockDim.x + threadIdx.x) / group; k < blocks;
         k += gridDim.x * blockDim.x / group)
    {
        double sums[slots]{};
        for (int p = offsets[k]; p < offsets[k + 1]; ++p)
        {
            const int e = entries[p];
#pragma unroll
            for (int slot = 0; slot < slots; ++slot)
                if (lane + slot * group < B * B)
                    sums[slot] += av[size_t(e) * B * B + lane + slot * group];
        }
#pragma unroll
        for (int slot = 0; slot < slots; ++slot)
            if (lane + slot * group < B * B)
                cv[size_t(k) * B * B + lane + slot * group] = sums[slot];
    }
}

void refreshMappedRAP(const GeometryMatrix &A, GeometryMatrix &Ac, const int *groups,
                      const int *rr, const int *rc, int blocks, cudaStream_t stream)
{
    const auto &g = *Ac.geometric_edge_weights;
    auto map = std::atomic_load(&g.numeric_map);
    if (!map || !map->matches(A, Ac, groups, rr, rc, blocks))
    {
        auto built = std::make_shared<RetainedRAPContributors>(A, Ac, groups, rr, rc, blocks);
        GeometryMatrix::IVector failure(1, 0);
        buildRAPContributors<false><<<Ac.get_num_rows(), threads, 0, stream>>>(A.get_num_rows(), Ac.get_num_rows(),
            blocks, built->entries.size(), A.row_offsets.raw(), A.col_indices.raw(), A.hasProps(DIAG) ? A.diag.raw() : nullptr,
            Ac.row_offsets.raw(), Ac.col_indices.raw(), Ac.hasProps(DIAG) ? Ac.diag.raw() : nullptr,
            rr, rc, groups, built->offsets.raw(), built->entries.raw(), failure.raw());
        cudaCheckError();
        auto policy = amgx_thrust_get_allocator<decltype(built->offsets.begin())>(std::true_type{}).on(stream);
        amgx::thrust::exclusive_scan(policy, built->offsets.begin(), built->offsets.end(), built->offsets.begin());
        buildRAPContributors<true><<<Ac.get_num_rows(), threads, 0, stream>>>(A.get_num_rows(), Ac.get_num_rows(),
            blocks, built->entries.size(), A.row_offsets.raw(), A.col_indices.raw(), A.hasProps(DIAG) ? A.diag.raw() : nullptr,
            Ac.row_offsets.raw(), Ac.col_indices.raw(), Ac.hasProps(DIAG) ? Ac.diag.raw() : nullptr,
            rr, rc, groups, built->offsets.raw(), built->entries.raw(), failure.raw());
        cudaCheckError();
        checkedSetup(stream, failure);
        map = built;
        // Publication is safe even when detached matrix copies share geometric
        // strengths. Copies with different CSR storage build their own map.
        std::atomic_store(&g.numeric_map, map);
    }
    const int grid = std::min(65535, (blocks + 31) / 32);
    switch (A.get_block_dimy())
    {
        case 4: gatherRAP<4><<<grid, 256, 0, stream>>>(blocks, map->offsets.raw(), map->entries.raw(), A.values.raw(), Ac.values.raw()); break;
        case 5: gatherRAP<5><<<grid, 256, 0, stream>>>(blocks, map->offsets.raw(), map->entries.raw(), A.values.raw(), Ac.values.raw()); break;
        case 6: gatherRAP<6><<<grid, 256, 0, stream>>>(blocks, map->offsets.raw(), map->entries.raw(), A.values.raw(), Ac.values.raw()); break;
        case 7: gatherRAP<7><<<grid, 256, 0, stream>>>(blocks, map->offsets.raw(), map->entries.raw(), A.values.raw(), Ac.values.raw()); break;
    }
    cudaCheckError();
    // Match the existing refresh completion contract and keep a detached
    // shared cache alive through its queued device use.
    const cudaError_t complete = cudaStreamSynchronize(stream);
    if (complete != cudaSuccess) FatalError(cudaGetErrorString(complete), AMGX_ERR_INTERNAL);
}
}

size_t retainedRAPStorageBytes(const GeometryMatrix &A)
{
    if (!A.geometric_edge_weights) return 0;
    const auto map = std::atomic_load(&A.geometric_edge_weights->numeric_map);
    return map ? (map->offsets.capacity() + map->entries.capacity()) * sizeof(int) : 0;
}

void attachGeometricStrength(GeometryMatrix &A, const double *device_weights)
{
    auto g = std::make_shared<GeometricEdgeWeights>(A);
    const cudaStream_t stream = amgx::thrust::global_thread_handle::get_stream();
    // Validate and copy into the finished snapshot before replacing an existing attachment.
    GeometryMatrix::IVector failure(1, 0);
    if (A.get_num_rows())
    {
        gatherStrength<<<A.get_num_rows(), threads, 0, stream>>>(A.get_num_rows(), A.row_offsets.raw(),
            A.col_indices.raw(), A.row_offsets.raw(), A.col_indices.raw(), device_weights,
            g->weights.raw(), failure.raw());
        cudaCheckError();
    }
    checkedSetup(stream, failure);
    A.geometric_edge_weights = g;
}

void loadGeometricStrength(const GeometryMatrix &A, float *out, cudaStream_t stream) { readStrength(A, out, stream); }
void copyGeometricStrength(const GeometryMatrix &A, double *host_out, cudaStream_t stream)
{
    Vector<GeometryMatrix::TConfig> current(A.get_num_nz());
    readStrength(A, current.raw(), stream);
    if (current.size())
    {
        cudaError_t e = cudaMemcpyAsync(host_out, current.raw(), current.size() * sizeof(double), cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) FatalError(cudaGetErrorString(e), AMGX_ERR_INTERNAL);
    }
}

void coarsenGeometricStrength(const GeometryMatrix &A, GeometryMatrix &Ac, const int *groups,
                              const int *rr, const int *rc)
{
    auto g = std::make_shared<GeometricEdgeWeights>(Ac);
    const auto &fine = *A.geometric_edge_weights;
    const cudaStream_t stream = amgx::thrust::global_thread_handle::get_stream();
    GeometryMatrix::IVector failure(1, 0);
    if (Ac.get_num_rows())
    {
        sumCrossingEdges<<<Ac.get_num_rows(), threads, 0, stream>>>(Ac.get_num_rows(), g->rows.raw(),
            g->cols.raw(), g->weights.raw(), rr, rc, groups, fine.rows.raw(), fine.cols.raw(),
            fine.weights.raw(), failure.raw());
        cudaCheckError();
    }
    checkedSetup(stream, failure);
    Ac.geometric_edge_weights = g;
}

bool refreshRetainedCoarseValues(const GeometryMatrix &A, GeometryMatrix &Ac, const int *groups,
                                 const int *rr, const int *rc)
{
    if (!A.is_matrix_singleGPU() || A.get_block_dimy() != Ac.get_block_dimy() ||
        A.hasProps(DIAG) != Ac.hasProps(DIAG)) return false;
    const cudaStream_t stream = amgx::thrust::global_thread_handle::get_stream();
    const size_t coarse_blocks = Ac.values.size() / Ac.get_block_size();
    const size_t capacity = size_t(A.get_num_nz()) + (A.hasProps(DIAG) ? A.get_num_rows() : 0);
    if (Ac.get_num_rows() && Ac.geometric_edge_weights && A.get_block_dimy() >= 4 && A.get_block_dimy() <= 7 &&
        coarse_blocks > 0 && coarse_blocks < INT_MAX && capacity < INT_MAX)
    {
        refreshMappedRAP(A, Ac, groups, rr, rc, int(coarse_blocks), stream);
        return true;
    }
    GeometryMatrix::IVector failure(1, 0);
    if (Ac.get_num_rows())
    {
        refreshRAP<<<Ac.get_num_rows(), threads, 0, stream>>>(A.get_block_dimy(), A.row_offsets.raw(),
            A.col_indices.raw(), A.hasProps(DIAG) ? A.diag.raw() : nullptr, A.values.raw(),
            Ac.row_offsets.raw(), Ac.col_indices.raw(), Ac.hasProps(DIAG) ? Ac.diag.raw() : nullptr,
            Ac.values.raw(), rr, rc, groups, failure.raw());
        cudaCheckError();
    }
    checkedSetup(stream, failure);
    return true;
}
}
}
