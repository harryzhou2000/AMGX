// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "launch.h"
#include <error.h>
#include <cstdint>

namespace amgx { namespace block_matvec {

// One warp walks a BSR row. Consecutive groups own distinct output components.
template<int W>
__global__ void WarpRows(Product p)
{
    constexpr int lanes = W <= 2 ? 16 : W <= 4 ? 8 : W <= 8 ? 4 : W <= 16 ? 2 : 1;
    const unsigned lane = threadIdx.x % 32;
    const unsigned component = lane / lanes, k0 = lane % lanes;
    const size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row >= size_t(p.rows)) return;
    const unsigned active = __ballot_sync(0xffffffffu, component < W);
    if (component >= W) return;
    double sum = 0;
    for (int block = p.offsets[row]; block < p.offsets[row + 1]; ++block)
    {
        const double *a = p.values + (size_t(block) * W + component) * W;
        const double *x = p.x + size_t(p.columns[block]) * W;
#pragma unroll
        for (unsigned k = k0; k < W; k += lanes) sum = fma(a[k], x[k], sum);
    }
#pragma unroll
    for (int shift = lanes / 2; shift; shift /= 2)
        sum += __shfl_down_sync(active, sum, shift, lanes);
    if (k0 == 0)
    {
        const size_t i = row * W + component;
        p.y[i] = p.beta == 0 ? p.alpha * sum : fma(p.alpha, sum, p.beta * p.y[i]);
    }
}

// E[i] is a contiguous dense W x W block. No row/column identity arrays are read.
template<int W, bool Paired>
__global__ void DiagonalComponents(Product p)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(p.rows) * W) return;
    const double *a = p.values + i * W, *x = p.x + (i / W) * W;
    double sum = 0;
    if constexpr (Paired)
    {
#pragma unroll
        for (int k = 0; k < W/2; ++k)
        {
            const auto v = reinterpret_cast<const double2 *>(a)[k];
            const auto u = reinterpret_cast<const double2 *>(x)[k];
            sum = fma(v.x, u.x, sum);
            sum = fma(v.y, u.y, sum);
        }
    }
    else
    {
#pragma unroll
        for (int k = 0; k < W; ++k) sum = fma(a[k], x[k], sum);
    }
    p.y[i] = p.beta == 0 ? p.alpha * sum : fma(p.alpha, sum, p.beta * p.y[i]);
}

template<int W>
void launch(const Product &p, cudaStream_t stream)
{
    constexpr unsigned threads = 128;
    if (p.rows == 0) return;
    if (p.offsets)
        WarpRows<W><<<(size_t(p.rows) + 3) / 4, threads, 0, stream>>>(p);
    else
    {
        const unsigned blocks = unsigned((size_t(p.rows) * W + threads - 1) / threads);
        if constexpr (W % 2 == 0)
        {
            if (((reinterpret_cast<uintptr_t>(p.values) | reinterpret_cast<uintptr_t>(p.x)) % alignof(double2)) == 0)
            {
                DiagonalComponents<W,true><<<blocks, threads, 0, stream>>>(p);
                cudaCheckError();
                return;
            }
        }
        DiagonalComponents<W,false><<<blocks, threads, 0, stream>>>(p);
    }
    cudaCheckError();
}

} }
