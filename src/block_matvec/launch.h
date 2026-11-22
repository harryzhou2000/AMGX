// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cuda_runtime.h>

namespace amgx { namespace block_matvec {

// A null row-offset pointer denotes an explicitly supplied dense block diagonal.
// Indices in the sparse case are zero-based and refer to the whole local vector.
struct Product
{
    int rows;
    const int *offsets, *columns;
    const double *values, *x;
    double *y;
    double alpha, beta;
};

template<int Width>
void launch(const Product &product, cudaStream_t stream);

using Launcher = void (*)(const Product &, cudaStream_t);
enum class Operand { Sparse, Diagonal };
Launcher select(int policy, int width, int device, Operand operand, int rows, int blocks);

} }
