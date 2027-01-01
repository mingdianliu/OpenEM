// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// Faces that are partly in a conductor (openem/scene/conformal.py); those with a loss are in surface.cu.
//
// Faraday's law over the part A of a cell face that lies outside the conductor, with the E of
// every edge stored as its average over the whole edge:
//
//   mu0 A dH/dt = -curl E      (A between 0 and 1: the part of the face)
//
// This kernel runs at the end of the H step. update_h and the sources of the H step have then
// made H* = H + d, with d what the step adds to a whole face, and the face is to have
// H' = H + d / A. With the H from before the step, which the table keeps (prev),
//
//   H' = H* + (1/A - 1) (H* - prev)
//
// update_h does not change, in none of its variants, and a scene whose conductors all follow
// the grid never launches this kernel.
//
// A pair (comp, flat) appears once in the table, so no two threads write the same value.
extern "C" __global__ void conformal_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ flat,      // (n,) flat indices in the layout of the fields
    const int* __restrict__ comp,      // (n,) 0/1/2
    const float* __restrict__ gain,    // (n,) 1/A - 1
    float* __restrict__ prev,          // (n,) H after the last step, zero at the start
    const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    float* Hp[3] = {Hx, Hy, Hz};
    float* h = &Hp[comp[t]][flat[t]];
    const float now = *h + gain[t] * (*h - prev[t]);
    *h = now;
    prev[t] = now;
}
