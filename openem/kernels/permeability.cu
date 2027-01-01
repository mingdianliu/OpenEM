// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// Media whose permeability is not that of vacuum (openem/scene/permeability.py).
//
//   mu0 mu dH/dt + s H = -curl E      (s: the magnetic conductivity, ohm/m)
//
// This kernel runs at the end of the H step. update_h and the sources of the H step have then
// made H* = H + d, with d what a step adds in vacuum. With a = s dt / (2 mu0) and the loss taken
// half with the old and half with the new H,
//
//   H' = [(mu - a) H + d] / (mu + a) = keep prev + gain (H* - prev)
//
// where prev, the H from before the step, is kept by the table. update_h does not change, in none
// of its variants, and a scene without such a medium never launches this kernel.
//
// A pair (comp, flat) appears once in the tables, so no two threads write the same value.
extern "C" __global__ void permeability_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ flat,      // (n,) flat indices in the layout of the fields
    const int* __restrict__ comp,      // (n,) 0/1/2
    const float* __restrict__ keep,    // (n,) (mu - a) / (mu + a)
    const float* __restrict__ gain,    // (n,) 1 / (mu + a)
    float* __restrict__ prev,          // (n,) H after the last step, zero at the start
    const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    float* Hp[3] = {Hx, Hy, Hz};
    float* h = &Hp[comp[t]][flat[t]];
    const float now = keep[t] * prev[t] + gain[t] * (*h - prev[t]);
    *h = now;
    prev[t] = now;
}

// The same for a permeability that depends on the frequency: with the magnetization M = sum 2 Re(P),
// each P a complex number with dP/dt = q P + r H, stepped as the polarization in dispersion.cu is
// (A - 1 and B of the trapezoidal rule),
//
//   mu (H' - H) + a (H' + H) + M' - M = d,      P' = A P + B (H + H')
//   H' = [(mu - a) H + d - w] / (mu + a + g),   w = sum 2 Re((A - 1) P + B H),  g = sum 2 Re(B) .
extern "C" __global__ void permeability_poles_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ flat, const int* __restrict__ comp,
    const float* __restrict__ keep,    // (n,) (mu - a) / (mu + a + g)
    const float* __restrict__ gain,    // (n,) 1 / (mu + a + g)
    float* __restrict__ prev,
    const int* __restrict__ ofs,       // (n + 1,) the poles of entry t are ofs[t] to ofs[t + 1]
    const float* __restrict__ am1_re, const float* __restrict__ am1_im,
    const float* __restrict__ b_re, const float* __restrict__ b_im,
    float* __restrict__ p_re, float* __restrict__ p_im,
    const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    float* Hp[3] = {Hx, Hy, Hz};
    float* h = &Hp[comp[t]][flat[t]];
    const float was = prev[t];
    const int lo = ofs[t], hi = ofs[t + 1];
    float w = 0.0f;
    for (int k = lo; k < hi; ++k) {
        const float pr = p_re[k], pi = p_im[k];
        const float dr = am1_re[k] * pr - am1_im[k] * pi + b_re[k] * was;
        p_re[k] = pr + dr;
        p_im[k] = pi + am1_re[k] * pi + am1_im[k] * pr + b_im[k] * was;
        w += 2.0f * dr;
    }
    const float now = keep[t] * was + gain[t] * ((*h - was) - w);
    for (int k = lo; k < hi; ++k) {
        p_re[k] += b_re[k] * now;
        p_im[k] += b_im[k] * now;
    }
    *h = now;
    prev[t] = now;
}
