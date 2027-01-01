// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// Ferrites in a static field (openem/scene/gyrotropy.py): one step of the magnetization, at the end of
// the H step, in three launches.
//
//   B = H + S,     S = sum over the ferrite of the two cells beside the H component of weight * M
//
// update_h and the sources of the H step have added to H what they add to B, so B is known before and
// after the step. gyrotropy_b sums the two for every H component, gyrotropy_m steps M in every cell, and
// gyrotropy_h takes the new S off. No other kernel changes, and a scene without a ferrite never launches
// these.
//
// A pair (comp, flat) appears once in the table, so no two threads write the same value.

extern "C" __global__ void gyrotropy_b(
    const float* __restrict__ Hx, const float* __restrict__ Hy, const float* __restrict__ Hz,
    const int* __restrict__ flat,      // (n,) flat indices in the layout of the fields
    const int* __restrict__ comp,      // (n,) 0/1/2
    const float* __restrict__ prev,    // (n,) H after the last step, zero at the start
    const float* __restrict__ s,       // (n,) S after the last step, zero at the start
    float* __restrict__ both,          // (n,) out: B before the step and after it, added
    const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const float* Hp[3] = {Hx, Hy, Hz};
    both[t] = Hp[comp[t]][flat[t]] + prev[t] + 2.0f * s[t];
}

// With b the mean of `both` over the two faces of a cell, x and y what M_u and M_v gain:
//
//   x + q_v y = -turn_v M_v + drive b_v,     y - q_u x = turn_u M_u - drive b_u
extern "C" __global__ void gyrotropy_m(
    const float* __restrict__ both,
    const int* __restrict__ faces,     // (m, 4) entries of `both`: below and above along u, then v; -1: 0
    const float* __restrict__ turn,    // (m, 2)
    const float* __restrict__ drive,   // (m,)
    const float* __restrict__ q,       // (m, 2)
    float* __restrict__ mag,           // (m, 2) M_u and M_v, zero at the start
    const int m)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    float b[2];
    for (int d = 0; d < 2; ++d) {
        const int lo = faces[4 * t + 2 * d], hi = faces[4 * t + 2 * d + 1];
        b[d] = 0.5f * ((lo < 0 ? 0.0f : both[lo]) + (hi < 0 ? 0.0f : both[hi]));
    }
    const float qu = q[2 * t], qv = q[2 * t + 1];
    const float cu = drive[t] * b[1] - turn[2 * t + 1] * mag[2 * t + 1];
    const float cv = turn[2 * t] * mag[2 * t] - drive[t] * b[0];
    const float over = 1.0f / (1.0f + qu * qv);
    mag[2 * t] += (cu - qv * cv) * over;
    mag[2 * t + 1] += (cv + qu * cu) * over;
}

extern "C" __global__ void gyrotropy_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ flat, const int* __restrict__ comp,
    float* __restrict__ prev, float* __restrict__ s,
    const int* __restrict__ ofs,       // (n + 1,) offsets into the next two
    const int* __restrict__ slot,      // which M
    const float* __restrict__ weight,
    const float* __restrict__ mag, const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float now = 0.0f;
    for (int k = ofs[t]; k < ofs[t + 1]; ++k) now += weight[k] * mag[slot[k]];
    float* Hp[3] = {Hx, Hy, Hz};
    float* h = &Hp[comp[t]][flat[t]];
    *h = *h + (s[t] - now);
    prev[t] = *h;
    s[t] = now;
}
