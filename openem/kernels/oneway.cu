// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// Planes that let waves of one direction out: the values of E on them (openem/oneway.py, whose
// Table explains every column).
//
// With E on the plane, F one node in front of it and a prime for the new values, a step is
//
//   Q" = 2 Q - Q_before - w Q + g (E + F)
//   E' = k1 F' + k2 E + k3 F - turn (Q" - Q)
//
// and each of the m terms of an entry takes another turn (Q" - Q) from E', with
//
//   Q" = 2 Q - Q_before - w Q + d (Q_before - Q) + g (E + F)
//
// No two entries of the table share a value on a plane, so no two threads write the same one.

// After the curl of the H step: the H of the last cells takes the E on the end of the domain,
// which the field arrays do not hold. One launch per axis, because the ends of two axes can meet
// at one H.
extern "C" __global__ void oneway_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ front, const int* __restrict__ h_comp,
    const float* __restrict__ h_factor, const int* __restrict__ axis,
    const float* __restrict__ old, const int of_axis, const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || axis[t] != of_axis || h_factor[t] == 0.0f) return;
    float* Hp[3] = {Hx, Hy, Hz};
    Hp[h_comp[t]][front[t]] += h_factor[t] * old[t];
}

// After everything else in the E step, for the entries start to start + n - 1. Those with a value
// of another plane in front of them come second.
extern "C" __global__ void oneway_e(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    const int* __restrict__ comp, const int* __restrict__ at, const int* __restrict__ front,
    const float* __restrict__ k, const float* __restrict__ pole,    // (3, total) each
    float* __restrict__ old, const float* __restrict__ old_front,
    float* __restrict__ q, float* __restrict__ q_before,
    const float* __restrict__ terms,                                // (3, m, total)
    float* __restrict__ more, float* __restrict__ more_before,      // (m, total) each
    const int m, const int start, const int n, const int total)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    t += start;
    float* Ep[3] = {Ex, Ey, Ez};
    float* e = Ep[comp[t]];
    const float now = q[t];
    const float after = 2.0f * now - q_before[t] - pole[t] * now
                      + pole[total + t] * (old[t] + old_front[t]);
    float value = k[t] * e[front[t]] + k[total + t] * old[t]
                + k[2 * total + t] * old_front[t] - pole[2 * total + t] * (after - now);
    q_before[t] = now;
    q[t] = after;
    for (int j = 0; j < m; ++j) {
        const int i = j * total + t;
        const float here = more[i], before = more_before[i];
        const float next = 2.0f * here - before - terms[i] * here
                         + terms[m * total + i] * (before - here)
                         + terms[2 * m * total + i] * (old[t] + old_front[t]);
        value -= pole[2 * total + t] * (next - here);
        more_before[i] = here;
        more[i] = next;
    }
    old[t] = value;
    if (at[t] >= 0) e[at[t]] = value;
}

// Last: keep the values in front of the planes for the next step.
extern "C" __global__ void oneway_keep(
    const float* __restrict__ Ex, const float* __restrict__ Ey, const float* __restrict__ Ez,
    const int* __restrict__ comp, const int* __restrict__ front,
    float* __restrict__ old_front, const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const float* Ep[3] = {Ex, Ey, Ez};
    old_front[t] = Ep[comp[t]][front[t]];
}
