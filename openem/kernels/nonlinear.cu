// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// Cells of nonlinear media (model.Nonlinearity), solved after the linear update.
//
// With u = scale * E in V/um, eps0 times
//
//   chi2 u^2 + chi3 u^3 + K(N) u,          K(N) = shift_e N^exp_e + shift_h N^exp_h
//
// comes on top of the linear polarization, and eps0 times (tpa u^3 + fca N u) on top of the
// current. The linear update of the step is A0 u* = R, with A0 = eps + g + sigma dt / (2 eps0) and
// R everything known: the old field, the curl of H, the poles, the sources. The new terms are
// discretized in the same way, the polarization as a difference and the current as the mean of
// the two ends of the step:
//
//   A0 u' + a3 u'^3 + chi2 u'^2 + (K' + s) u'  =  A0 u* + b3 u^3 + chi2 u^2 + (K - s) u
//   a3 = chi3 + tpa dt / 2,   b3 = chi3 - tpa dt / 2,   s = fca N dt / 2
//
// u is the field before the step and u' the one after it. It is solved by Newton's method for the
// change d = u' - u* that the new terms make: they are small against the linear ones, and in this
// form their rounding error is relative to themselves.
//
// The carriers are stepped from the middle of the last step to the middle of this one, around u:
//   dN/dt = gen u^4 - N / tau   =>   N <- keep N + add u^4.
// N is a double: over a step it loses the fraction dt / tau, about 1e-8, which a float does not
// see. K' uses the new N and K the last one.
//
// These cells are updated after every injection of the E step, as the tensor cells are, and before
// the poles of a dispersive medium take the new field. A scene without them never launches these
// kernels.

#define N_COEF 11     // a3, b3, fca dt / 2, keep, add, shift_e, shift_h, exp_e, exp_h, carriers, chi2

__device__ __forceinline__ float shift(const double* c, const double n)
{
    const float x = (float)n;
    if (x <= 0.0f) return 0.0f;
    float k = 0.0f;
    if (c[5] != 0.0) k += (float)c[5] * powf(x, (float)c[7]);
    if (c[6] != 0.0) k += (float)c[6] * powf(x, (float)c[8]);
    return k;
}

// Before update_e, while the E array holds the field before the step: keep it, as u.
extern "C" __global__ void nonlinear_pre(
    float* __restrict__ before,
    const float* __restrict__ Ex, const float* __restrict__ Ey, const float* __restrict__ Ez,
    const int* __restrict__ comp, const int* __restrict__ cell,
    const float scale, const int n_entry)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_entry) return;
    const float* E = (comp[e] == 0) ? Ex : ((comp[e] == 1) ? Ey : Ez);
    before[e] = scale * E[cell[e]];
}

// After every injection of the E step.
extern "C" __global__ void nonlinear_post(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    double* __restrict__ carriers,           // one per entry, or a single zero when none build up
    const float* __restrict__ before, const float* __restrict__ a0,
    const double* __restrict__ table, const int* __restrict__ which,
    const int* __restrict__ comp, const int* __restrict__ cell,
    const float scale, const float inv_scale, const int n_entry)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_entry) return;
    const double* c = table + N_COEF * which[e];
    float* E = (comp[e] == 0) ? Ex : ((comp[e] == 1) ? Ey : Ez);
    const float old = before[e];
    const float lin = scale * E[cell[e]];
    const float a3 = (float)c[0], a2 = (float)c[10];

    float plus = 0.0f, minus = 0.0f;         // K' + s  and  K - s
    if (c[9] != 0.0) {
        const double n0 = carriers[e];
        const double u2 = (double)old * old;
        const double n1 = c[3] * n0 + c[4] * u2 * u2;
        carriers[e] = n1;
        const float s = (float)(c[2] * n1);
        plus = shift(c, n1) + s;
        minus = shift(c, n0) - s;
    }
    float known = (float)c[1] * old * old * old + minus * old;
    if (a2 != 0.0f) known += a2 * old * old;
    float d = 0.0f;
    for (int i = 0; i < 5; ++i) {
        const float u = lin + d;
        float off = a0[e] * d + plus * u + a3 * u * u * u - known;
        float slope = a0[e] + plus + 3.0f * a3 * u * u;
        if (a2 != 0.0f) {
            off += a2 * u * u;
            slope += 2.0f * a2 * u;
        }
        d -= off / slope;
    }
    E[cell[e]] += inv_scale * d;
}
