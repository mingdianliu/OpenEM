// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// Loss on the faces of conductors with a finite conductivity (openem/scene/surface.py).
//
// The conductor stays a perfect conductor in the E update. Its loss is a magnetic conductivity
// sigma_m = Rs / d on the tangential H half a cell from each of its faces (Rs: the surface
// resistance, d: the cell size along the normal of the face):
//
//   mu0 dH/dt = -curl E - sigma_m H
//
// Centred in time, with a = sigma_m dt / (2 mu0):
//
//   H^{n+1/2} = [(1 - a) H^{n-1/2} - (dt/mu0) curl E^n] / (1 + a)
//
// This kernel runs before update_h and multiplies the listed H values by (1 - a)/(1 + a),
// written as H -= g H with g = 2a/(1 + a) so that g keeps its seven digits (a is of the order of
// 1e-5). The curl that update_h then adds is not divided by (1 + a): that is the same as a
// permeability lower by the factor 1/(1 + a) in those cells, which is far below anything else in
// the scheme. update_h itself does not change, in none of its variants, and a scene without such
// a conductor never launches this kernel. This is the loss at one frequency; the kernels further
// down follow it over a band.
//
// A lower permeability is a higher speed, and the time step leaves room for two per cent of it.
// A table with a face above that (FACE_STIFF in openem/model.py: a film of some tens of ohm per
// square and more) therefore goes through surface_wide_h instead, which divides the curl too.
//
// A pair (comp, flat) appears once in the table, so no two threads write the same value.
extern "C" __global__ void surface_loss_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ flat,      // (n,) flat indices in the layout of the fields
    const int* __restrict__ comp,      // (n,) 0/1/2
    const float* __restrict__ g,       // (n,) 2a / (1 + a)
    const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    float* Hp[3] = {Hx, Hy, Hz};
    float* h = &Hp[comp[t]][flat[t]];
    *h -= g[t] * (*h);
}


// The same loss over a band (openem/model.py: a SurfaceLoss with relaxation terms).
//
// The surface impedance of a good conductor is Zs = sqrt(j w mu0 / sigma): a resistance that
// grows as the square root of the frequency, with a reactance of the same size. On the
// tangential H half a cell from a face it is a magnetization next to H,
//
//   mu0 d(H + sum_k M_k)/dt = -curl E,      dM_k/dt = -p_k M_k + K c_k H
//
// The susceptibility of the terms, K sum_k c_k / (j w + p_k), is K (j w)^(-1/2) over the band,
// and j w mu0 times that is sigma_m (1 + j) sqrt(w / w0), with sigma_m the magnetic
// conductivity above at w0 and K = sigma_m sqrt(2 / w0) / mu0. Both equations are centred in
// time, the terms by the trapezoidal rule:
//
//   M_k' = (1 + am1_k) M_k + K b_k (H' + H)
//   H' + sum_k M_k' = H + sum_k M_k - (dt/mu0) curl E^n
//
// This kernel runs at the end of the H step, when update_h and the sources of the H step have
// made H* = H - (dt/mu0) curl E^n. With g = K sum_k b_k the two lines give
//
//   H' = H* - [g (H* + H) + sum_k am1_k M_k] / (1 + g)
//
// with nothing left out: the curl gets its factor 1/(1 + g) here too. It takes the H from
// before the update, which the table keeps (prev) together with the terms (m, entry by entry).
// update_h does not change, and a scene without such a table never launches this kernel.
//
// Without terms (nterm = 0, K = a, bsum = 1) this is the first line of this file as it stands,
// H' = [(1 - a) H - (dt/mu0) curl E^n] / (1 + a): the loss at one frequency for stiff faces.
//
// A face that the surface of the conductor cuts has Faraday's law over its part A outside, as in
// kernels/conformal.cu: what the step adds is divided by A first (gain = 1/A - 1, and 0 on a
// whole face, which then stays as it is to the last bit), and K is that of sigma_m over A.
extern "C" __global__ void surface_wide_h(
    float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
    const int* __restrict__ flat,      // (n,) flat indices in the layout of the fields
    const int* __restrict__ comp,      // (n,) 0/1/2
    const float* __restrict__ scale,   // (n,) K
    const float* __restrict__ gain,    // (n,) 1/A - 1
    const float* __restrict__ am1,     // (nterm,)
    const float* __restrict__ b,       // (nterm,)
    float* __restrict__ m,             // (n * nterm,) the terms, zero at the start
    float* __restrict__ prev,          // (n,) H after the last step, zero at the start
    const float bsum,                  // sum_k b_k
    const int nterm, const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    float* Hp[3] = {Hx, Hy, Hz};
    float* h = &Hp[comp[t]][flat[t]];
    float* mt = m + (size_t)t * nterm;
    const float before = prev[t];
    const float star = *h + gain[t] * (*h - before);
    const float g = scale[t] * bsum;
    float acc = 0.0f;
    for (int k = 0; k < nterm; ++k) acc += am1[k] * mt[k];
    const float now = star - (g * (star + before) + acc) / (1.0f + g);
    const float both = scale[t] * (now + before);
    for (int k = 0; k < nterm; ++k) mt[k] += am1[k] * mt[k] + b[k] * both;
    *h = now;
    prev[t] = now;
}


// The edges on the rim of a foil over a band. Such an edge has ca = 0 and cb = 1 in the E
// update, so when this kernel runs, after every source of the E step, its E holds I: the curl
// of H at n + 1/2, with what the sources add. The conductor takes J of that current and the
// rest charges the permittivity at the edge, as on any other edge:
//
//   E' = E + cb0 (I - J),    cb0 = dt / (eps0 eps)
//
// The impedance of the rim is C (j w)^(1/2) with C = edge_ohm sqrt(2 / w0), and
// (j w)^(1/2) = j w (j w)^(-1/2) with the same terms as on a face:
//
//   E = C (S J - sum_k psi_k),    S = sum_k c_k,    d psi_k/dt = -p_k psi_k + c_k p_k J
//
// J is at n + 1/2 like I, so the conductor holds the mean of E and E', and the terms take a
// trapezoidal step from one J to the next:
//
//   psi_k'       = (1 + am1_k) psi_k + d_k (J + J_before)
//   (E' + E) / 2 = C (S J - sum_k psi_k') = R J - M,    R = C (S - sum_k d_k)
//   M            = C sum_k [(1 + am1_k) psi_k + d_k J_before]
//
// Two lines for E' and J. With q = 2 R / cb0, the resistance of the conductor within one step
// against what the permittivity takes:
//
//   E' = [(q - 1) E + 2 (R I - M)] / (q + 1),    J = [(E' + E) / 2 + M] / R
//
// For a metal q is small (of the order of 1e-3 for copper foil) and the mean of E and E' is
// the impedance on the whole current; as R grows the edge turns into an edge of the
// dielectric. The step is the trapezoidal rule on a passive branch beside the permittivity of
// the edge, so it is stable whatever R, under the time step of the grid.
//
// The table keeps J (prev), E (last) and the terms (psi). An edge appears once, so no two
// threads write the same value.
extern "C" __global__ void surface_wide_e(
    float* __restrict__ Ex, float* __restrict__ Ey, float* __restrict__ Ez,
    const int* __restrict__ flat,      // (n,) flat indices in the layout of the fields
    const int* __restrict__ comp,      // (n,) 0/1/2
    const float* __restrict__ scale,   // (n,) C
    const float* __restrict__ q,       // (n,) 2 R / cb0
    const float* __restrict__ am1,     // (nterm,)
    const float* __restrict__ d,       // (nterm,)
    float* __restrict__ psi,           // (n * nterm,) the terms, zero at the start
    float* __restrict__ prev,          // (n,) J of the last step, zero at the start
    float* __restrict__ last,          // (n,) E of the last step, zero at the start
    const float now,                   // S - sum_k d_k
    const int nterm, const int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    float* Ep[3] = {Ex, Ey, Ez};
    float* e = &Ep[comp[t]][flat[t]];
    float* pt = psi + (size_t)t * nterm;
    const float current = *e;
    float memory = 0.0f;
    for (int k = 0; k < nterm; ++k) memory += (1.0f + am1[k]) * pt[k] + d[k] * prev[t];
    memory *= scale[t];
    const float r = scale[t] * now;
    const float fresh = ((q[t] - 1.0f) * last[t] + 2.0f * (r * current - memory))
                        / (q[t] + 1.0f);
    const float taken = (0.5f * (fresh + last[t]) + memory) / r;
    const float sum = taken + prev[t];
    for (int k = 0; k < nterm; ++k) pt[k] += am1[k] * pt[k] + d[k] * sum;
    *e = fresh;
    prev[t] = taken;
    last[t] = fresh;
}
