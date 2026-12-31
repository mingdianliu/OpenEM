// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// The step of a plane wave that keeps its angle at every frequency (openem/tilted.py has the
// equations). In a time that runs late along the surface the unknowns
//
//   U = eps E + eta0 s x H (and the polarization of the poles) ,   Q = H - s x E / eta0
//
// go one whole step ahead with the curls of the half step between, which update_e and update_h do
// (with ca = 1 and cb = dt/eps0, U in the place of E and Q in that of H). What is left is here:
// the wave that comes in, and E and H from U and Q, for one of the two time levels at a time.
//
// The axes are cyclic: u and v along the surface, w across it.

#define IDX(i, j, k) (((i) * ny + (j)) * nz + (k))

// The cell next to (i, j, k) along the axis a, through the table of that axis.
__device__ __forceinline__ int beside(
    const int a, const int* __restrict__ to, const int i, const int j, const int k,
    const int ny, const int nz)
{
    if (a == 0) return IDX(to[i], j, k);
    if (a == 1) return IDX(i, to[j], k);
    return IDX(i, j, to[k]);
}

// The index along the axis a.
__device__ __forceinline__ int place(const int a, const int i, const int j, const int k)
{
    return (a == 0) ? i : ((a == 1) ? j : k);
}

__device__ __forceinline__ float* pick3(
    float* __restrict__ x, float* __restrict__ y, float* __restrict__ z, const int c)
{
    return (c == 0) ? x : ((c == 1) ? y : z);
}

// The wave: uniform over its plane, so four numbers and two tables of samples say all of it.
extern "C" __global__ void tilted_wave(
    float* __restrict__ Uu, float* __restrict__ Uv,
    float* __restrict__ Qu, float* __restrict__ Qv,
    const float* __restrict__ amp_e, const float* __restrict__ amp_h,   // one per half step
    const int* __restrict__ step, const int odd,        // the curls are at half step 2*step + odd
    const float fu_u, const float fu_v, const float fq_u, const float fq_v,
    const int at_u, const int at_q,                     // first cell of the planes of U and of Q
    const int su, const int sv,                         // strides along u and v
    const int nu, const int nv)
{
    const int a = blockIdx.y * blockDim.y + threadIdx.y;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= nu || b >= nv) return;
    const int m = 2 * step[0] + odd;
    const int at = a * su + b * sv;
    Uu[at_u + at] += fu_u * amp_h[m];
    Uv[at_u + at] += fu_v * amp_h[m];
    Qu[at_q + at] += fq_u * amp_e[m];
    Qv[at_q + at] += fq_v * amp_e[m];
}

// Slanted interfaces of a dispersive medium (dispersion_mix.cu): there U holds the curl of this
// step alone. With d = (D - k1 sq - (1-beta) sp) inv and E = k2 d + sq, E is k2 inv times what is
// written into U here, and k2 inv is what the table 1/eps holds at these cells.
extern "C" __global__ void tilted_mix(
    float* __restrict__ Ux, float* __restrict__ Uy, float* __restrict__ Uz,
    float* __restrict__ d_tot,
    const int* __restrict__ comp, const int* __restrict__ cell,
    const float* __restrict__ sp, const float* __restrict__ sq,
    const float* __restrict__ k1, const float* __restrict__ k2,
    const float* __restrict__ one_mb, const float* __restrict__ inv_den,
    const int n_entry)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_entry) return;
    float* const U = pick3(Ux, Uy, Uz, comp[e]);
    const float d = d_tot[e] + U[cell[e]];
    d_tot[e] = d;
    U[cell[e]] = d + sq[e] / (k2[e] * inv_den[e]) - k1[e] * sq[e] - one_mb[e] * sp[e];
}

// The E of these cells is known: the part of the poles that it adds.
extern "C" __global__ void tilted_mix_post(
    const float* __restrict__ Ex, const float* __restrict__ Ey, const float* __restrict__ Ez,
    float* __restrict__ d_h,
    float* __restrict__ p_re, float* __restrict__ p_im,
    float* __restrict__ q_re, float* __restrict__ q_im,
    const float* __restrict__ pb_re, const float* __restrict__ pb_im,
    const float* __restrict__ qb_re, const float* __restrict__ qb_im,
    const int* __restrict__ p_ofs, const int* __restrict__ q_ofs,
    const int* __restrict__ comp, const int* __restrict__ cell,
    const float* __restrict__ sq, const float* __restrict__ k2,
    const int n_entry)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_entry) return;
    const int c = comp[e], id = cell[e];
    const float en = (c == 0) ? Ex[id] : ((c == 1) ? Ey[id] : Ez[id]);
    const float dh = (en - sq[e]) / k2[e];
    d_h[e] = dh;
    for (int t = p_ofs[e]; t < p_ofs[e + 1]; ++t) {
        p_re[t] += pb_re[t] * en;
        p_im[t] += pb_im[t] * en;
    }
    for (int t = q_ofs[e]; t < q_ofs[e + 1]; ++t) {
        q_re[t] += qb_re[t] * dh;
        q_im[t] += qb_im[t] * dh;
    }
}

// First pass of the solve: the two components across the surface, each from the other field
// along it.
extern "C" __global__ void tilted_across(
    float* __restrict__ Ew, float* __restrict__ Hw,
    const float* __restrict__ Uu, const float* __restrict__ Uv, const float* __restrict__ Uw,
    const float* __restrict__ Qu, const float* __restrict__ Qv, const float* __restrict__ Qw,
    const float* __restrict__ inv_u, const float* __restrict__ inv_v,   // 1 / eps
    const float* __restrict__ den_e, const float* __restrict__ den_h,   // one over both denominators
    const int* __restrict__ nxt_u, const int* __restrict__ nxt_v,
    const int* __restrict__ prv_u, const int* __restrict__ prv_v,
    const float* __restrict__ before_u, const float* __restrict__ before_v,   // part of the cell before
    const float su_eta, const float sv_eta,             // s / eta0
    const float eta_su, const float eta_sv,             // s * eta0
    const int u, const int v,
    const int nx, const int ny, const int nz)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    const int id = IDX(i, j, k);
    const int pu = beside(u, nxt_u, i, j, k, ny, nz), pv = beside(v, nxt_v, i, j, k, ny, nz);
    const int mu = beside(u, prv_u, i, j, k, ny, nz), mv = beside(v, prv_v, i, j, k, ny, nz);
    const float bu = before_u[place(u, i, j, k)], bv = before_v[place(v, i, j, k)];
    const float ev = 0.5f * (inv_v[id] * Uv[id] + inv_v[pu] * Uv[pu]);
    const float eu = 0.5f * (inv_u[id] * Uu[id] + inv_u[pv] * Uu[pv]);
    Hw[id] = den_h[id] * (Qw[id] + su_eta * ev - sv_eta * eu);
    const float qv = (1.0f - bu) * Qv[id] + bu * Qv[mu];
    const float qu = (1.0f - bv) * Qu[id] + bv * Qu[mv];
    Ew[id] = den_e[id] * (Uw[id] - eta_su * qv + eta_sv * qu);
}

// Second pass: the four components along the surface. At the end U gives up what the
// conductivity and the poles take off at the next step of this level, with this E.
extern "C" __global__ void tilted_along(
    float* __restrict__ Eu, float* __restrict__ Ev,
    float* __restrict__ Hu, float* __restrict__ Hv,
    float* __restrict__ Uu, float* __restrict__ Uv, float* __restrict__ Uw,
    const float* __restrict__ Ew, const float* __restrict__ Hw,
    const float* __restrict__ Qu, const float* __restrict__ Qv,
    const float* __restrict__ inv_u, const float* __restrict__ inv_v,
    const float* __restrict__ back_u, const float* __restrict__ back_v,
    const float* __restrict__ back_w,
    const float* __restrict__ wall,                     // along w: 0 on a conducting outer wall
    const int* __restrict__ nxt_u, const int* __restrict__ nxt_v,
    const int* __restrict__ prv_u, const int* __restrict__ prv_v,
    const float* __restrict__ before_u, const float* __restrict__ before_v,   // part of the cell before
    const float su_eta, const float sv_eta, const float eta_su, const float eta_sv,
    const int u, const int v,
    const int nx, const int ny, const int nz)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    const int id = IDX(i, j, k);
    const int pu = beside(u, nxt_u, i, j, k, ny, nz), pv = beside(v, nxt_v, i, j, k, ny, nz);
    const int mu = beside(u, prv_u, i, j, k, ny, nz), mv = beside(v, prv_v, i, j, k, ny, nz);
    const float bu = before_u[place(u, i, j, k)], bv = before_v[place(v, i, j, k)];
    const float free = wall[(u == 0) ? k : ((u == 1) ? i : j)];     // (u, v, w) is cyclic
    const float ew = Ew[id];
    const float eu = free * inv_u[id] * (Uu[id] - eta_sv * ((1.0f - bv) * Hw[id] + bv * Hw[mv]));
    const float ev = free * inv_v[id] * (Uv[id] + eta_su * ((1.0f - bu) * Hw[id] + bu * Hw[mu]));
    Hu[id] = Qu[id] + sv_eta * 0.5f * (ew + Ew[pv]);
    Hv[id] = Qv[id] - su_eta * 0.5f * (ew + Ew[pu]);
    Eu[id] = eu;
    Ev[id] = ev;
    Uu[id] -= back_u[id] * eu;
    Uv[id] -= back_v[id] * ev;
    Uw[id] -= back_w[id] * ew;
}
