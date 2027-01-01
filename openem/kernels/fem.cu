// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
// The matrix of edge elements on tetrahedra, added up in the rows of a sparse matrix.
//
// The formulas are those at the top of openem/fem/assembly.py, whose numpy code gives the same numbers.
// At one point of an element the entry of a pair of functions is a sum of twelve products: six entries
// of a symmetric tensor between the curls and six of one between the functions. They are kept in the
// order xx yy zz yz xz xy. Only the upper half of the matrix is stored, and an entry finds its place by
// bisection in the columns of its row, which takes no memory for a map.

#define POINTS 64      // most points of the rule in an element: 4 along each direction
#define FUNCTIONS 65   // most functions of an element: third order, with the gradients of 20 potentials
#define PAIRS 2145     // FUNCTIONS (FUNCTIONS + 1) / 2
#define THREADS 64     // threads that share an element

__device__ __forceinline__ double2 mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 mul(double2 a, double b) { return make_double2(a.x * b, a.y * b); }
__device__ __forceinline__ double2 add(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 inverse(double2 a) {
    double n = 1.0 / (a.x * a.x + a.y * a.y);
    return make_double2(a.x * n, -a.y * n);
}

// The inverse of a matrix; returns its determinant.
__device__ __forceinline__ double invert(const double j[3][3], double back[3][3]) {
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            int a1 = (a + 1) % 3, a2 = (a + 2) % 3, b1 = (b + 1) % 3, b2 = (b + 2) % 3;
            back[b][a] = j[a1][b1] * j[a2][b2] - j[a1][b2] * j[a2][b1];
        }
    double det = j[0][0] * back[0][0] + j[0][1] * back[1][0] + j[0][2] * back[2][0];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) back[a][b] /= det;
    return det;
}

// t^T m t times weight for a symmetric m, as six entries. t[c][a]: component c, direction a.
__device__ __forceinline__ void between(const double2 t[3][3], const double2* m, double2 weight,
                                        double2* out) {
    const int at[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
    const int first[6] = {0, 1, 2, 1, 0, 0}, second[6] = {0, 1, 2, 2, 2, 1};
    double2 half[3][3];
    for (int c = 0; c < 3; c++)
        for (int b = 0; b < 3; b++) {
            half[c][b] = mul(m[at[c][0]], t[0][b]);
            half[c][b] = add(half[c][b], mul(m[at[c][1]], t[1][b]));
            half[c][b] = add(half[c][b], mul(m[at[c][2]], t[2][b]));
        }
    for (int s = 0; s < 6; s++) {
        double2 sum = mul(t[0][first[s]], half[0][second[s]]);
        sum = add(sum, mul(t[1][first[s]], half[1][second[s]]));
        sum = add(sum, mul(t[2][first[s]], half[2][second[s]]));
        out[s] = mul(sum, weight);
    }
}

// The twelve numbers of an element at one point. s: the stretch of the coordinates.
__device__ __forceinline__ void tensors(const double j[3][3], double weight, double k2, const double2* v,
                                        const double2* e, const double2 s[3], double2* out) {
    double back[3][3];
    double det = fabs(invert(j, back));
    double2 curl[3][3], field[3][3], full = mul(mul(s[0], s[1]), s[2]);
    for (int c = 0; c < 3; c++)
        for (int a = 0; a < 3; a++) {
            curl[c][a] = mul(s[c], j[c][a]);
            field[c][a] = mul(inverse(s[c]), back[a][c]);
        }
    between(curl, v, mul(inverse(full), weight / det), out);
    between(field, e, mul(full, -k2 * weight * det), out + 6);
}

// Adds the entry of the functions i <= j. Two functions of an element that have the same equation give its
// diagonal both of their entries.
__device__ __forceinline__ void put(const int* rows, int i, int j, double2 value, const int* start,
                                    const int* columns, double* values) {
    int a = rows[i], b = rows[j];
    if (a < 0 || b < 0) return;
    if (a == b && i != j) value = mul(value, 2.0);
    int row = min(a, b), column = max(a, b), low = start[row], high = start[row + 1] - 1;
    while (low < high) {
        int middle = (low + high) / 2;
        if (columns[middle] < column) low = middle + 1; else high = middle;
    }
    atomicAdd(&values[2 * (size_t)low], value.x);
    atomicAdd(&values[2 * (size_t)low + 1], value.y);
}

// Elements with straight edges in uniform media: one thread each. table: (12, pairs).
extern "C" __global__ void fem_flat(
    int count, const int* __restrict__ which, const double* __restrict__ nodes, const int* __restrict__ cells,
    const int* __restrict__ rows, const int* __restrict__ bodies, const double2* __restrict__ v,
    const double2* __restrict__ e, double k2, int functions, const double* __restrict__ table,
    const int* __restrict__ start, const int* __restrict__ columns, double* values) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    int cell = which[n], body = bodies[cell], pairs = functions * (functions + 1) / 2;
    const int* row = rows + (size_t)cell * functions;
    const double* origin = nodes + 3 * (size_t)cells[10 * (size_t)cell];
    double j[3][3];
    for (int b = 0; b < 3; b++) {
        const double* corner = nodes + 3 * (size_t)cells[10 * (size_t)cell + 1 + b];
        for (int c = 0; c < 3; c++) j[c][b] = corner[c] - origin[c];
    }
    double2 one = make_double2(1.0, 0.0), s[3] = {one, one, one}, m[12];
    tensors(j, 1.0, k2, v + 6 * body, e + 6 * body, s, m);
    for (int p = 0, a = 0, b = 0; p < pairs; p++) {
        double2 sum = make_double2(0.0, 0.0);
        for (int t = 0; t < 12; t++) sum = add(sum, mul(m[t], table[(size_t)t * pairs + p]));
        put(row, a, b, sum, start, columns, values);
        if (++b == functions) b = ++a;
    }
}

// Curved elements, and those in the matched layers around the box from low to high, where a coordinate
// is stretched by 1 + i strength (d / depth)^2 at the distance d beyond a side. One block of THREADS each.
// shape: (points, 10), slopes: (points, 10, 3), products: (points, functions, 6) curls and functions,
// pair: (2, pairs).
extern "C" __global__ void fem_curved(
    int count, const int* __restrict__ which, const double* __restrict__ nodes, const int* __restrict__ cells,
    const int* __restrict__ rows, const int* __restrict__ bodies, const double2* __restrict__ v,
    const double2* __restrict__ e, double k2, int functions, int points, const double* __restrict__ weights,
    const double* __restrict__ shape, const double* __restrict__ slopes, const double* __restrict__ products,
    const int* __restrict__ pair, const double* __restrict__ low, const double* __restrict__ high,
    double depth, double2 strength, const int* __restrict__ start, const int* __restrict__ columns,
    double* values) {
    __shared__ double2 m[POINTS][12], turned[FUNCTIONS][6];
    double2 sum[PAIRS / THREADS + 1];      // of every THREADS-th pair, those of this thread
    int cell = which[blockIdx.x], body = bodies[cell], pairs = functions * (functions + 1) / 2;
    int me = threadIdx.x;
    const int* row = rows + (size_t)cell * functions;

    for (int q = me; q < points; q += THREADS) {
        double j[3][3] = {{0.0}}, x[3] = {0.0};
        for (int n = 0; n < 10; n++) {
            const double* node = nodes + 3 * (size_t)cells[10 * (size_t)cell + n];
            for (int c = 0; c < 3; c++) {
                x[c] += shape[10 * q + n] * node[c];
                for (int b = 0; b < 3; b++) j[c][b] += node[c] * slopes[3 * (10 * q + n) + b];
            }
        }
        double2 s[3];
        for (int c = 0; c < 3; c++) {
            double beyond = fmax(fmax(low[c] - x[c], x[c] - high[c]), 0.0) / depth;
            s[c] = make_double2(1.0 - strength.y * beyond * beyond, strength.x * beyond * beyond);
        }
        tensors(j, weights[q], k2, v + 6 * body, e + 6 * body, s, m[q]);
    }
    for (int p = me; p < pairs; p += THREADS) sum[p / THREADS] = make_double2(0.0, 0.0);
    __syncthreads();

    const int at[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
    for (int q = 0; q < points; q++) {
        const double* f = products + (size_t)q * functions * 6;
        for (int i = me; i < functions; i += THREADS)
            for (int c = 0; c < 6; c++) {
                const double2* tensor = m[q] + 6 * (c / 3);
                const double* mine = f + 6 * i + 3 * (c / 3);
                double2 t = mul(tensor[at[c % 3][0]], mine[0]);
                t = add(t, mul(tensor[at[c % 3][1]], mine[1]));
                turned[i][c] = add(t, mul(tensor[at[c % 3][2]], mine[2]));
            }
        __syncthreads();
        for (int p = me; p < pairs; p += THREADS) {
            const double* a = f + 6 * pair[p];
            const double2* b = turned[pair[pairs + p]];
            double2 t = mul(b[0], a[0]);
            for (int c = 1; c < 6; c++) t = add(t, mul(b[c], a[c]));
            sum[p / THREADS] = add(sum[p / THREADS], t);
        }
        __syncthreads();
    }
    for (int p = me; p < pairs; p += THREADS)
        put(row, pair[p], pair[pairs + p], sum[p / THREADS], start, columns, values);
}
