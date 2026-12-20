#include "common.cuh"
#include <cub/block/block_scan.cuh>
#include <math_constants.h>
// Finite FP32 keys in descending order, then ascending position.
__device__ unsigned ordered_score(float x) {
  unsigned v = __float_as_uint(x == 0.f ? 0.f : x);
  return v & 0x80000000u ? v : ~v ^ 0x80000000u;
}
template <bool sample>
__global__ void radix_select(float *score, int *idx, int *count, float *tau,
                             int *out, int n, int rank) {
  int b = blockIdx.x, t = threadIdx.x,
      N = sample ? n / 16 : max(count[b], 2048);
  if (!sample && count[b] < 2048)
    N = n;
  score += b * n;
  idx += b * n;
  using Scan = cub::BlockScan<int, 256>;
  __shared__ Scan::TempStorage temp;
  __shared__ int bins[256], left, output;
  __shared__ unsigned cut, limit;
  if (!t) {
    left = rank;
    cut = 0;
    limit = 0;
    output = 0;
  }
  __syncthreads();
  unsigned mask = 0, imask = 0;
  for (int pass = 0; pass < (sample ? 4 : 7); pass++) {
    bins[t] = 0;
    __syncthreads();
    unsigned key = cut, id = limit;
    int shift = pass < 4 ? 24 - 8 * pass : 16 - 8 * (pass - 4);
    for (int j = t; j < N; j += 256) {
      unsigned k = ordered_score(score[j]);
      if ((k & mask) == key) {
        unsigned p = pass < 4 ? 0 : idx[j];
        if ((p & imask) == id)
          atomicAdd(bins + (((pass < 4 ? k : p) >> shift) & 255), 1);
      }
    }
    __syncthreads();
    int pre, h = bins[t], r = left;
    Scan(temp).ExclusiveSum(h, pre);
    __syncthreads();
    if (pre < r && pre + h >= r) {
      left = r - pre;
      if (pass < 4)
        cut = key | (t << shift);
      else
        limit = id | (t << shift);
      if (pass == 3 && r - pre == h)
        limit = ~0u;
    }
    __syncthreads();
    if (pass < 4)
      mask |= 255u << shift;
    else
      imask |= 255u << shift;
    if (limit == ~0u)
      break;
  }
  if (sample) {
    if (!t) {
      tau[b] = __uint_as_float(cut & 0x80000000u ? cut : cut ^ 0x7fffffffu);
      count[b] = 0;
    }
  } else {
    for (int j = t; j < N; j += 256) {
      unsigned k = ordered_score(score[j]);
      int pos = idx[j];
      if (k < cut || (k == cut && unsigned(pos) <= limit))
        out[b * 2048 + atomicAdd(&output, 1)] = pos;
    }
  }
}
template <int G,
          int mode> // 0 sample, 1 progressive, 2 complete control, 3 fallback
__global__ void filter_scores(U *z, U *mask, float2 *aff, float *co, float *y,
                              int *ids, int *cnt, float *tau, int *residual,
                              int n, int offset, int stride, int shift,
                              const int *pos) {
  constexpr int L = G / 8;
  int b = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  if (mode == 3 && cnt[b] >= 2048)
    return;
  int i = mode == 0 ? 16 * j + offset : j, part = i >> shift, nb = n >> shift,
      r = b * nb + part;
  U *p = mask + r * 9 * L;
  U a[L];
#pragma unroll
  for (int l = 0; l < L; l += 2) {
    ulonglong2 v = *(const ulonglong2 *)(z + (b * stride + i) * L + l);
    a[l] = v.x;
    a[l + 1] = v.y;
  }
  int s = 0;
#pragma unroll
  for (int l = 0; l < L; l++) {
    a[l] = ~(a[l] ^ p[l]);
#pragma unroll
    for (int k = mode == 1 ? 4 : 0; k < 8; k++)
      s += __popcll(a[l] & p[(k + 1) * L + l]) << k;
  }
  float2 v = aff[r];
  float bias = co[b * nb * (G * 8 + 1) + nb * G * 8 + part];
  if (mode == 0 && (i & ((1 << shift) - 1)) < 16) {
    int rem = 0;
#pragma unroll
    for (int l = 0; l < L; l++) {
#pragma unroll
      for (int k = 0; k < 4; k++)
        rem += __popcll(p[(k + 1) * L + l]) << k;
    }
    residual[r] = rem;
  }
  if (pos && i > pos[b]) {
    // Invisible sample/fallback slots must sort last. Do not skip residual
    // setup.
    if (mode == 0 || mode == 3)
      y[b * n + j] = -CUDART_INF_F;
    return;
  }
  if (mode == 1) {
    int rem = residual[r];
    if (__fmul_rn(s + rem + v.y, v.x) + bias < tau[b])
      return;
#pragma unroll
    for (int l = 0; l < L; l++) {
#pragma unroll
      for (int k = 0; k < 4; k++)
        s += __popcll(a[l] & p[(k + 1) * L + l]) << k;
    }
  }
  float value = __fmul_rn(s + v.y, v.x) + bias;
  if (mode == 1 || mode == 2) {
    if (value < tau[b])
      return;
    j = atomicAdd(cnt + b, 1);
  }
  y[b * n + j] = value;
  if (mode != 0)
    ids[b * n + j] = i;
}
template <int G, int M>
void launch_filter(int b, int n, int off, int stride, int shift, cudaStream_t s,
                   void **ptr) {
  filter_scores<G, M><<<dim3(n / (M == 0 ? 4096 : 256), b), 256, 0, s>>>(
      AT(U, 11), AT(U, 9), AT(float2, 10), AT(float, 8), AT(float, 12),
      AT(int, 13), AT(int, 14), AT(float, 15), AT(int, 17), n, off, stride,
      shift, AT(int, 18));
}
extern "C" int topk_dispatch(int op, int b, int n, int g, int offset,
                             int stride, int shift, cudaStream_t s,
                             void **ptr) {
#define LAUNCH_FILTER(m)                                                       \
  if (g == 16)                                                                 \
    launch_filter<16, m>(b, n, offset, stride, shift, s, ptr);                 \
  else                                                                         \
    launch_filter<32, m>(b, n, offset, stride, shift, s, ptr)
  switch (op) {
  case 0: {
    LAUNCH_FILTER(0);
  } break;
  case 1:
    radix_select<true><<<b, 256, 0, s>>>(AT(float, 12), AT(int, 13),
                                         AT(int, 14), AT(float, 15),
                                         AT(int, 16), n, 160);
    break;
  case 2: {
    LAUNCH_FILTER(1);
  } break;
  case 3: {
    LAUNCH_FILTER(2);
  } break;
  case 4: {
    LAUNCH_FILTER(3);
  } break;
  case 5:
    radix_select<false><<<b, 256, 0, s>>>(AT(float, 12), AT(int, 13),
                                          AT(int, 14), AT(float, 15),
                                          AT(int, 16), n, 2048);
    break;
  }
  return cudaGetLastError();
}
