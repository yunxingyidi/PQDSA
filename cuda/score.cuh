#pragma once
template <int G>
__global__ void pack_planes(float *co, U *out, float2 *aff, int nb) {
  constexpr int D = G * 8, W = D / 32;
  int r = blockIdx.x, i = threadIdx.x;
  float v = co[r * D + r / nb * nb + i];
  __shared__ float mx[W];
  __shared__ int off[W];
  float f = fabsf(v);
  for (int j = 16; j; j >>= 1)
    f = fmaxf(f, __shfl_xor_sync(~0u, f, j));
  if (!(i % 32))
    mx[i / 32] = f;
  __syncthreads();
  float ma = 1.e-12f;
#pragma unroll
  for (int j = 0; j < W; j++)
    ma = fmaxf(ma, mx[j]);
  float s = ma * (1.f / 255.f);
  int w = __float2int_rn(__fdiv_rn(v, s));
  unsigned *p = (unsigned *)(out + r * 9 * (G / 8));
  unsigned sign = __ballot_sync(~0u, w >= 0);
  if (!(i % 32))
    p[i / 32] = sign;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    unsigned m = __ballot_sync(~0u, (abs(w) >> j) & 1);
    if (!(i % 32))
      p[(j + 1) * W + i / 32] = m;
  }
  int a = min(w, 0);
  for (int j = 16; j; j >>= 1)
    a += __shfl_xor_sync(~0u, a, j);
  if (!(i % 32))
    off[i / 32] = a;
  __syncthreads();
  if (!i) {
    int total = 0;
    for (int j = 0; j < W; j++)
      total += off[j];
    aff[r] = make_float2(s, total);
  }
}
template <int G>
__global__ void score_codes(U *z, U *mask, float2 *aff, float *co, float *y,
                            int n, int nb, int stride, int shift) {
  constexpr int L = G / 8;
  int b = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x, part = i >> shift;
  int r = b * nb + part;
  U *p = mask + r * 9 * L;
  U a[L];
  if constexpr (L == 1)
    a[0] = z[b * stride + i];
  else {
#pragma unroll
    for (int j = 0; j < L; j += 2) {
      ulonglong2 v = *(const ulonglong2 *)(z + (b * stride + i) * L + j);
      a[j] = v.x;
      a[j + 1] = v.y;
    }
  }
  int score = 0;
#pragma unroll
  for (int l = 0; l < L; l++) {
    U same = ~(a[l] ^ p[l]);
#pragma unroll
    for (int j = 0; j < 8; j++)
      score += __popcll(same & p[(j + 1) * L + l]) << j;
  }
  float2 v = aff[r];
  y[b * n + i] = __fmul_rn(score + v.y, v.x) +
                 co[b * nb * (G * 8 + 1) + nb * G * 8 + part];
}
