#pragma once
template <int G>
__device__ __forceinline__ void encode_key(BF *k, float *t, float *c, B *z) {
  constexpr int D = 128 / G, L = 1;
  int g = blockIdx.x, i = threadIdx.x;
  __shared__ float r[D], inputK[128];
  using Min = cub::BlockReduce<Key, 256>;
  __shared__ Min::TempStorage tmp;
  __shared__ int best;
  if (i < 128)
    inputK[i] = float(k[i]);
  __syncthreads();
  // 8 warps compute D dot products against pre-transposed transform.
  for (int j = i / 32; j < D; j += 8) {
    float s = 0;
#pragma unroll
    for (int l = 0; l < 128; l += 32)
      s += inputK[l + i % 32] * t[(D * g + j) * 128 + l + i % 32];
    s = sumwarp(s);
    if (!(i % 32))
      r[j] = s;
  }
  __syncthreads();
#pragma unroll
  for (int stage = 0; stage < L; stage++) {
    float *centers = c + (g * L + stage) * D * 256;
    float cost = 0;
#pragma unroll
    for (int d = 0; d < D; d++) {
      float e = r[d] - centers[d * 256 + i];
      cost += e * e;
    }
    Key lo =
        Min(tmp).Reduce((Key(__float_as_uint(cost)) << 32) | i, cub::Min());
    if (i == 0) {
      best = int(lo);
      z[g * L + stage] = best;
    }
    __syncthreads();
    if (stage + 1 < L && i < D)
      r[i] -= centers[i * 256 + best];
    __syncthreads();
  }
}
template <int G>
__global__ void update(BF *k, float *tr, float *c, B *z, int n) {
  int b = blockIdx.y;
  encode_key<G>(k + b * 128, tr, c, z + ((b + 1) * n - 1) * G);
}
