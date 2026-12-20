#pragma once
__global__ void eff(const float *q, const float *w, const float *p, float *x) {
  int b = blockIdx.x, i = threadIdx.x, h = i / 32;
  __shared__ float gate[8];
  float a = 0, v = 0;
#pragma unroll
  for (int j = i % 32; j < 128; j += 32) {
    float z = q[b * 1024 + h * 128 + j];
    a += z * p[j];
    v += z * z * p[128 + j];
  }
  for (int j = 16; j; j /= 2) {
    a += __shfl_xor_sync(~0u, a, j);
    v += __shfl_xor_sync(~0u, v, j);
  }
  if (!(i % 32))
    gate[h] = w[8 * b + h] * normcdff(a * rsqrtf(fmaxf(v, 1.e-12f)));
  __syncthreads();
  if (i < 128) {
    float r = 0;
#pragma unroll
    for (int l = 0; l < 8; l++)
      r += gate[l] * q[b * 1024 + l * 128 + i];
    x[b * 128 + i] = r;
  }
}
