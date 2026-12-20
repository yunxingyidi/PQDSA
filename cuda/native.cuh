#pragma once
__global__ void native_reduce(const float *x, const BF *w, float *y, int n) {
  int b = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  float s = 0;
#pragma unroll
  for (int h = 0; h < 8; h++)
    s += float(w[8 * b + h]) * fmaxf(0, x[(8 * b + h) * n + j]);
  y[b * n + j] = s;
}
__global__ void native_warp(const BF *k, const BF *q, const BF *w, float *y,
                            int n) {
  int b = blockIdx.y, j = (blockIdx.x * 256 + threadIdx.x) / 32,
      l = threadIdx.x % 32;
  auto v = ((const uint2 *)k)[32 * (b * n + j) + l];
  float s = 0;
#pragma unroll
  for (int h = 0; h < 8; h++) {
    auto a = ((const uint2 *)q)[32 * (b * 8 + h) + l];
    float t = 0;
#pragma unroll
    for (int d = 0; d < 4; d++)
      t += float(((BF *)&v)[d]) * float(((BF *)&a)[d]);
    s += float(w[8 * b + h]) * fmaxf(0, sumwarp(t));
  }
  if (!l)
    y[b * n + j] = s;
}
extern "C" int native_dispatch(int op, int b, int n, int width, int nb,
                               cudaStream_t s, void **ptr) {
#define ARG_NATIVE(t, i) ((t *)ptr[i])
  dim3 grid(n / 256, b), warps(n / 8, b);
  if (op == 0)
    native_reduce<<<grid, 256, 0, s>>>(ARG_NATIVE(float, 4), ARG_NATIVE(BF, 2),
                                       ARG_NATIVE(float, 3), n);
  if (op == 1)
    native_warp<<<warps, 256, 0, s>>>(ARG_NATIVE(BF, 0), ARG_NATIVE(BF, 1),
                                      ARG_NATIVE(BF, 2), ARG_NATIVE(float, 3),
                                      n);
  return cudaGetLastError();
}
