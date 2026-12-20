#pragma once
#include <cub/cub.cuh>
#include <cuda_runtime.h>
using U = unsigned long long;
using B = unsigned char;
using I = signed char;
#include <cuda_bf16.h>
using BF = __nv_bfloat16;
using Key = unsigned long long;
__device__ float sumwarp(float x) {
  for (int d = 16; d; d /= 2)
    x += __shfl_xor_sync(~0u, x, d);
  return x;
}
#define AT(t, j) ((t *)ptr[j])
