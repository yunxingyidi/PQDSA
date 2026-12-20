// One warp per contiguous BF16 vector. Lane l owns l, l+32, l+64 and l+96.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ void butterfly(float& a, float& b) {
    const float x = a;
    a = __fadd_rn(x, b);
    b = __fsub_rn(x, b);
}

__global__ void hadamard128(const __nv_bfloat16* __restrict__ x,
                            __nv_bfloat16* __restrict__ out, int rows) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return; // whole warp exits
    const int lane = threadIdx.x % 32;
    const int64_t base = static_cast<int64_t>(row) * 128 + lane;
    float v[4];
    #pragma unroll
    for (int j=0; j<4; ++j) v[j] = __bfloat162float(x[base + j*32]);
    // Preserve the exact order of the native pairwise FP32 transform.
    #pragma unroll
    for (int bit=1; bit<=16; bit*=2) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], bit);
            v[j] = (lane & bit) ? __fsub_rn(other, v[j]) : __fadd_rn(v[j], other);
        }
    }
    butterfly(v[0], v[1]);
    butterfly(v[2], v[3]);
    butterfly(v[0], v[2]);
    butterfly(v[1], v[3]);
    constexpr float scale = 0.08838834764831844055f; // 128 ** -0.5
    #pragma unroll
    for (int j=0; j<4; ++j)
        out[base + j*32] = __float2bfloat16_rn(__fmul_rn(v[j], scale));
}

extern "C" int launch_h128(const __nv_bfloat16* x, __nv_bfloat16* out,
                            int rows, cudaStream_t stream) {
    if (rows <= 0) return int(cudaErrorInvalidValue);
    const int warps = rows < 8 ? 1 : 8;
    hadamard128<<<1+(rows-1)/warps, 32*warps, 0, stream>>>(x, out, rows);
    return int(cudaGetLastError());
}
