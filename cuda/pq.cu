#include "common.cuh"
#include "encode.cuh"
#include "native.cuh"
#include "query.cuh"
#include "score.cuh"
template <int G>
void dispatch_pq(int op, int b, int n, int stride, int shift, cudaStream_t s,
                 void **ptr) {
  int nb = n >> shift;
  if (op == 0)
    update<G><<<dim3(G, b), 256, 0, s>>>(AT(BF, 0), AT(float, 1), AT(float, 2),
                                         AT(B, 3), n);
  if (op == 1)
    eff<<<b, 256, 0, s>>>(AT(float, 4), AT(float, 5), AT(float, 6),
                          AT(float, 7));
  if (op == 2)
    pack_planes<G>
        <<<b * nb, G * 8, 0, s>>>(AT(float, 8), AT(U, 9), AT(float2, 10), nb);
  if (op == 3)
    score_codes<G><<<dim3(n / 256, b), 256, 0, s>>>(
        AT(U, 11), AT(U, 9), AT(float2, 10), AT(float, 8), AT(float, 12), n, nb,
        stride, shift);
}
extern "C" int pq_dispatch(int op, int b, int n, int g, int stride, int shift,
                           cudaStream_t s, void **ptr) {
  if (g == 16)
    dispatch_pq<16>(op, b, n, stride, shift, s, ptr);
  if (g == 32)
    dispatch_pq<32>(op, b, n, stride, shift, s, ptr);
  return cudaGetLastError();
}
