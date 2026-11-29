#include "kernels.hpp"

namespace kernels {

template <typename T>
void naive(const T *A, const T *B, T *C, std::size_t M, std::size_t N,
           std::size_t K, std::size_t lda, std::size_t ldb, std::size_t ldc) {
  for (int i{}; i < M; ++i) {
    for (int j{}; j < N; ++j) {
      for (int k{}; k < K; ++k) {
        C[i * ldc + j] += A[i * lda + k] * B[k * ldb + j];
      }
    }
  }
}

template void naive<float>(const float *A, const float *B, float *C,
                           std::size_t M, std::size_t N, std::size_t K,
                           std::size_t lda, std::size_t ldb, std::size_t ldc);

template void naive<double>(const double *A, const double *B, double *C,
                            std::size_t M, std::size_t N, std::size_t K,
                            std::size_t lda, std::size_t ldb, std::size_t ldc);
} // namespace kernels
