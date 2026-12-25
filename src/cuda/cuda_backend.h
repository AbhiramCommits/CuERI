/**
 * @file cuda_backend.h
 * @brief CUDA backend interface (compiled only when a CUDA toolkit is present).
 */
#ifndef CUEST_CUDA_BACKEND_H
#define CUEST_CUDA_BACKEND_H

#include "cuest_internal.h"
#include "eri_plan.h"

struct CUstream_st; /* cudaStream_t is a pointer to this */

namespace cuest {

cuestStatus_t cuda_one_electron(const BasisData& basis, int which, cuestPrecision_t precision,
                                double* out, int ld);
cuestStatus_t cuda_schwarz(const BasisData& basis, double* q_pair);
cuestStatus_t cuda_eri_batch(const BasisData& basis, const cuestQuartet_t* quartets, int nquartets,
                             cuestPrecision_t precision, cuestEriAlgo_t algo, double* out,
                             const size_t* offsets);
cuestStatus_t cuda_eri_tensor(const BasisData& basis, cuestPrecision_t precision,
                              cuestEriAlgo_t algo, double screen_tol, double* eri,
                              cuestEriStats_t* stats);

/**
 * @brief Device description of a basis set in a flat SoA layout.
 *
 * All pointers refer to device memory.  Coefficients are kept in double
 * precision and cast to the kernel real type at use, so one device copy serves
 * both the fp32 and fp64 instantiations.
 */
struct DeviceBasis {
  int nshells = 0;
  int nbf = 0;
  int natoms = 0;
  const int* shell_L = nullptr;
  const int* shell_atom = nullptr;
  const int* shell_nprim = nullptr;
  const int* shell_nctr = nullptr;
  const int* shell_func_off = nullptr;
  const int* prim_off = nullptr;
  const int* coeff_off = nullptr;
  const double* exps = nullptr;
  const double* coeffs = nullptr;
  const double* centers = nullptr;
  const double* charges = nullptr;
};

/** @brief Device copies of an EriPlan, with the primitives in the kernel's precision. */
template <typename T>
struct EriDevice {
  const EriPair* pairs = nullptr;
  const CuestPrimPair<T>* prims = nullptr;
  const EriQuad* quads = nullptr;
  const EriTask* tasks = nullptr;
  const T* boys = nullptr;
};

/* Launchers implemented in cuest_kernels.cu (plain C++ entry points so the
   kernel launch lives in the same translation unit as the kernel). */
int cuest_cuda_launch_one_electron(const DeviceBasis& db, int which, bool fp32, double* out, int ld,
                                   int nwork);
/* Computes every class into packed, which must be zero.  Does not wait. */
template <typename T>
int cuest_cuda_launch_eri(const EriDevice<T>& dev, const EriPlan& plan, bool rys, double* packed,
                          CUstream_st* const* streams, int nstreams);
/* Copies packed to the blocks in places, or to the nbf^4 tensor without places. */
int cuest_cuda_launch_store(const EriPair* pairs, const EriQuad* quads, const EriPlace* places,
                            const double* scale, const EriPlan& plan, const double* packed, int nbf,
                            double* out);

}  // namespace cuest

#endif /* CUEST_CUDA_BACKEND_H */
