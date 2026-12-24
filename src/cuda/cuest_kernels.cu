/**
 * @file cuest_kernels.cu
 * @brief CUDA kernels for one- and two-electron integrals.
 *
 * The integral code is the CUEST_HD headers that the host also compiles; no
 * integral mathematics is duplicated here.
 *
 * Two-electron integrals take two steps.  In the first, one thread computes all
 * components of one shell quartet (or of a slice of its primitives) into a packed
 * buffer, with one kernel per angular-momentum class.  The second copies the
 * packed values to the tensor or the caller's blocks.
 */
#include <cuda_runtime.h>

#include "cuda/cuda_backend.h"
#include "kernels/eri_class.cuh"
#include "kernels/md_recurrence.cuh"
#include "kernels/shell.cuh"

namespace cuest {
namespace {

__device__ inline void cart_component_dev(int l, int idx, int* lx, int* ly, int* lz) {
  int k = 0;
  for (int ix = l; ix >= 0; --ix)
    for (int iy = l - ix; iy >= 0; --iy) {
      if (k == idx) {
        *lx = ix;
        *ly = iy;
        *lz = l - ix - iy;
        return;
      }
      ++k;
    }
}

template <typename T>
__device__ inline T device_prim_1e(const DeviceBasis& db, int si, int sj, int which, int ica,
                                   int icb, int ka, int kb, int pa, int pb) {
  const int Li = db.shell_L[si], Lj = db.shell_L[sj];
  int la[3], lb[3];
  cart_component_dev(Li, ka, &la[0], &la[1], &la[2]);
  cart_component_dev(Lj, kb, &lb[0], &lb[1], &lb[2]);
  T A[3], B[3];
  for (int k = 0; k < 3; ++k) {
    A[k] = T(db.centers[3 * db.shell_atom[si] + k]);
    B[k] = T(db.centers[3 * db.shell_atom[sj] + k]);
  }
  const T a = T(db.exps[db.prim_off[si] + pa]);
  const T b = T(db.exps[db.prim_off[sj] + pb]);
  const T p = a + b;
  T P[3], PA[3], PB[3], AB[3];
  for (int k = 0; k < 3; ++k) {
    P[k] = (a * A[k] + b * B[k]) / p;
    PA[k] = P[k] - A[k];
    PB[k] = P[k] - B[k];
    AB[k] = A[k] - B[k];
  }
  const T K = T(exp(-static_cast<double>(a) * static_cast<double>(b) / static_cast<double>(p) *
                    static_cast<double>(AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2])));
  T val = T(0);
  if (which == 0) {
    val = cuest_prim_overlap<T>(la, lb, p, PA, PB, K);
  } else if (which == 1) {
    val = cuest_prim_kinetic<T>(la, lb, a, b, p, PA, PB, K);
  } else {
    for (int at = 0; at < db.natoms; ++at) {
      T PC[3];
      for (int k = 0; k < 3; ++k)
        PC[k] = P[k] - T(db.centers[3 * at + k]);
      val += cuest_prim_nuclear<T>(la, lb, p, PA, PB, K, PC, T(db.charges[at]));
    }
  }
  const int nci = cuest_num_cart(Li), ncj = cuest_num_cart(Lj);
  const T ca = T(db.coeffs[db.coeff_off[si] + ((ica * nci + ka) * db.shell_nprim[si] + pa)]);
  const T cb = T(db.coeffs[db.coeff_off[sj] + ((icb * ncj + kb) * db.shell_nprim[sj] + pb)]);
  return ca * cb * val;
}

/** @brief Adds one task (see EriTask) to the packed output. */
template <typename T, bool RYS, int LA, int LB, int LC, int LD>
__global__ void cuest_eri_kernel(EriDevice<T> dev, EriClassRange c, double* packed) {
  constexpr int N = cuest_ncart(LA) * cuest_ncart(LB) * cuest_ncart(LC) * cuest_ncart(LD);
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= c.ntask)
    return;
  const EriTask task = dev.tasks[c.task0 + i];
  const EriQuad quad = dev.quads[c.quad0 + task.quad];
  const EriPair bra = dev.pairs[quad.bra];
  const EriPair ket = dev.pairs[quad.ket];
  const int step = cuest_task_step(ket.nprim, c.task_prims);
  const int b0 = task.part * step;
  const int b1 = b0 + step < bra.nprim ? b0 + step : bra.nprim;

  T values[N];
  for (int k = 0; k < N; ++k)
    values[k] = T(0);
  if constexpr (RYS)
    cuest_quartet_rys<T, LA, LB, LC, LD>(&dev.prims[bra.first], b0, b1, &dev.prims[ket.first],
                                         ket.nprim, values);
  else
    cuest_quartet_md<T, LA, LB, LC, LD>(&dev.prims[bra.first], b0, b1, &dev.prims[ket.first],
                                        ket.nprim, dev.boys, values);

  double* out = &packed[c.out0 + static_cast<size_t>(task.quad) * N];
  if (step < bra.nprim) { /* other threads add their slices to the same values */
    for (int k = 0; k < N; ++k)
      atomicAdd(&out[k], static_cast<double>(values[k]));
  } else {
    for (int k = 0; k < N; ++k)
      out[k] = static_cast<double>(values[k]);
  }
}

/** @brief Copies one class from the packed buffer to its destination, one quartet per thread. */
__global__ void cuest_eri_store_kernel(const EriPair* pairs, const EriQuad* quads,
                                       const EriPlace* places, const double* scale, EriClassRange c,
                                       const double* packed, int nbf, double* out) {
  const size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= c.nquad)
    return;
  const double* v = &packed[c.out0 + q * static_cast<size_t>(c.size())];
  const EriQuad quad = quads[c.quad0 + q];
  const EriPair bra = pairs[quad.bra];
  const EriPair ket = pairs[quad.ket];
  /* 1, 3 and 6 components are s, p and d */
  const double* s0 = &scale[c.ncomp[0] / 3 * CUEST_MAX_CART];
  const double* s1 = &scale[c.ncomp[1] / 3 * CUEST_MAX_CART];
  const double* s2 = &scale[c.ncomp[2] / 3 * CUEST_MAX_CART];
  const double* s3 = &scale[c.ncomp[3] / 3 * CUEST_MAX_CART];
  const size_t n = static_cast<size_t>(nbf);
  for (int ka = 0; ka < c.ncomp[0]; ++ka)
    for (int kb = 0; kb < c.ncomp[1]; ++kb)
      for (int kc = 0; kc < c.ncomp[2]; ++kc)
        for (int kd = 0; kd < c.ncomp[3]; ++kd, ++v) {
          const double value = *v * s0[ka] * s1[kb] * s2[kc] * s3[kd];
          if (places) {
            const EriPlace& p = places[c.quad0 + q];
            out[p.base + ka * p.stride[0] + kb * p.stride[1] + kc * p.stride[2] +
                kd * p.stride[3]] = value;
            continue;
          }
          const size_t i = static_cast<size_t>(bra.func_i + ka);
          const size_t j = static_cast<size_t>(bra.func_j + kb);
          const size_t k = static_cast<size_t>(ket.func_i + kc);
          const size_t l = static_cast<size_t>(ket.func_j + kd);
          const size_t ij = i * n + j, ji = j * n + i, kl = k * n + l, lk = l * n + k;
          const size_t nn = n * n;
          out[ij * nn + kl] = value;
          out[ij * nn + lk] = value;
          out[ji * nn + kl] = value;
          out[ji * nn + lk] = value;
          out[kl * nn + ij] = value;
          out[lk * nn + ij] = value;
          out[kl * nn + ji] = value;
          out[lk * nn + ji] = value;
        }
}

template <typename T>
__global__ void cuest_one_electron_kernel(DeviceBasis db, int which, double* out, int ld,
                                          int npairs) {
  const int ip = blockIdx.x;
  if (ip >= npairs)
    return;
  /* Unordered shell pair list reconstructed on the fly: pair index ip maps to a
     unique (i>=j) pair. */
  int i = 0, j = 0, k = 0;
  for (i = 0; i < db.nshells; ++i) {
    const int n = i + 1;
    if (k + n > ip) {
      j = ip - k;
      break;
    }
    k += n;
  }
  if (i >= db.nshells)
    return;
  const int Li = db.shell_L[i], Lj = db.shell_L[j];
  const int nca = cuest_num_cart(Li), ncb = cuest_num_cart(Lj);
  const int ma = db.shell_nctr[i] * nca, mb = db.shell_nctr[j] * ncb;
  for (int t = threadIdx.x; t < ma * mb; t += blockDim.x) {
    const int fa = t / mb, fb = t % mb;
    const int ica = fa / nca, ka = fa % nca;
    const int icb = fb / ncb, kb = fb % ncb;
    T val = T(0);
    for (int pa = 0; pa < db.shell_nprim[i]; ++pa)
      for (int pb = 0; pb < db.shell_nprim[j]; ++pb)
        val += device_prim_1e<T>(db, i, j, which, ica, icb, ka, kb, pa, pb);
    const int row = db.shell_func_off[i] + fa;
    const int col = db.shell_func_off[j] + fb;
    out[static_cast<size_t>(row) * ld + col] = static_cast<double>(val);
    if (i != j)
      out[static_cast<size_t>(col) * ld + row] = static_cast<double>(val);
  }
}

}  // namespace

/* ------------------------------------------------------------------ */
/* Host-side launchers                                                 */
/* ------------------------------------------------------------------ */

int cuest_cuda_launch_one_electron(const DeviceBasis& db, int which, bool fp32, double* out, int ld,
                                   int nwork) {
  const int npairs = db.nshells * (db.nshells + 1) / 2;
  if (npairs <= 0)
    return 0;
  if (fp32)
    cuest_one_electron_kernel<float><<<npairs, 128>>>(db, which, out, ld, npairs);
  else
    cuest_one_electron_kernel<double><<<npairs, 128>>>(db, which, out, ld, npairs);
  (void)nwork;
  return static_cast<int>(cudaGetLastError());
}

namespace {

constexpr int BLOCK = 128;

unsigned int blocks_for(size_t work) {
  return static_cast<unsigned int>((work + BLOCK - 1) / BLOCK);
}

template <typename T, bool RYS>
void launch_classes(const EriDevice<T>& dev, const EriPlan& plan, double* packed,
                    const cudaStream_t* streams, int nstreams) {
  int next = 0;
  /* The classes write to separate parts of packed, so they can overlap.  From the
     largest down, so the per-thread stack is sized once. */
  for (int id = CUEST_NUM_ERI_CLASSES - 1; id >= 0; --id) {
    const EriClassRange& c = plan.classes[id];
    if (c.ntask == 0)
      continue;
    const cudaStream_t stream = streams[next++ % nstreams];
    switch (id) {
#define CUEST_LAUNCH(ID, LA, LB, LC, LD)                             \
  case ID:                                                           \
    cuest_eri_kernel<T, RYS, LA, LB, LC, LD>                         \
        <<<blocks_for(c.ntask), BLOCK, 0, stream>>>(dev, c, packed); \
    break;
      CUEST_FOR_EACH_ERI_CLASS(CUEST_LAUNCH)
#undef CUEST_LAUNCH
    }
  }
}

}  // namespace

template <typename T>
int cuest_cuda_launch_eri(const EriDevice<T>& dev, const EriPlan& plan, bool rys, double* packed,
                          const cudaStream_t* streams, int nstreams) {
  if (rys)
    launch_classes<T, true>(dev, plan, packed, streams, nstreams);
  else
    launch_classes<T, false>(dev, plan, packed, streams, nstreams);
  return static_cast<int>(cudaGetLastError());
}
template int cuest_cuda_launch_eri<float>(const EriDevice<float>&, const EriPlan&, bool, double*,
                                          const cudaStream_t*, int);
template int cuest_cuda_launch_eri<double>(const EriDevice<double>&, const EriPlan&, bool, double*,
                                           const cudaStream_t*, int);

int cuest_cuda_launch_store(const EriPair* pairs, const EriQuad* quads, const EriPlace* places,
                            const double* scale, const EriPlan& plan, const double* packed, int nbf,
                            double* out) {
  for (const EriClassRange& c : plan.classes)
    if (c.nquad > 0)
      cuest_eri_store_kernel<<<blocks_for(c.nquad), BLOCK>>>(pairs, quads, places, scale, c, packed,
                                                             nbf, out);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace cuest
