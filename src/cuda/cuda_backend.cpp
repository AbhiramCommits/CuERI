/**
 * @file cuda_backend.cpp
 * @brief CUDA backend host driver: device buffers, transfers and timing.
 */
#include "cuda/cuda_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace cuest {
namespace {

struct DeviceBuffers {
  int* shell_L = nullptr;
  int* shell_atom = nullptr;
  int* shell_nprim = nullptr;
  int* shell_nctr = nullptr;
  int* shell_func_off = nullptr;
  int* prim_off = nullptr;
  int* coeff_off = nullptr;
  double* exps = nullptr;
  double* coeffs = nullptr;
  double* centers = nullptr;
  double* charges = nullptr;
  size_t nexps = 0, ncoeff = 0;

  ~DeviceBuffers() { release(); }

  void release() {
    cudaFree(shell_L);
    cudaFree(shell_atom);
    cudaFree(shell_nprim);
    cudaFree(shell_nctr);
    cudaFree(shell_func_off);
    cudaFree(prim_off);
    cudaFree(coeff_off);
    cudaFree(exps);
    cudaFree(coeffs);
    cudaFree(centers);
    cudaFree(charges);
    shell_L = shell_atom = shell_nprim = shell_nctr = shell_func_off = nullptr;
    prim_off = coeff_off = nullptr;
    exps = coeffs = centers = charges = nullptr;
  }
};

template <typename T>
bool upload(T*& dst, const std::vector<T>& src) {
  if (src.empty()) {
    dst = nullptr;
    return true;
  }
  if (cudaMalloc(&dst, sizeof(T) * src.size()) != cudaSuccess)
    return false;
  return cudaMemcpy(dst, src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool build_device_basis(const BasisData& basis, DeviceBuffers& buf, DeviceBasis& db) {
  std::vector<int> shell_L, shell_atom, shell_nprim, shell_nctr, shell_func_off, prim_off,
      coeff_off;
  std::vector<double> exps, coeffs;
  int eoff = 0, coff = 0;
  for (const PrimShell& s : basis.shells) {
    shell_L.push_back(s.L);
    shell_atom.push_back(s.atom);
    shell_nprim.push_back(s.nprim);
    shell_nctr.push_back(s.nctr);
    shell_func_off.push_back(s.func_offset);
    prim_off.push_back(eoff);
    coeff_off.push_back(coff);
    for (double e : s.exps)
      exps.push_back(e);
    for (double c : s.cn)
      coeffs.push_back(c);
    eoff += s.nprim;
    coff += static_cast<int>(s.cn.size());
  }
  db.nshells = basis.nshells;
  db.nbf = basis.nbf;
  db.natoms = basis.natoms;
  db.shell_L = nullptr;
  if (!upload(buf.shell_L, shell_L) || !upload(buf.shell_atom, shell_atom) ||
      !upload(buf.shell_nprim, shell_nprim) || !upload(buf.shell_nctr, shell_nctr) ||
      !upload(buf.shell_func_off, shell_func_off) || !upload(buf.prim_off, prim_off) ||
      !upload(buf.coeff_off, coeff_off) || !upload(buf.exps, exps) || !upload(buf.coeffs, coeffs) ||
      !upload(buf.centers, basis.atom_xyz) || !upload(buf.charges, basis.atom_Z))
    return false;
  db.shell_L = buf.shell_L;
  db.shell_atom = buf.shell_atom;
  db.shell_nprim = buf.shell_nprim;
  db.shell_nctr = buf.shell_nctr;
  db.shell_func_off = buf.shell_func_off;
  db.prim_off = buf.prim_off;
  db.coeff_off = buf.coeff_off;
  db.exps = buf.exps;
  db.coeffs = buf.coeffs;
  db.centers = buf.centers;
  db.charges = buf.charges;
  return true;
}

/**
 * Copy a large result to ordinary host memory.  The transfer goes through two pinned
 * buffers: while the GPU fills one, the host threads empty the other.
 */
bool copy_to_host(double* dst, const double* src, size_t bytes) {
  constexpr size_t CHUNK = size_t{16} << 20;
  if (bytes < 2 * CHUNK)
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
  static std::mutex mutex; /* the buffers are kept: pinning memory is slow */
  static char* pinned[2] = {};
  const std::lock_guard<std::mutex> lock(mutex);
  for (char*& p : pinned)
    if (!p && cudaMallocHost(&p, CHUNK) != cudaSuccess) {
      p = nullptr;
      return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
  cudaStream_t stream;
  if (cudaStreamCreate(&stream) != cudaSuccess)
    return false;
  const char* from = reinterpret_cast<const char*>(src);
  char* to = reinterpret_cast<char*>(dst);
  const size_t chunks = (bytes + CHUNK - 1) / CHUNK;
  const auto size = [&](size_t c) { return std::min(CHUNK, bytes - c * CHUNK); };
  bool ok =
      cudaMemcpyAsync(pinned[0], from, size(0), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
  for (size_t c = 0; ok && c < chunks; ++c) {
    ok = cudaStreamSynchronize(stream) == cudaSuccess;
    if (ok && c + 1 < chunks)
      ok = cudaMemcpyAsync(pinned[(c + 1) % 2], from + (c + 1) * CHUNK, size(c + 1),
                           cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    if (!ok)
      break;
    constexpr size_t PIECE = size_t{1} << 20;
    const char* full = pinned[c % 2];
    const long pieces = static_cast<long>((size(c) + PIECE - 1) / PIECE);
#if defined(CUEST_USE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (long i = 0; i < pieces; ++i) {
      const size_t at = static_cast<size_t>(i) * PIECE;
      std::memcpy(to + c * CHUNK + at, full + at, std::min(PIECE, size(c) - at));
    }
  }
  cudaStreamSynchronize(stream);
  cudaStreamDestroy(stream);
  return ok;
}

/** Device memory that is freed when it goes out of scope. */
template <typename T>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data_); }
  bool allocate(size_t n) { return n == 0 || cudaMalloc(&data_, sizeof(T) * n) == cudaSuccess; }
  bool copy_from(const std::vector<T>& src) { return upload(data_, src); }
  T* get() const { return data_; }

 private:
  T* data_ = nullptr;
};

/** The uploaded plan and its packed results. */
struct PlanOnDevice {
  Buffer<EriPair> pairs;
  Buffer<EriQuad> quads;
  Buffer<EriTask> tasks;
  Buffer<double> packed;
};

template <typename T>
cuestStatus_t compute(const EriPlan& plan, const PlanOnDevice& on_device, cuestEriAlgo_t algo) {
  std::vector<CuestPrimPair<T>> host_prims;
  host_prims.reserve(plan.prims.size());
  for (const CuestPrimPair<double>& s : plan.prims)
    host_prims.push_back({T(s.p),
                          T(s.half_inv_p),
                          {T(s.P[0]), T(s.P[1]), T(s.P[2])},
                          {T(s.PA[0]), T(s.PA[1]), T(s.PA[2])},
                          {T(s.PB[0]), T(s.PB[1]), T(s.PB[2])},
                          T(s.cK)});
  static const std::vector<double> table = eri_boys_table();
  Buffer<CuestPrimPair<T>> prims;
  Buffer<T> boys;
  if (!prims.copy_from(host_prims) || !boys.copy_from(std::vector<T>(table.begin(), table.end())))
    return CUEST_OUT_OF_MEMORY;
  EriDevice<T> dev;
  dev.pairs = on_device.pairs.get();
  dev.prims = prims.get();
  dev.quads = on_device.quads.get();
  dev.tasks = on_device.tasks.get();
  dev.boys = boys.get();
  constexpr int NSTREAMS = 4;
  cudaStream_t streams[NSTREAMS] = {};
  for (cudaStream_t& s : streams)
    if (cudaStreamCreate(&s) != cudaSuccess)
      return CUEST_INTERNAL_ERROR;
  const int launched = cuest_cuda_launch_eri(dev, plan, algo == CUEST_ERI_ALGO_RYS,
                                             on_device.packed.get(), streams, NSTREAMS);
  /* Faults inside a kernel only show up once it has finished. */
  const cudaError_t finished = cudaDeviceSynchronize();
  for (const cudaStream_t s : streams)
    cudaStreamDestroy(s);
  if (launched != cudaSuccess || finished != cudaSuccess) {
    std::fprintf(stderr, "cuERI: ERI kernels failed: %s\n",
                 cudaGetErrorString(launched != cudaSuccess ? static_cast<cudaError_t>(launched)
                                                            : finished));
    return CUEST_INTERNAL_ERROR;
  }
  return CUEST_SUCCESS;
}

/** Upload a plan and compute its packed integrals. */
cuestStatus_t run_plan(const EriPlan& plan, cuestPrecision_t precision, cuestEriAlgo_t algo,
                       PlanOnDevice& on_device) {
  if (!on_device.pairs.copy_from(plan.pairs) || !on_device.quads.copy_from(plan.quads) ||
      !on_device.tasks.copy_from(plan.tasks) || !on_device.packed.allocate(plan.packed))
    return CUEST_OUT_OF_MEMORY;
  if (plan.packed > 0 &&
      cudaMemset(on_device.packed.get(), 0, sizeof(double) * plan.packed) != cudaSuccess)
    return CUEST_INTERNAL_ERROR;
  return precision == CUEST_FP32 ? compute<float>(plan, on_device, algo)
                                 : compute<double>(plan, on_device, algo);
}

/** Copy packed integrals to out on the device, which has room for the result. */
cuestStatus_t store(const EriPlan& plan, const PlanOnDevice& on_device, int nbf, double* out) {
  Buffer<EriPlace> places;
  Buffer<double> scale;
  if (!places.copy_from(plan.places) ||
      !scale.copy_from(std::vector<double>(
          &plan.scale[0][0], &plan.scale[0][0] + sizeof(plan.scale) / sizeof(double))))
    return CUEST_OUT_OF_MEMORY;
  const int launched =
      cuest_cuda_launch_store(on_device.pairs.get(), on_device.quads.get(), places.get(),
                              scale.get(), plan, on_device.packed.get(), nbf, out);
  return launched == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess ? CUEST_SUCCESS
                                                                           : CUEST_INTERNAL_ERROR;
}

}  // namespace

cuestStatus_t cuda_one_electron(const BasisData& basis, int which, cuestPrecision_t precision,
                                double* out, int ld) {
  DeviceBuffers buf;
  DeviceBasis db;
  if (!build_device_basis(basis, buf, db))
    return CUEST_OUT_OF_MEMORY;
  const size_t n = static_cast<size_t>(basis.nbf) * ld;
  double* d_out = nullptr;
  if (cudaMalloc(&d_out, sizeof(double) * n) != cudaSuccess)
    return CUEST_OUT_OF_MEMORY;
  cudaMemset(d_out, 0, sizeof(double) * n);
  const int rc =
      cuest_cuda_launch_one_electron(db, which, precision == CUEST_FP32, d_out, ld, basis.nbf);
  if (rc != 0) {
    cudaFree(d_out);
    return CUEST_INTERNAL_ERROR;
  }
  if (cudaMemcpy2D(out, sizeof(double) * ld, d_out, sizeof(double) * ld, sizeof(double) * basis.nbf,
                   basis.nbf, cudaMemcpyDeviceToHost) != cudaSuccess) {
    cudaFree(d_out);
    return CUEST_INTERNAL_ERROR;
  }
  cudaFree(d_out);
  return CUEST_SUCCESS;
}

cuestStatus_t cuda_schwarz(const BasisData& basis, double* q_pair) {
  const EriPlan plan = eri_plan_schwarz(basis);
  PlanOnDevice on_device;
  const cuestStatus_t st = run_plan(plan, CUEST_FP64, CUEST_ERI_ALGO_MD, on_device);
  if (st != CUEST_SUCCESS)
    return st;
  std::vector<double> packed(plan.packed);
  if (cudaMemcpy(packed.data(), on_device.packed.get(), sizeof(double) * packed.size(),
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return CUEST_INTERNAL_ERROR;
  eri_plan_bounds(basis, plan, packed.data(), q_pair);
  return CUEST_SUCCESS;
}

cuestStatus_t cuda_eri_tensor(const BasisData& basis, cuestPrecision_t precision,
                              cuestEriAlgo_t algo, double screen_tol, double* eri,
                              cuestEriStats_t* stats) {
  if (!eri)
    return CUEST_INVALID_VALUE;
  std::vector<double> bounds;
  if (screen_tol > 0.0) {
    bounds.resize(static_cast<size_t>(basis.nshells) * basis.nshells);
    const cuestStatus_t st = cuda_schwarz(basis, bounds.data());
    if (st != CUEST_SUCCESS)
      return st;
  }
  const double* bound_data = bounds.empty() ? nullptr : bounds.data();
  const EriPlan plan = eri_plan_tensor(basis, bound_data, screen_tol);

  const size_t n = static_cast<size_t>(basis.nbf);
  const size_t bytes = sizeof(double) * n * n * n * n;
  Buffer<double> d_eri;
  PlanOnDevice on_device;
  if (!d_eri.allocate(n * n * n * n))
    return CUEST_OUT_OF_MEMORY;
  if (cudaMemset(d_eri.get(), 0, bytes) != cudaSuccess)
    return CUEST_INTERNAL_ERROR;
  /* kernel_ms covers the uploads and both kernel steps, not the copy to the host. */
  const auto start = std::chrono::steady_clock::now();
  cuestStatus_t st = run_plan(plan, precision, algo, on_device);
  if (st == CUEST_SUCCESS)
    st = store(plan, on_device, basis.nbf, d_eri.get());
  if (st != CUEST_SUCCESS)
    return st;
  const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - start;
  if (!copy_to_host(eri, d_eri.get(), bytes))
    return CUEST_INTERNAL_ERROR;
  if (stats) {
    eri_count_quartets(basis, bound_data, screen_tol, &stats->quartets_total,
                       &stats->quartets_screened);
    stats->primitive_pairs = 0;
    stats->kernel_ms = ms.count();
    stats->max_shell_am = basis.max_am;
  }
  return CUEST_SUCCESS;
}

cuestStatus_t cuda_eri_batch(const BasisData& basis, const cuestQuartet_t* quartets, int nquartets,
                             cuestPrecision_t precision, cuestEriAlgo_t algo, double* out,
                             const size_t* offsets) {
  if (nquartets < 0 || (nquartets > 0 && (!quartets || !out)))
    return CUEST_INVALID_VALUE;
  if (nquartets == 0)
    return CUEST_SUCCESS;
  /* Blocks are back to back in input order on the device, whatever the caller's
     offsets are. */
  std::vector<size_t> start(static_cast<size_t>(nquartets) + 1, 0);
  for (int iq = 0; iq < nquartets; ++iq) {
    size_t size = 1;
    for (const int id : {quartets[iq].i, quartets[iq].j, quartets[iq].k, quartets[iq].l}) {
      if (id < 0 || id >= basis.nshells)
        return CUEST_INVALID_VALUE;
      const PrimShell& s = basis.shells[static_cast<size_t>(id)];
      size *= static_cast<size_t>(s.nctr) * s.ncomp();
    }
    start[iq + 1] = start[iq] + size;
  }
  const EriPlan plan = eri_plan_batch(basis, quartets, nquartets, start.data());
  PlanOnDevice on_device;
  Buffer<double> d_out;
  if (!d_out.allocate(start.back()))
    return CUEST_OUT_OF_MEMORY;
  cuestStatus_t st = run_plan(plan, precision, algo, on_device);
  if (st == CUEST_SUCCESS)
    st = store(plan, on_device, basis.nbf, d_out.get());
  if (st != CUEST_SUCCESS)
    return st;
  std::vector<double> copy(offsets ? start.back() : 0);
  double* host = offsets ? copy.data() : out;
  if (cudaMemcpy(host, d_out.get(), sizeof(double) * start.back(), cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    return CUEST_INTERNAL_ERROR;
  if (offsets)
    for (int iq = 0; iq < nquartets; ++iq)
      std::copy(copy.begin() + static_cast<std::ptrdiff_t>(start[iq]),
                copy.begin() + static_cast<std::ptrdiff_t>(start[iq + 1]), out + offsets[iq]);
  return CUEST_SUCCESS;
}

}  // namespace cuest
