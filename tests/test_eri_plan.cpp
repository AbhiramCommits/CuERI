/**
 * @file test_eri_plan.cpp
 * @brief The class-specialised ERI code used on the GPU, run on the host.
 *
 * Compares whole tensors, Schwarz bounds and permuted batches with the CPU
 * backend, for both methods and precisions, and for a basis with general
 * contractions.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cuest_internal.h"
#include "eri_plan.h"

using namespace cuest;

namespace {

int failures = 0;

void check(const std::string& what, const std::vector<double>& a, const std::vector<double>& b,
           double tol) {
  double dev = 0.0;
  for (size_t k = 0; k < a.size(); ++k)
    dev = std::isnan(b[k]) ? INFINITY : std::max(dev, std::fabs(a[k] - b[k]));
  std::printf("  %-40s max difference %.2e\n", what.c_str(), dev);
  if (!(dev <= tol))
    ++failures;
}

bool load(const char* molecule, const char* name, BasisData& basis) {
  Molecule mol;
  std::string err;
  const std::string path = std::string(CUEST_SOURCE_DIR) + "/data/molecules/" + molecule + ".json";
  return load_molecule(path, mol, err) && build_basis(mol, name, basis, err);
}

/** Give every shell with several primitives a second contraction column. */
void add_columns(BasisData& basis) {
  int offset = 0;
  for (PrimShell& s : basis.shells) {
    if (s.nprim > 1) {
      const std::vector<double> first = s.cn;
      for (int k = 0; k < s.ncomp(); ++k)
        for (int p = 0; p < s.nprim; ++p)
          s.cn.push_back(first[static_cast<size_t>(k) * s.nprim + p] * (p % 2 ? -0.5 : 0.8));
      s.nctr = 2;
    }
    s.func_offset = offset;
    offset += s.nctr * s.ncomp();
  }
  basis.nbf = offset;
}

void compare(const std::string& name, const BasisData& basis) {
  const size_t n = static_cast<size_t>(basis.nbf), nsh = static_cast<size_t>(basis.nshells);
  std::printf("%s\n", name.c_str());

  std::vector<double> q_cpu(nsh * nsh), q(nsh * nsh);
  cpu_schwarz(basis, q_cpu.data());
  const EriPlan diagonal = eri_plan_schwarz(basis);
  std::vector<double> packed(diagonal.packed, 0.0);
  eri_plan_run(diagonal, CUEST_FP64, CUEST_ERI_ALGO_MD, packed.data());
  eri_plan_bounds(basis, diagonal, packed.data(), q.data());
  check("Schwarz bounds", q_cpu, q, 1e-10);

  std::vector<double> cpu(n * n * n * n), eri(n * n * n * n, 0.0);
  cuestEriStats_t stats{};
  cpu_eri_tensor(basis, CUEST_FP64, CUEST_ERI_ALGO_MD, 0.0, cpu.data(), &stats);
  const EriPlan plan = eri_plan_tensor(basis, nullptr, 0.0);
  for (const cuestEriAlgo_t algo : {CUEST_ERI_ALGO_MD, CUEST_ERI_ALGO_RYS})
    for (const cuestPrecision_t precision : {CUEST_FP64, CUEST_FP32}) {
      packed.assign(plan.packed, 0.0);
      std::fill(eri.begin(), eri.end(), 0.0);
      const auto t0 = std::chrono::steady_clock::now();
      eri_plan_run(plan, precision, algo, packed.data());
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      eri_plan_scatter(plan, packed.data(), basis.nbf, eri.data());
      std::string what = algo == CUEST_ERI_ALGO_MD ? "MD" : "Rys";
      what += precision == CUEST_FP64 ? " fp64" : " fp32";
      check("tensor, " + what, cpu, eri, precision == CUEST_FP64 ? 1e-11 : 2e-4);
      std::printf("    %.1f ms on one thread\n", ms);
    }

  /* Screening must drop the same shell quartets as the CPU backend. */
  std::vector<double> cpu_screened(cpu.size());
  cpu_eri_tensor(basis, CUEST_FP64, CUEST_ERI_ALGO_MD, 1e-6, cpu_screened.data(), &stats);
  size_t total = 0, screened = 0;
  eri_count_quartets(basis, q.data(), 1e-6, &total, &screened);
  if (total != stats.quartets_total || screened != stats.quartets_screened) {
    std::printf("  screening differs: %zu/%zu, CPU %zu/%zu\n", screened, total,
                static_cast<size_t>(stats.quartets_screened),
                static_cast<size_t>(stats.quartets_total));
    ++failures;
  }
  const EriPlan small = eri_plan_tensor(basis, q.data(), 1e-6);
  packed.assign(small.packed, 0.0);
  std::fill(eri.begin(), eri.end(), 0.0);
  eri_plan_run(small, CUEST_FP64, CUEST_ERI_ALGO_MD, packed.data());
  eri_plan_scatter(small, packed.data(), basis.nbf, eri.data());
  check("tensor, screened at 1e-6", cpu_screened, eri, 1e-11);

  /* Random quartets in any shell order, with gaps between the blocks. */
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> shell(0, basis.nshells - 1);
  std::vector<cuestQuartet_t> quartets(400);
  std::vector<size_t> offsets;
  size_t size = 0;
  for (cuestQuartet_t& it : quartets) {
    it = {shell(rng), shell(rng), shell(rng), shell(rng)};
    offsets.push_back(size);
    size_t block = 1;
    for (const int id : {it.i, it.j, it.k, it.l})
      block *= static_cast<size_t>(basis.shells[id].nctr * basis.shells[id].ncomp());
    size += block + 3;
  }
  std::vector<double> a(size, -7.0), b(size, -7.0);
  cpu_eri_batch(basis, quartets.data(), 400, CUEST_FP64, CUEST_ERI_ALGO_MD, a.data(),
                offsets.data());
  const EriPlan batch = eri_plan_batch(basis, quartets.data(), 400, offsets.data());
  packed.assign(batch.packed, 0.0);
  eri_plan_run(batch, CUEST_FP64, CUEST_ERI_ALGO_MD, packed.data());
  eri_plan_place(batch, packed.data(), b.data());
  check("400 random quartets as a batch", a, b, 1e-11);
}

void check_boys() {
  const std::vector<double> table = eri_boys_table();
  double worst = 0.0;
  for (int i = 0; i <= 60000; ++i) {
    const double x = i * 1e-3 + 1e-5;
    double exact[CUEST_MAX_LTOT + 1], fast[CUEST_MAX_LTOT + 1];
    cuest_boys_vec(CUEST_MAX_LTOT, x, exact);
    cuest_boys_table<CUEST_MAX_LTOT, double>(x, table.data(), fast);
    for (int m = 0; m <= CUEST_MAX_LTOT; ++m)
      worst = std::max(worst, std::fabs(fast[m] / exact[m] - 1.0));
  }
  std::printf("Boys table: worst relative difference %.2e\n", worst);
  if (!(worst < 1e-12))
    ++failures;
}

}  // namespace

int main() {
  check_boys();
  const char* cases[][2] = {{"h2", "sto-3g"}, {"h2o", "6-31g*"}, {"ch4", "6-31g*"}};
  for (const auto& c : cases) {
    BasisData basis;
    if (!load(c[0], c[1], basis))
      return 1;
    compare(std::string(c[0]) + " / " + c[1], basis);
  }
  BasisData general;
  if (!load("h2o", "6-31g*", general))
    return 1;
  add_columns(general);
  compare("h2o / 6-31g* with a second contraction column", general);
  std::printf("test_eri_plan: %s\n", failures == 0 ? "passed" : "FAILED");
  return failures == 0 ? 0 : 1;
}
