/**
 * @file eri_plan.h
 * @brief Work lists for the class-specialised ERI code in kernels/eri_class.cuh.
 *
 * A plan is plain data built on the host.  The CUDA backend uploads it; on the
 * host, eri_plan_run() executes the same per-quartet code, which is how it is
 * tested without a GPU.
 */
#ifndef CUEST_ERI_PLAN_H
#define CUEST_ERI_PLAN_H

#include <array>
#include <cstddef>
#include <vector>

#include "cuest_internal.h"
#include "kernels/eri_class.cuh"

namespace cuest {

/** @brief Two contracted shells, L(i) >= L(j), and their primitive pairs. */
struct EriPair {
  int func_i, func_j; /**< First basis function of each shell. */
  int first, nprim;   /**< Range in the primitive-pair list. */
};

/** @brief Bra and ket pair of one quartet. */
struct EriQuad {
  int bra, ket;
};

/** @brief One thread's work: a slice of the bra primitives of one quartet. */
struct EriTask {
  int quad, part;
};

/** @brief Slices of the lists that belong to one angular-momentum class. */
struct EriClassRange {
  size_t quad0 = 0, nquad = 0;
  size_t task0 = 0, ntask = 0;
  size_t out0 = 0;    /**< First value in the packed output. */
  int task_prims = 1; /**< Primitive quartets per task, see cuest_task_step(). */
  int ncomp[4] = {1, 1, 1, 1};
  CUEST_HD int size() const { return ncomp[0] * ncomp[1] * ncomp[2] * ncomp[3]; }
};

/** @brief Where the values of a batched quartet go: base + sum of index * stride. */
struct EriPlace {
  size_t base;
  size_t stride[4];
};

struct EriPlan {
  std::vector<EriPair> pairs;
  std::vector<CuestPrimPair<double>> prims;
  std::vector<EriQuad> quads;
  std::vector<EriTask> tasks;
  std::vector<EriPlace> places; /**< Batches only, one per quad. */
  std::array<EriClassRange, CUEST_NUM_ERI_CLASSES> classes;
  size_t packed = 0; /**< Values in the packed output. */
  /** Normalisation of each Cartesian component relative to the first, by L. */
  double scale[CUEST_MAX_AM + 1][CUEST_MAX_CART];
};

/**
 * @brief Every canonical quartet of the tensor.
 * @param bounds nshells^2 Schwarz bounds, or nullptr for no screening.
 */
EriPlan eri_plan_tensor(const BasisData& basis, const double* bounds, double tol);

/** @brief The diagonal quartets (ij|ij) needed for Schwarz bounds. */
EriPlan eri_plan_schwarz(const BasisData& basis);
/** @brief Bounds from the packed output of eri_plan_schwarz(). */
void eri_plan_bounds(const BasisData& basis, const EriPlan& plan, const double* packed,
                     double* q_pair);

/** @brief Any list of quartets; offsets[i] is where quartet i starts in the output. */
EriPlan eri_plan_batch(const BasisData& basis, const cuestQuartet_t* quartets, int nquartets,
                       const size_t* offsets);

/** @brief The table read by cuest_boys_table(). */
std::vector<double> eri_boys_table();

/** @brief Run a plan on the host; packed must hold plan.packed zeros. */
void eri_plan_run(const EriPlan& plan, cuestPrecision_t precision, cuestEriAlgo_t algo,
                  double* packed);
/** @brief Write the packed values and their permutations to the nbf^4 tensor. */
void eri_plan_scatter(const EriPlan& plan, const double* packed, int nbf, double* eri);
/** @brief Write the packed values of a batch to its output. */
void eri_plan_place(const EriPlan& plan, const double* packed, double* out);

/** @brief Schwarz-screened quartets, counted per shell quartet as the CPU backend does. */
void eri_count_quartets(const BasisData& basis, const double* bounds, double tol, size_t* total,
                        size_t* screened);

}  // namespace cuest

#endif /* CUEST_ERI_PLAN_H */
