/**
 * @file eri_plan.cpp
 * @brief Builds, and on the host also runs, the work lists of eri_plan.h.
 */
#include "eri_plan.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>

namespace cuest {
namespace {

/** One contraction column of a shell: from here on a shell of its own. */
struct Segment {
  int shell, ctr, L, func;
};

/** Tasks per class to aim for, enough to fill a large GPU several times. */
constexpr size_t TASKS_PER_CLASS = 1 << 18;
/** Upper limit, so that no thread runs much longer than its neighbours. */
constexpr size_t MAX_TASK_PRIMS = 64;

/** Pairs whose prefactor is below this cannot reach an integral in fp64. */
constexpr double PAIR_CUTOFF = 1e-20;

struct Builder {
  explicit Builder(const BasisData& b) : basis(b) {
    for (int s = 0; s < basis.nshells; ++s) {
      const PrimShell& shell = basis.shells[static_cast<size_t>(s)];
      first_segment.push_back(static_cast<int>(segments.size()));
      for (int c = 0; c < shell.nctr; ++c)
        segments.push_back({s, c, shell.L, shell.func_offset + c * shell.ncomp()});
    }
    for (auto& row : plan.scale)
      std::fill(std::begin(row), std::end(row), 1.0);
    /* All primitives of a shell share one factor per component, so it is applied
       once to the finished integral. */
    for (const PrimShell& s : basis.shells) {
      int big = 0;
      for (int p = 1; p < s.nprim; ++p)
        if (std::fabs(s.coeff(0, 0)[p]) > std::fabs(s.coeff(0, 0)[big]))
          big = p;
      for (int k = 0; k < s.ncomp(); ++k)
        plan.scale[s.L][k] = s.coeff(0, k)[big] / s.coeff(0, 0)[big];
    }
    build_pairs();
  }

  void build_pairs() {
    const int n = static_cast<int>(segments.size());
    struct Raw {
      int i, j, cls;
      std::vector<CuestPrimPair<double>> prims;
    };
    std::vector<Raw> raw;
    raw.reserve(static_cast<size_t>(n) * (n + 1) / 2);
    for (int a = 0; a < n; ++a)
      for (int b = 0; b <= a; ++b) {
        int i = a, j = b;
        if (segments[i].L < segments[j].L)
          std::swap(i, j);
        raw.push_back({i, j, cuest_pair_class(segments[i].L, segments[j].L), primitives(i, j)});
      }
    std::vector<int> order(raw.size());
    std::iota(order.begin(), order.end(), 0);
    /* Threads that run side by side should do equal work: keep pairs of one class
       with equal primitive counts together. */
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
      return std::make_tuple(-raw[x].cls, raw[x].prims.size()) <
             std::make_tuple(-raw[y].cls, raw[y].prims.size());
    });
    pair_index.assign(static_cast<size_t>(n) * n, 0);
    for (const int k : order) {
      const Raw& r = raw[k];
      const int id = static_cast<int>(plan.pairs.size());
      pair_index[static_cast<size_t>(r.i) * n + r.j] = id;
      pair_index[static_cast<size_t>(r.j) * n + r.i] = id;
      plan.pairs.push_back({segments[r.i].func, segments[r.j].func,
                            static_cast<int>(plan.prims.size()), static_cast<int>(r.prims.size())});
      pair_class.push_back(r.cls);
      pair_segments.push_back({r.i, r.j});
      plan.prims.insert(plan.prims.end(), r.prims.begin(), r.prims.end());
    }
  }

  std::vector<CuestPrimPair<double>> primitives(int i, int j) const {
    const Segment &si = segments[i], &sj = segments[j];
    const PrimShell &a = basis.shells[si.shell], &b = basis.shells[sj.shell];
    const double* A = &basis.atom_xyz[3 * static_cast<size_t>(a.atom)];
    const double* B = &basis.atom_xyz[3 * static_cast<size_t>(b.atom)];
    double dist2 = 0.0;
    for (int d = 0; d < 3; ++d)
      dist2 += (A[d] - B[d]) * (A[d] - B[d]);
    std::vector<CuestPrimPair<double>> out;
    for (int pa = 0; pa < a.nprim; ++pa)
      for (int pb = 0; pb < b.nprim; ++pb) {
        CuestPrimPair<double> r;
        const double ea = a.exps[pa], eb = b.exps[pb];
        r.p = ea + eb;
        r.half_inv_p = 0.5 / r.p;
        r.cK = a.coeff(si.ctr, 0)[pa] * b.coeff(sj.ctr, 0)[pb] * std::exp(-ea * eb / r.p * dist2);
        if (std::fabs(r.cK) < PAIR_CUTOFF)
          continue;
        for (int d = 0; d < 3; ++d) {
          r.P[d] = (ea * A[d] + eb * B[d]) / r.p;
          /* written so that the difference is exact when the centres coincide */
          r.PA[d] = eb / r.p * (B[d] - A[d]);
          r.PB[d] = ea / r.p * (A[d] - B[d]);
        }
        out.push_back(r);
      }
    return out;
  }

  void begin_class(int bra_class, int ket_class) {
    EriClassRange& c = plan.classes[cuest_eri_class(bra_class, ket_class)];
    static const int ls[CUEST_NUM_PAIR_CLASSES][2] = {{0, 0}, {1, 0}, {1, 1},
                                                      {2, 0}, {2, 1}, {2, 2}};
    c.quad0 = plan.quads.size();
    c.task0 = plan.tasks.size();
    c.out0 = plan.packed;
    c.ncomp[0] = cuest_ncart(ls[bra_class][0]);
    c.ncomp[1] = cuest_ncart(ls[bra_class][1]);
    c.ncomp[2] = cuest_ncart(ls[ket_class][0]);
    c.ncomp[3] = cuest_ncart(ls[ket_class][1]);
  }
  void add(int bra, int ket) { plan.quads.push_back({bra, ket}); }
  void end_class(int bra_class, int ket_class) {
    EriClassRange& c = plan.classes[cuest_eri_class(bra_class, ket_class)];
    c.nquad = plan.quads.size() - c.quad0;
    /* A small class gets short tasks: its run time is that of its longest thread. */
    const auto nprim = [&](int pair) { return static_cast<size_t>(plan.pairs[pair].nprim); };
    size_t total = 0;
    for (size_t q = c.quad0; q < plan.quads.size(); ++q)
      total += nprim(plan.quads[q].bra) * nprim(plan.quads[q].ket);
    c.task_prims =
        static_cast<int>(std::min(MAX_TASK_PRIMS, std::max<size_t>(1, total / TASKS_PER_CLASS)));
    for (size_t q = 0; q < c.nquad; ++q) {
      const EriQuad quad = plan.quads[c.quad0 + q];
      const int nbra = plan.pairs[quad.bra].nprim, nket = plan.pairs[quad.ket].nprim;
      if (nbra == 0 || nket == 0)
        continue;
      const int step = cuest_task_step(nket, c.task_prims);
      for (int part = 0; part * step < nbra; ++part)
        plan.tasks.push_back({static_cast<int>(q), part});
    }
    c.ntask = plan.tasks.size() - c.task0;
    plan.packed += c.nquad * static_cast<size_t>(c.size());
  }

  const BasisData& basis;
  EriPlan plan;
  std::vector<Segment> segments;
  std::vector<int> first_segment;
  std::vector<int> pair_index;
  std::vector<int> pair_class;
  std::vector<std::array<int, 2>> pair_segments;
};

template <typename T>
CuestPrimPair<T> cast(const CuestPrimPair<double>& s) {
  CuestPrimPair<T> r;
  r.p = T(s.p);
  r.half_inv_p = T(s.half_inv_p);
  r.cK = T(s.cK);
  for (int d = 0; d < 3; ++d) {
    r.P[d] = T(s.P[d]);
    r.PA[d] = T(s.PA[d]);
    r.PB[d] = T(s.PB[d]);
  }
  return r;
}

template <typename T, int LA, int LB, int LC, int LD>
void run_class(const EriPlan& plan, const EriClassRange& c,
               const std::vector<CuestPrimPair<T>>& prims, const std::vector<T>& boys, bool rys,
               double* packed) {
  constexpr int N = cuest_ncart(LA) * cuest_ncart(LB) * cuest_ncart(LC) * cuest_ncart(LD);
  for (size_t i = 0; i < c.ntask; ++i) {
    const EriTask task = plan.tasks[c.task0 + i];
    const EriQuad quad = plan.quads[c.quad0 + task.quad];
    const EriPair bra = plan.pairs[quad.bra], ket = plan.pairs[quad.ket];
    const int step = cuest_task_step(ket.nprim, c.task_prims);
    const int b0 = task.part * step, b1 = std::min(bra.nprim, b0 + step);
    T values[N] = {};
    if (rys)
      cuest_quartet_rys<T, LA, LB, LC, LD>(&prims[bra.first], b0, b1, &prims[ket.first], ket.nprim,
                                           values);
    else
      cuest_quartet_md<T, LA, LB, LC, LD>(&prims[bra.first], b0, b1, &prims[ket.first], ket.nprim,
                                          boys.data(), values);
    double* out = &packed[c.out0 + static_cast<size_t>(task.quad) * N];
    for (int k = 0; k < N; ++k)
      out[k] += static_cast<double>(values[k]);
  }
}

template <typename T>
void run_all(const EriPlan& plan, bool rys, double* packed) {
  std::vector<CuestPrimPair<T>> prims(plan.prims.size());
  std::transform(plan.prims.begin(), plan.prims.end(), prims.begin(), cast<T>);
  const std::vector<double> table = eri_boys_table();
  const std::vector<T> boys(table.begin(), table.end());
#define CUEST_RUN(ID, LA, LB, LC, LD) \
  run_class<T, LA, LB, LC, LD>(plan, plan.classes[ID], prims, boys, rys, packed);
  CUEST_FOR_EACH_ERI_CLASS(CUEST_RUN)
#undef CUEST_RUN
}

/** Calls f(quad index, class, component indices, scaled value) for every value. */
template <typename F>
void for_each_value(const EriPlan& plan, const double* packed, F f) {
  const auto level = [](int ncomp) { return ncomp == 1 ? 0 : (ncomp == 3 ? 1 : 2); };
  for (const EriClassRange& c : plan.classes) {
    const double* s[4];
    for (int k = 0; k < 4; ++k)
      s[k] = plan.scale[level(c.ncomp[k])];
    const double* v = &packed[c.out0];
    for (size_t q = c.quad0; q < c.quad0 + c.nquad; ++q)
      for (int a = 0; a < c.ncomp[0]; ++a)
        for (int b = 0; b < c.ncomp[1]; ++b)
          for (int k = 0; k < c.ncomp[2]; ++k)
            for (int l = 0; l < c.ncomp[3]; ++l, ++v)
              f(q, a, b, k, l, *v * s[0][a] * s[1][b] * s[2][k] * s[3][l]);
  }
}

}  // namespace

EriPlan eri_plan_tensor(const BasisData& basis, const double* bounds, double tol) {
  Builder b(basis);
  const int npairs = static_cast<int>(b.plan.pairs.size());
  std::vector<double> q(static_cast<size_t>(npairs), 1.0);
  if (bounds)
    for (int k = 0; k < npairs; ++k)
      q[k] = bounds[static_cast<size_t>(b.segments[b.pair_segments[k][0]].shell) * basis.nshells +
                    b.segments[b.pair_segments[k][1]].shell];
  /* Runs of pairs with equal class and primitive count. */
  std::vector<int> start;
  for (int k = 0; k < npairs; ++k)
    if (k == 0 || b.pair_class[k] != b.pair_class[k - 1] ||
        b.plan.pairs[k].nprim != b.plan.pairs[k - 1].nprim)
      start.push_back(k);
  const int nruns = static_cast<int>(start.size());
  start.push_back(npairs);

  for (int c1 = CUEST_NUM_PAIR_CLASSES - 1; c1 >= 0; --c1)
    for (int c2 = c1; c2 >= 0; --c2) {
      b.begin_class(c1, c2);
      for (int x = 0; x < nruns; ++x) {
        if (b.pair_class[start[x]] != c1)
          continue;
        for (int y = c1 == c2 ? x : 0; y < nruns; ++y) {
          if (b.pair_class[start[y]] != c2)
            continue;
          for (int bra = start[x]; bra < start[x + 1]; ++bra)
            for (int ket = x == y ? bra : start[y]; ket < start[y + 1]; ++ket)
              if (!bounds || !(q[bra] * q[ket] < tol))
                b.add(bra, ket);
        }
      }
      b.end_class(c1, c2);
    }
  return std::move(b.plan);
}

EriPlan eri_plan_schwarz(const BasisData& basis) {
  Builder b(basis);
  const int npairs = static_cast<int>(b.plan.pairs.size());
  for (int c = CUEST_NUM_PAIR_CLASSES - 1; c >= 0; --c) {
    b.begin_class(c, c);
    for (int k = 0; k < npairs; ++k)
      if (b.pair_class[k] == c)
        b.add(k, k);
    b.end_class(c, c);
  }
  return std::move(b.plan);
}

void eri_plan_bounds(const BasisData& basis, const EriPlan& plan, const double* packed,
                     double* q_pair) {
  const size_t n = static_cast<size_t>(basis.nshells);
  std::vector<int> shell_of(static_cast<size_t>(basis.nbf));
  for (int s = 0; s < basis.nshells; ++s) {
    const PrimShell& shell = basis.shells[static_cast<size_t>(s)];
    std::fill_n(shell_of.begin() + shell.func_offset, shell.nctr * shell.ncomp(), s);
  }
  std::fill_n(q_pair, n * n, 0.0);
  /* Contraction columns share a shell bound: the largest (ij|ij) is on the diagonal. */
  for_each_value(plan, packed, [&](size_t q, int, int, int, int, double v) {
    const EriPair& p = plan.pairs[plan.quads[q].bra];
    double& bound = q_pair[static_cast<size_t>(shell_of[p.func_i]) * n + shell_of[p.func_j]];
    bound = std::max(bound, std::fabs(v));
  });
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j)
      q_pair[i * n + j] = q_pair[j * n + i] =
          std::sqrt(std::max(q_pair[i * n + j], q_pair[j * n + i]));
}

EriPlan eri_plan_batch(const BasisData& basis, const cuestQuartet_t* quartets, int nquartets,
                       const size_t* offsets) {
  Builder b(basis);
  const size_t nseg = b.segments.size();
  struct Item {
    int bra, ket, cls;
    EriPlace place;
  };
  std::vector<Item> items;
  for (int iq = 0; iq < nquartets; ++iq) {
    const int ids[4] = {quartets[iq].i, quartets[iq].j, quartets[iq].k, quartets[iq].l};
    const PrimShell* sh[4];
    size_t stride[4];
    for (int k = 0; k < 4; ++k)
      sh[k] = &basis.shells[static_cast<size_t>(ids[k])];
    stride[3] = 1;
    for (int k = 2; k >= 0; --k)
      stride[k] = stride[k + 1] * static_cast<size_t>(sh[k + 1]->nctr * sh[k + 1]->ncomp());
    const int columns = sh[0]->nctr * sh[1]->nctr * sh[2]->nctr * sh[3]->nctr;
    for (int c = 0; c < columns; ++c) {
      int rest = c, seg[4];
      size_t base = offsets[iq];
      for (int k = 3; k >= 0; --k) {
        const int ctr = rest % sh[k]->nctr;
        rest /= sh[k]->nctr;
        seg[k] = b.first_segment[ids[k]] + ctr;
        base += stride[k] * static_cast<size_t>(ctr * sh[k]->ncomp());
      }
      int slot[4] = {0, 1, 2, 3}; /* caller's index in each canonical position */
      int pair[2];
      for (int side = 0; side < 2; ++side) {
        pair[side] = b.pair_index[static_cast<size_t>(seg[2 * side]) * nseg + seg[2 * side + 1]];
        if (b.pair_segments[pair[side]][0] != seg[2 * side])
          std::swap(slot[2 * side], slot[2 * side + 1]);
      }
      if (b.pair_class[pair[0]] < b.pair_class[pair[1]]) {
        std::swap(pair[0], pair[1]);
        std::swap(slot[0], slot[2]);
        std::swap(slot[1], slot[3]);
      }
      Item item;
      item.bra = pair[0];
      item.ket = pair[1];
      item.cls = cuest_eri_class(b.pair_class[pair[0]], b.pair_class[pair[1]]);
      item.place.base = base;
      for (int k = 0; k < 4; ++k)
        item.place.stride[k] = stride[slot[k]];
      items.push_back(item);
    }
  }
  std::vector<size_t> order(items.size());
  std::iota(order.begin(), order.end(), size_t{0});
  const auto key = [&](size_t k) {
    const Item& it = items[k];
    return std::make_tuple(it.cls, b.plan.pairs[it.bra].nprim, b.plan.pairs[it.ket].nprim);
  };
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return key(x) < key(y); });
  size_t next = 0;
  for (int c1 = 0; c1 < CUEST_NUM_PAIR_CLASSES; ++c1)
    for (int c2 = 0; c2 <= c1; ++c2) {
      b.begin_class(c1, c2);
      for (; next < order.size() && items[order[next]].cls == cuest_eri_class(c1, c2); ++next) {
        b.add(items[order[next]].bra, items[order[next]].ket);
        b.plan.places.push_back(items[order[next]].place);
      }
      b.end_class(c1, c2);
    }
  return std::move(b.plan);
}

std::vector<double> eri_boys_table() {
  std::vector<double> table(CUEST_BOYS_TABLE_SIZE);
  for (int i = 0; i < CUEST_BOYS_POINTS; ++i)
    cuest_boys_vec(CUEST_BOYS_ORDERS - 1, static_cast<double>(i) / CUEST_BOYS_GRID,
                   &table[static_cast<size_t>(i) * CUEST_BOYS_ORDERS]);
  return table;
}

void eri_plan_run(const EriPlan& plan, cuestPrecision_t precision, cuestEriAlgo_t algo,
                  double* packed) {
  if (precision == CUEST_FP32)
    run_all<float>(plan, algo == CUEST_ERI_ALGO_RYS, packed);
  else
    run_all<double>(plan, algo == CUEST_ERI_ALGO_RYS, packed);
}

void eri_plan_scatter(const EriPlan& plan, const double* packed, int nbf, double* eri) {
  const size_t n = static_cast<size_t>(nbf);
  for_each_value(plan, packed, [&](size_t q, int a, int b, int c, int d, double v) {
    const EriPair &bra = plan.pairs[plan.quads[q].bra], &ket = plan.pairs[plan.quads[q].ket];
    const size_t i = static_cast<size_t>(bra.func_i + a), j = static_cast<size_t>(bra.func_j + b);
    const size_t k = static_cast<size_t>(ket.func_i + c), l = static_cast<size_t>(ket.func_j + d);
    for (const size_t ij : {i * n + j, j * n + i})
      for (const size_t kl : {k * n + l, l * n + k})
        eri[ij * n * n + kl] = eri[kl * n * n + ij] = v;
  });
}

void eri_plan_place(const EriPlan& plan, const double* packed, double* out) {
  for_each_value(plan, packed, [&](size_t q, int a, int b, int c, int d, double v) {
    const EriPlace& p = plan.places[q];
    out[p.base + a * p.stride[0] + b * p.stride[1] + c * p.stride[2] + d * p.stride[3]] = v;
  });
}

void eri_count_quartets(const BasisData& basis, const double* bounds, double tol, size_t* total,
                        size_t* screened) {
  std::vector<double> q;
  for (size_t i = 0; i < static_cast<size_t>(basis.nshells); ++i)
    for (size_t j = 0; j <= i; ++j)
      q.push_back(bounds ? bounds[i * static_cast<size_t>(basis.nshells) + j] : 0.0);
  *total = q.size() * (q.size() + 1) / 2;
  *screened = 0;
  if (bounds)
    for (size_t a = 0; a < q.size(); ++a)
      for (size_t b = 0; b <= a; ++b)
        *screened += q[a] * q[b] < tol;
}

}  // namespace cuest
