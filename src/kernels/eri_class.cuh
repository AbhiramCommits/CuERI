/**
 * @file eri_class.cuh
 * @brief All components of one contracted shell quartet, computed by one thread.
 *
 * The shells' angular momenta are template parameters, so every scratch array has
 * exactly the size its class needs.  The Boys values, the Hermite tables and the
 * Rys roots are built once per primitive quartet and shared by all components.
 *
 * The same code runs in the CUDA kernels and in eri_plan.cpp on the host, which
 * is how the class code is tested on machines without a GPU.
 *
 * Shells are ordered LA >= LB, LC >= LD.
 */
#ifndef CUEST_ERI_CLASS_CUH
#define CUEST_ERI_CLASS_CUH

#include <math.h>

#include "../cuest_macros.h"
#include "boys.cuh"
#include "eri_md.cuh"
#include "eri_rys.cuh"

/** @brief One primitive pair; cK is c_a c_b exp(-ab/p |A-B|^2). */
template <typename T>
struct CuestPrimPair {
  T p, half_inv_p;
  T P[3], PA[3], PB[3];
  T cK;
};

/* ---- Boys function by Taylor expansion around a tabulated point ---------- */

/** @brief Table points per unit of T. */
constexpr int CUEST_BOYS_GRID = 16;
constexpr int CUEST_BOYS_POINTS = 30 * CUEST_BOYS_GRID + 1;
/** @brief Taylor terms; the first dropped one is below (1/32)^7 / 7! = 6e-15. */
constexpr int CUEST_BOYS_TERMS = 7;
/** @brief Orders stored per point: up to CUEST_MAX_LTOT plus the Taylor terms. */
constexpr int CUEST_BOYS_ORDERS = CUEST_MAX_LTOT + CUEST_BOYS_TERMS;
constexpr int CUEST_BOYS_TABLE_SIZE = CUEST_BOYS_POINTS * CUEST_BOYS_ORDERS;

/** @brief F_0..F_L at x, from a table of F_m(i / CUEST_BOYS_GRID). */
template <int L, typename T>
CUEST_HD inline void cuest_boys_table(T x, const T* table, T* F) {
  if (x < T(CUEST_BOYS_MID_MAX)) {
    const int i = static_cast<int>(x * T(CUEST_BOYS_GRID) + T(0.5));
    const T d = T(i) / T(CUEST_BOYS_GRID) - x;
    const T* g = &table[i * CUEST_BOYS_ORDERS + L];
    T v = g[CUEST_BOYS_TERMS - 1];
    for (int k = CUEST_BOYS_TERMS - 1; k > 0; --k)
      v = g[k - 1] + v * d / T(k);
    F[L] = v;
    if (L > 0) {
      const T e = exp(-x);
      for (int m = L - 1; m >= 0; --m)
        F[m] = (T(2) * x * F[m + 1] + e) / T(2 * m + 1);
    }
  } else {
    const T e = exp(-x);
    const T inv = T(1) / x;
    F[0] = T(0.5) * (sqrt(T(CUEST_BOYS_PI) * inv) - e * inv); /* erfc to first order */
    for (int m = 0; m < L; ++m)
      F[m + 1] = (T(2 * m + 1) * F[m] - e) * T(0.5) * inv;
  }
}

/* ---- Index helpers ------------------------------------------------------- */

CUEST_HD constexpr int cuest_ncart(int l) {
  return (l + 1) * (l + 2) / 2;
}
/** @brief Number of (tx,ty,tz) with tx+ty+tz <= l. */
CUEST_HD constexpr int cuest_nherm(int l) {
  return (l + 1) * (l + 2) * (l + 3) / 6;
}
/** @brief Position of (tx,ty,tz) in a table ordered by total order. */
CUEST_HD inline int cuest_herm_index(int tx, int ty, int tz) {
  const int n = tx + ty + tz;
  return n * (n + 1) * (n + 2) / 6 + tx * (n + 1) - tx * (tx - 1) / 2 + ty;
}
/** @brief Cartesian powers of component k of an s, p or d shell (order of shell.cuh). */
template <int L>
CUEST_HD inline void cuest_cart_powers(int k, int l[3]) {
  /* two bits per component */
  constexpr int xs = L == 0 ? 0 : (L == 1 ? 1 : 2 | 1 << 2 | 1 << 4);
  constexpr int ys = L == 0 ? 0 : (L == 1 ? 1 << 2 : 1 << 2 | 2 << 6 | 1 << 8);
  l[0] = (xs >> (2 * k)) & 3;
  l[1] = (ys >> (2 * k)) & 3;
  l[2] = L - l[0] - l[1];
}

/* ---- Shared tables ------------------------------------------------------- */

/** @brief Hermite coefficients E(i,j,t) for i<=LA, j<=LB, without the prefactor K. */
template <int LA, int LB, typename T>
CUEST_HD inline void cuest_e_tables(const CuestPrimPair<T>& s,
                                    T E[3][(LA + 1) * (LB + 1) * (LA + LB + 1)]) {
  constexpr int NT = LA + LB + 1;
  for (int d = 0; d < 3; ++d) {
    E[d][0] = T(1);
    for (int i = 0; i <= LA; ++i)
      for (int j = 0; j <= LB; ++j) {
        const int n = i + j;
        if (n == 0)
          continue;
        const T* from =
            i > 0 ? &E[d][((i - 1) * (LB + 1) + j) * NT] : &E[d][(i * (LB + 1) + j - 1) * NT];
        const T x = i > 0 ? s.PA[d] : s.PB[d];
        T* to = &E[d][(i * (LB + 1) + j) * NT];
        for (int t = 0; t <= n; ++t) {
          T v = T(0);
          if (t < n)
            v += x * from[t];
          if (t > 0)
            v += s.half_inv_p * from[t - 1];
          if (t + 1 < n)
            v += T(t + 1) * from[t + 1];
          to[t] = v;
        }
      }
  }
}

/**
 * @brief Hermite Coulomb table R(tx,ty,tz), scaled by pre, in one buffer.
 *
 * Going from auxiliary index n+1 to n, order N needs only orders N-1 and N-2 of the
 * previous step, so the orders are updated from high to low in place.
 */
template <int L, typename T>
CUEST_HD inline void cuest_r_table(T alpha, const T D[3], const T* F, T pre, T* R) {
  T seed[L + 1];
  T power = pre;
  for (int n = 0; n <= L; ++n) {
    seed[n] = power * F[n];
    power *= T(-2) * alpha;
  }
  R[0] = seed[L];
  for (int n = L - 1; n >= 0; --n) {
    for (int order = L - n; order >= 1; --order)
      for (int tx = 0; tx <= order; ++tx)
        for (int ty = 0; ty <= order - tx; ++ty) {
          const int tz = order - tx - ty;
          T v;
          if (tx > 0) {
            v = D[0] * R[cuest_herm_index(tx - 1, ty, tz)];
            if (tx > 1)
              v += T(tx - 1) * R[cuest_herm_index(tx - 2, ty, tz)];
          } else if (ty > 0) {
            v = D[1] * R[cuest_herm_index(tx, ty - 1, tz)];
            if (ty > 1)
              v += T(ty - 1) * R[cuest_herm_index(tx, ty - 2, tz)];
          } else {
            v = D[2] * R[cuest_herm_index(tx, ty, tz - 1)];
            if (tz > 1)
              v += T(tz - 1) * R[cuest_herm_index(tx, ty, tz - 2)];
          }
          R[cuest_herm_index(tx, ty, tz)] = v;
        }
    R[0] = seed[n];
  }
}

/** @brief Adds the bra side: out[ab * stride] += sum_t E^ab_t h_t. */
template <int LA, int LB, typename T>
CUEST_HD inline void cuest_bra_transform(const T E[3][(LA + 1) * (LB + 1) * (LA + LB + 1)],
                                         const T* h, T* out, int stride) {
  constexpr int NT = LA + LB + 1;
  for (int ka = 0; ka < cuest_ncart(LA); ++ka)
    for (int kb = 0; kb < cuest_ncart(LB); ++kb) {
      int la[3], lb[3];
      cuest_cart_powers<LA>(ka, la);
      cuest_cart_powers<LB>(kb, lb);
      const T* ex = &E[0][(la[0] * (LB + 1) + lb[0]) * NT];
      const T* ey = &E[1][(la[1] * (LB + 1) + lb[1]) * NT];
      const T* ez = &E[2][(la[2] * (LB + 1) + lb[2]) * NT];
      T sum = T(0);
      for (int tx = 0; tx <= la[0] + lb[0]; ++tx)
        for (int ty = 0; ty <= la[1] + lb[1]; ++ty) {
          const T exy = ex[tx] * ey[ty];
          for (int tz = 0; tz <= la[2] + lb[2]; ++tz)
            sum += exy * ez[tz] * h[cuest_herm_index(tx, ty, tz)];
        }
      out[(ka * cuest_ncart(LB) + kb) * stride] += sum;
    }
}

/* ---- One quartet --------------------------------------------------------- */

/**
 * @brief McMurchie-Davidson: adds the quartet for bra primitives [b0,b1) to out.
 *
 * @param out na*nb*nc*nd values, last index fastest, without component scales.
 */
template <typename T, int LA, int LB, int LC, int LD>
CUEST_HD inline void cuest_quartet_md(const CuestPrimPair<T>* bra, int b0, int b1,
                                      const CuestPrimPair<T>* ket, int nket, const T* boys,
                                      T* out) {
  constexpr int LAB = LA + LB, LCD = LC + LD, L = LAB + LCD;
  constexpr int NAB = cuest_nherm(LAB);
  constexpr int NCD = cuest_ncart(LC) * cuest_ncart(LD);
  /* Summing over the ket primitives before the bra step saves work but needs
     NCD*NAB values of scratch; the largest classes go one component at a time. */
  constexpr bool HOIST = NCD * NAB <= 200;
  constexpr int NTK = LCD + 1;
  T Eab[3][(LA + 1) * (LB + 1) * (LAB + 1)];
  T Ecd[3][(LC + 1) * (LD + 1) * (LCD + 1)];
  T R[cuest_nherm(L)];
  T F[L + 1];
  T H[HOIST ? NCD * NAB : NAB];

  for (int ib = b0; ib < b1; ++ib) {
    const CuestPrimPair<T> s = bra[ib];
    cuest_e_tables<LA, LB, T>(s, Eab);
    if (HOIST)
      for (int k = 0; k < NCD * NAB; ++k)
        H[HOIST ? k : 0] = T(0);
    for (int ik = 0; ik < nket; ++ik) {
      const CuestPrimPair<T> r = ket[ik];
      cuest_e_tables<LC, LD, T>(r, Ecd);
      const T sum_pq = s.p + r.p;
      const T prod_pq = s.p * r.p;
      const T alpha = prod_pq / sum_pq;
      const T D[3] = {s.P[0] - r.P[0], s.P[1] - r.P[1], s.P[2] - r.P[2]};
      cuest_boys_table<L, T>(alpha * (D[0] * D[0] + D[1] * D[1] + D[2] * D[2]), boys, F);
      const T pre = T(CUEST_TWO_PI_5_2) * s.cK * r.cK / (prod_pq * sqrt(sum_pq));
      cuest_r_table<L, T>(alpha, D, F, pre, R);

      for (int kc = 0; kc < cuest_ncart(LC); ++kc)
        for (int kd = 0; kd < cuest_ncart(LD); ++kd) {
          int lc[3], ld[3];
          cuest_cart_powers<LC>(kc, lc);
          cuest_cart_powers<LD>(kd, ld);
          const int kcd = kc * cuest_ncart(LD) + kd;
          const T* ex = &Ecd[0][(lc[0] * (LD + 1) + ld[0]) * NTK];
          const T* ey = &Ecd[1][(lc[1] * (LD + 1) + ld[1]) * NTK];
          const T* ez = &Ecd[2][(lc[2] * (LD + 1) + ld[2]) * NTK];
          T* h = HOIST ? &H[HOIST ? kcd * NAB : 0] : H;
          for (int order = 0; order <= LAB; ++order)
            for (int tx = 0; tx <= order; ++tx)
              for (int ty = 0; ty <= order - tx; ++ty) {
                const int tz = order - tx - ty;
                T sum = T(0);
                for (int ux = 0; ux <= lc[0] + ld[0]; ++ux)
                  for (int uy = 0; uy <= lc[1] + ld[1]; ++uy) {
                    const T exy = ex[ux] * ey[uy];
                    for (int uz = 0; uz <= lc[2] + ld[2]; ++uz) {
                      const T v = exy * ez[uz] * R[cuest_herm_index(tx + ux, ty + uy, tz + uz)];
                      sum += ((ux + uy + uz) & 1) ? -v : v;
                    }
                  }
                const int it = cuest_herm_index(tx, ty, tz);
                h[it] = HOIST ? h[it] + sum : sum;
              }
          if (!HOIST)
            cuest_bra_transform<LA, LB, T>(Eab, h, &out[kcd], NCD);
        }
    }
    if (HOIST)
      for (int kcd = 0; kcd < NCD; ++kcd)
        cuest_bra_transform<LA, LB, T>(Eab, &H[HOIST ? kcd * NAB : 0], &out[kcd], NCD);
  }
}

/** @brief The same quartet by Rys quadrature (used as an independent check). */
template <typename T, int LA, int LB, int LC, int LD>
CUEST_HD inline void cuest_quartet_rys(const CuestPrimPair<T>* bra, int b0, int b1,
                                       const CuestPrimPair<T>* ket, int nket, T* out) {
  constexpr int L = LA + LB + LC + LD;
  constexpr int NROOTS = L / 2 + 1;
  constexpr int NKET1D = (LC + 1) * (LD + 1);
  T Eab[3][(LA + 1) * (LB + 1) * (LA + LB + 1)];
  T Ecd[3][NKET1D * (LC + LD + 1)];
  T G[3][(LA + 1) * (LB + 1) * NKET1D];

  for (int ib = b0; ib < b1; ++ib) {
    const CuestPrimPair<T> s = bra[ib];
    cuest_e_tables<LA, LB, T>(s, Eab);
    for (int ik = 0; ik < nket; ++ik) {
      const CuestPrimPair<T> r = ket[ik];
      cuest_e_tables<LC, LD, T>(r, Ecd);
      const T sum_pq = s.p + r.p;
      const T prod_pq = s.p * r.p;
      const T alpha = prod_pq / sum_pq;
      const T D[3] = {s.P[0] - r.P[0], s.P[1] - r.P[1], s.P[2] - r.P[2]};
      const double x = static_cast<double>(alpha * (D[0] * D[0] + D[1] * D[1] + D[2] * D[2]));
      double F[2 * CUEST_RYS_MAX_ROOTS], u[CUEST_RYS_MAX_ROOTS], w[CUEST_RYS_MAX_ROOTS];
      cuest_boys_vec(2 * NROOTS - 1, x, F);
      cuest_rys_rule(x, NROOTS, F, u, w);
      const T pre = T(CUEST_TWO_PI_5_2) * s.cK * r.cK / (prod_pq * sqrt(sum_pq)) * T(F[0]);

      for (int root = 0; root < NROOTS; ++root) {
        const T g = sqrt(T(2) * alpha) * T(sqrt(u[root]));
        for (int d = 0; d < 3; ++d) {
          const T z = g * D[d];
          T he[L + 1]; /* g^m He_m(z) */
          he[0] = T(1);
          for (int m = 1; m <= L; ++m)
            he[m] = g * (z * he[m - 1] - (m > 1 ? T(m - 1) * g * he[m > 1 ? m - 2 : 0] : T(0)));
          for (int ij = 0; ij < (LA + 1) * (LB + 1); ++ij)
            for (int kl = 0; kl < NKET1D; ++kl) {
              const int nt = ij / (LB + 1) + ij % (LB + 1);
              const int nu = kl / (LD + 1) + kl % (LD + 1);
              T sum = T(0);
              for (int t = 0; t <= nt; ++t)
                for (int v = 0; v <= nu; ++v) {
                  const T term =
                      Eab[d][ij * (LA + LB + 1) + t] * Ecd[d][kl * (LC + LD + 1) + v] * he[t + v];
                  sum += (t & 1) ? -term : term;
                }
              G[d][ij * NKET1D + kl] = sum;
            }
        }
        const T weight = pre * T(w[root]);
        int n = 0;
        for (int ka = 0; ka < cuest_ncart(LA); ++ka)
          for (int kb = 0; kb < cuest_ncart(LB); ++kb)
            for (int kc = 0; kc < cuest_ncart(LC); ++kc)
              for (int kd = 0; kd < cuest_ncart(LD); ++kd, ++n) {
                int la[3], lb[3], lc[3], ld[3];
                cuest_cart_powers<LA>(ka, la);
                cuest_cart_powers<LB>(kb, lb);
                cuest_cart_powers<LC>(kc, lc);
                cuest_cart_powers<LD>(kd, ld);
                T value = weight;
                for (int d = 0; d < 3; ++d)
                  value *= G[d][(la[d] * (LB + 1) + lb[d]) * NKET1D + lc[d] * (LD + 1) + ld[d]];
                out[n] += value;
              }
      }
    }
  }
}

/* ---- The 21 classes ------------------------------------------------------ */

/** @brief Pair classes ss, ps, pp, ds, dp, dd are 0..5. */
constexpr int CUEST_NUM_PAIR_CLASSES = 6;
constexpr int CUEST_NUM_ERI_CLASSES = 21;
CUEST_HD constexpr int cuest_pair_class(int la, int lb) {
  return la * (la + 1) / 2 + lb;
}
/** @brief Class of a quartet whose bra pair class is not below its ket's. */
CUEST_HD constexpr int cuest_eri_class(int bra, int ket) {
  return bra * (bra + 1) / 2 + ket;
}

/** @brief X(class id, LA, LB, LC, LD) for every class. */
#define CUEST_FOR_EACH_ERI_CLASS(X)                                                           \
  X(0, 0, 0, 0, 0)                                                                            \
  X(1, 1, 0, 0, 0)                                                                            \
  X(2, 1, 0, 1, 0)                                                                            \
  X(3, 1, 1, 0, 0) X(4, 1, 1, 1, 0) X(5, 1, 1, 1, 1) X(6, 2, 0, 0, 0) X(7, 2, 0, 1, 0)        \
      X(8, 2, 0, 1, 1) X(9, 2, 0, 2, 0) X(10, 2, 1, 0, 0) X(11, 2, 1, 1, 0) X(12, 2, 1, 1, 1) \
          X(13, 2, 1, 2, 0) X(14, 2, 1, 2, 1) X(15, 2, 2, 0, 0) X(16, 2, 2, 1, 0)             \
              X(17, 2, 2, 1, 1) X(18, 2, 2, 2, 0) X(19, 2, 2, 2, 1) X(20, 2, 2, 2, 2)

/** @brief Primitive quartets per thread; longer quartets are split over their bra. */
constexpr int CUEST_TASK_PRIMS = 64;
/** @brief Bra primitives per task for a ket with nket primitives. */
CUEST_HD inline int cuest_task_step(int nket) {
  return nket >= CUEST_TASK_PRIMS ? 1 : CUEST_TASK_PRIMS / nket;
}

#endif /* CUEST_ERI_CLASS_CUH */
