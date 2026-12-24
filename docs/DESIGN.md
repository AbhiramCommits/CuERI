# Design notes

## Opaque handles

`cuestHandle_t` and `cuestBasis_t` are pointers to incomplete structs.  Callers
never see the layout, which lets the library change its internal basis
representation (flat SoA device buffers, added contraction columns, different
normalisation bookkeeping) without breaking the ABI.  Handles are created and
destroyed by the library; `cuestDestroy(NULL)` and `cuestBasisDestroy(NULL)` are
documented no-ops so cleanup code does not need special cases.

The handle owns build-time configuration that is not per-call: the compute
backend (selected when the library is compiled and, at runtime, when a CUDA
device is present) and the ERI algorithm.  The algorithm is a handle property
because it is a performance/accuracy choice that applies to a whole computation,
not to a single tensor.

## Status codes instead of exceptions

Every entry point returns `cuestStatus_t` and the header is C99-clean.  C++
exceptions are caught at the boundary and mapped:

* `std::bad_alloc` -> `CUEST_OUT_OF_MEMORY`
* malformed arguments -> `CUEST_INVALID_VALUE`
* angular momentum above d -> `CUEST_NOT_SUPPORTED`
* a missing CUDA backend -> `CUEST_NOT_SUPPORTED`
* anything else -> `CUEST_INTERNAL_ERROR`

`cuestGetErrorString` returns a pointer to a static string, so it is safe to call
from any thread and never allocates.  The current API deliberately does not
expose a per-thread "last error" buffer: all the information a caller needs is
the status code, and adding a message buffer would make the ABI harder to keep
stable.

## Precision as a per-call parameter

`cuestPrecision_t` is passed to every numerical entry point rather than being
fixed on the handle.  A caller may want fp64 for the SCF and fp32 for a
throughput study in the same process, and the fp32 path is a distinct template
instantiation, not a post-hoc cast.  The output buffer is always `double*`: the
precision parameter controls the accumulation, which is what the error study is
about, and keeping one output type avoids a second ABI surface.

## Tensor versus batch entry points

`cuestERITensor` is the convenience path: it enumerates canonical shell
quartets, applies Schwarz screening, fills the eight permutational symmetries
and reports statistics.  It is what the RHF script and the benchmark use.

`cuestERIBatch` exists for callers that already know which quartets they need
(for example a screened list produced elsewhere, or a distributed computation
that owns a slice of the tensor).  It takes explicit shell indices and optional
byte offsets, computes exactly those blocks and does not assume symmetry.  The
two entry points share the same per-quartet kernel. On the CPU a batch result and the
corresponding tensor block are bit-for-bit identical; on the GPU they can differ in the
last digits, because bra and ket may be swapped (`tests/test_batch_api.cpp`).

The batch block layout is `(fa, fb, fc, fd)` with `fa` running over the
functions of shell `i` first, matching the tensor's `(mu, nu, la, si)` indexing.

## One copy of the mathematics

`src/cuest_macros.h` defines `CUEST_HD` as `__host__ __device__` under nvcc and
as nothing otherwise.  Every integral routine lives in a header under
`src/kernels/`, uses only plain arithmetic and the global math functions, and is
compiled twice: once into the CPU backend and once into the CUDA kernels.  There
is no second implementation of the recurrences to keep in sync; the only
backend-specific code is the launch/traversal layer.

The reference implementation under `src/reference/` is deliberately separate and
is linked only so the tests can call it.  It shares the data structures but not
the algorithms.

## Data files

Molecules and bases are plain JSON committed to the repository.  The basis files
are produced by `scripts/dump_basis.py` from PySCF and contain only exponents and
raw contraction coefficients; normalisation is applied by the C++ loader on
every run, so the interpretation of the coefficients is in one place.  This
keeps the build offline and the data reviewable in a diff.

The loader resolves the basis directory from `CUEST_DATA_DIR`, then from the
compile-time `CUEST_DATA_DIR_DEFAULT` (the source `data/` directory).  The
environment override is what makes the precision stress study able to generate
temporary bases without touching the repository.

## CUDA layout

Two-electron integrals start from a plan that the host builds (`src/eri_plan.cpp`):

* Each contraction column counts as a shell. A pair of shells is stored with its larger
  angular momentum first and carries its list of primitive pairs, so the exponentials and
  the product centres are computed once. Primitive pairs with a prefactor below 1e-20 are
  dropped.
* The eight permutations of a quartet have the same value, so ordering the pairs leaves 21
  angular-momentum classes instead of 81.
* Pairs with the same class and the same number of primitives sit next to each other, so
  threads that run side by side do equal work.

On the device there are two steps. In the first, one thread computes every component of one
quartet, with one kernel per class. It builds the Boys values and the recurrence tables once
per primitive quartet and shares them between the components. The first version used one
thread per component, which rebuilt them up to 1,296 times. A quartet with more than 64
primitive quartets is split over several threads, which add up their parts with atomics.
The second step copies the values to the tensor or to the caller's blocks.

`T, LA, LB, LC, LD` are template parameters, so scratch arrays have the size of their class.
The Boys function is a Taylor expansion around a tabulated point, with the table computed on
the host by `cuest_boys_vec`. Primitive data is prepared in fp64 and converted once for fp32.

All of this except the launch code also compiles for the host. `tests/test_eri_plan.cpp` runs
it there against the CPU backend, so most mistakes show up without a GPU.

The one-electron kernel still uses one thread per matrix element.

At Tier C (no CUDA toolkit) the CUDA sources are not compiled; the parity test
records that fact instead of silently passing.
