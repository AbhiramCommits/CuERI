# cuERI

A C++17/CUDA library for the Gaussian-basis integrals behind Hartree–Fock and DFT.
From a molecule and an s/p/d basis it computes the overlap, kinetic and nuclear
matrices and the two-electron repulsion tensor `(μν|λσ)`, on the CPU or an NVIDIA GPU.

It has a C99 API with status codes, Python bindings and a CMake package. Conventions
follow PySCF/libcint with Cartesian, unit-normalized functions.

Results were measured on an NVIDIA A40 with nine threads of an Intel Xeon Gold 6342
and CUDA 12.8, unless a section says otherwise.

## How it works

- **McMurchie–Davidson** recurrences expand each Gaussian product in Hermite
  Gaussians and build the integrals from the Boys function.
- **Rys quadrature** is a second method for the same integrals, used as a check.
  Its roots are built at run time from the Boys moments.
- **Boys function:** a Taylor series for `T < 1e-8`, downward recursion up to
  `T = 30`, then `erf` with upward recursion. Upward recursion at small `T` would
  cancel and lose the high orders that d shells need.
- **Schwarz screening** drops shell quartets whose bound is below a tolerance.
- **One set of kernel headers** (`src/kernels/*.cuh`) is compiled for both the CPU
  (OpenMP) and the GPU.
- **On the GPU**, quartets are grouped into 81 angular-momentum classes, each with its
  own compiled kernel. A quartet gets one block of 128 threads, and each thread
  computes one component.

```
include/cuest/    public C header
src/              API, basis loader, CPU backend
src/kernels/      integral code shared by CPU and GPU
src/cuda/         CUDA backend
python/cuest/     Python bindings
tests/, bench/    CTest and pytest suites, CPU benchmark
scripts/          validation, SCF, benchmark and report scripts
```

## Results

### Accuracy against PySCF/libcint, on the GPU

Water, methane and benzene, each in STO-3G, 6-31G and 6-31G\*. The error is the largest
absolute difference divided by the largest reference value in the shell class.

| integrals | fp64 | fp32 |
|---|---|---|
| overlap, kinetic, nuclear | 4.0e-14 | 1.6e-06 |
| two-electron | 5.4e-14 | 1.9e-06 |

The largest difference between the GPU and CPU backends was 2.1e-14, over the
one-electron matrices, Schwarz bounds and both ERI methods for the same nine cases.

### Hartree–Fock energy from GPU integrals

A NumPy SCF that uses only cuERI integrals, compared with PySCF. In the fp32 column
only the two-electron integrals are single precision.

| molecule | basis | E(PySCF) / Ha | difference, fp64 | difference, fp32 |
|---|---|---|---|---|
| water | STO-3G | -74.9630231385 | 1.2e-11 | 1.4e-06 |
| water | 6-31G | -75.9839744727 | 1.5e-11 | 1.9e-07 |
| water | 6-31G\* | -76.0105049883 | 1.7e-11 | 1.4e-07 |
| methane | STO-3G | -39.7267404369 | 1.8e-12 | 1.8e-06 |
| methane | 6-31G | -40.1804220317 | 2.6e-11 | 3.0e-06 |
| methane | 6-31G\* | -40.1950910741 | 3.1e-11 | 3.0e-06 |
| benzene | STO-3G | -227.8910044176 | 6.6e-11 | 3.2e-05 |
| benzene | 6-31G | -230.6232832377 | 2.0e-12 | 2.2e-05 |
| benzene | 6-31G\* | -230.7021607398 | 3.0e-10 | 2.1e-05 |

### Speed: the GPU is slower than nine CPU threads

Median of three runs for the full tensor, in ms. GPU times include transfers.

| molecule | basis | GPU fp64 | GPU fp32 | CPU, 1 thread | CPU, 9 threads | libcint, 9 threads |
|---|---|---|---|---|---|---|
| hydrogen | STO-3G | 16.9 | 8.2 | 0.3 | 0.3 | 0.1 |
| water | STO-3G | 46.4 | 32.8 | 6.8 | 1.9 | 0.5 |
| water | 6-31G | 110 | 78.4 | 23.8 | 3.7 | 1.6 |
| water | 6-31G\* | 190 | 130 | 40.1 | 4.9 | 2.4 |
| methane | 6-31G | 112 | 88.9 | 66.2 | 8.7 | 4.7 |
| benzene | STO-3G | 445 | 324 | 2,088 | 313 | 197 |
| benzene | 6-31G | 1,422 | 986 | 7,529 | 1,186 | 789 |
| benzene | 6-31G\* | 3,048 | 1,935 | 17,889 | 2,332 | 1,415 |

The GPU beats one CPU thread on benzene and loses everywhere to nine threads and to
libcint, which is timed without screening or permutation symmetry.

An A40 does fp64 arithmetic at 1/32 of its fp32 rate, yet fp32 is at most 2.1 times
faster here, so arithmetic is probably not the limit. The likely causes, not yet
tested, are in the thread layout:

- A block always has 128 threads, but an (ss|ss) quartet has one component, so 127 idle.
- Every kernel reserves the scratch space of the largest class, about 18,700 bytes per thread
  in fp64, even for (ss|ss).
- Small molecules spread a few quartets over up to 81 separate launches.

### Registers

From the compiler, for the A40's architecture (sm_86). All 162 kernels compile without
register spills. The occupancy is the limit that the registers allow, not a measurement.

| precision | registers per thread | stack per thread | occupancy limit |
|---|---|---|---|
| fp64 | 126–157 | 18,656–18,736 bytes | 18.75–25% |
| fp32 | 95–128 | 9,728–9,808 bytes | 25–31.25% |

### Boys function, precision and screening

These come from the CPU backend on an Apple M3.

- 3,900 Boys values against SciPy: worst relative error 4.94e-14.
- Nearly equal exponents and nearly coincident centres: worst fp32 error 1.18e-06 (scaled).
- Screening at 1e-8 skips 0% of quartets for water/6-31G\*, 7.5% for benzene/STO-3G and
  11.0% for benzene/6-31G. The largest error, 9.50e-09, stays below the tolerance.

Full tables are in [`results/RESULTS.md`](results/RESULTS.md).

## What is validated

| | status |
|---|---|
| CPU backend | tests and PySCF comparison; CI with GCC and Clang |
| CUDA backend, including batches | 8 CTest suites and 9 pytest checks pass on an A40; CI only compiles it |
| Hartree–Fock | nine cases against PySCF |
| Measured GPU occupancy | not done: the rented GPU did not allow access to performance counters |
| GPUs with fast fp64 (A100, H100) | not run |

## How to run

You need CMake 3.22+, a C++17 compiler and Python 3. The CUDA backend is built when
`nvcc` is found; set the architecture to match your GPU.

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pyscf matplotlib pytest
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
ctest --test-dir build --output-on-failure
.venv/bin/python -m pytest tests/python
```

`./scripts/run_all.sh` repeats every measurement and rewrites `results/`.

```python
from cuest import Cuest           # PYTHONPATH=python
lib = Cuest()
print(lib.backend())              # "cuda" or "cpu"
basis = lib.basis("data/molecules/h2o.json", "sto-3g")
S = lib.overlap(basis)            # (7, 7)
eri = lib.eri_tensor(basis)       # (7, 7, 7, 7)
```

A C example is in [`examples/water_fock.c`](examples/water_fock.c), and the full API is
documented in [`include/cuest/cuest_eri.h`](include/cuest/cuest_eri.h).

## Limitations

- s, p and d shells only; Cartesian functions only; no gradients.
- The GPU thread layout needs a redesign before the GPU is worth using for speed.
- The full tensor needs `nbf⁴` doubles in GPU memory, which limits molecule size.
- Rys is slower than McMurchie–Davidson for nearly all cases; it is kept as a check.
- An installed package finds its basis data through `CUEST_DATA_DIR` or the source path.
