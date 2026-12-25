# cuERI

A C++17/CUDA library for the Gaussian-basis integrals behind Hartree–Fock and DFT.
From a molecule and an s/p/d basis it computes the overlap, kinetic and nuclear
matrices and the two-electron repulsion tensor `(μν|λσ)`, on the CPU or an NVIDIA GPU.

It has a C99 API with status codes, Python bindings and a CMake package. Conventions
follow PySCF/libcint with Cartesian, unit-normalized functions.

Environment: measured on an NVIDIA A100 with 18 threads of an AMD EPYC 7742 and on an A40
with nine threads of a Xeon Gold 6342, both with CUDA 12.8.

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
- **On the GPU**, one thread computes a whole shell quartet, and all of its components
  share one set of Boys values and recurrence tables. Each of the 21 angular-momentum
  classes has its own compiled kernel. See [docs/DESIGN.md](docs/DESIGN.md#cuda-layout).

```
include/cuest/    public C header
src/              API, basis loader, CPU backend
src/kernels/      integral code that compiles for both CPU and GPU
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
| two-electron | 5.4e-14 | 3.5e-07 |

A NumPy Hartree–Fock that uses only cuERI integrals reproduces PySCF's energy to 3e-10 Ha
or better in all nine cases. With fp32 two-electron integrals the difference is at most
1.7e-05 Ha ([all energies](results/rhf_closed_loop.csv)).

### Speed

Median of three runs for the full tensor in fp64, in ms, including the copy to the host.
"Kernels" is the part spent on uploads and GPU work.

| molecule | basis | A100 | kernels | libcint, 18 threads | A40 | kernels | libcint, 9 threads |
|---|---|---|---|---|---|---|---|
| hydrogen | STO-3G | 0.9 | 0.1 | 0.1 | 0.6 | 0.1 | 0.1 |
| water | STO-3G | 6.6 | 0.7 | 0.4 | 2.2 | 0.9 | 0.5 |
| water | 6-31G | 2.3 | 0.8 | 1.0 | 2.5 | 1.1 | 1.6 |
| water | 6-31G\* | 10 | 6.3 | 1.6 | 13 | 8.5 | 2.4 |
| methane | 6-31G | 2.4 | 0.8 | 2.6 | 2.8 | 1.1 | 4.5 |
| benzene | STO-3G | 16 | 4.8 | 99 | 19 | 6.2 | 192 |
| benzene | 6-31G | 52 | 5.3 | 370 | 59 | 15 | 769 |
| benzene | 6-31G\* | 189 | 29 | 690 | 197 | 74 | 1,348 |

**This libcint column is not a like-for-like race.** It computes every element, while cuERI
computes one of each eight equal ones and copies it. libcint can do the same. On the A100
machine, with 18 threads:

| benzene | cuERI, full tensor | libcint with symmetry, full tensor | libcint with symmetry, packed |
|---|---|---|---|
| STO-3G | 16 | 17 | 14 |
| 6-31G | 52 | 81 | 58 |
| 6-31G\* | 189 | 295 | 96 |

So the GPU is up to 1.6 times faster for a full tensor in host memory, and slower than a
packed one. Most of its time goes into copying the `nbf⁴` result. Code that kept the
integrals on the GPU would see the kernel time. For small molecules the CPU is faster.

The first GPU version used one thread per component. On the same A40, benzene/6-31G\* took
3,048 ms with it and takes 197 ms now.

### Registers

From the compiler, for the A40. None of the McMurchie–Davidson kernels spill registers.

| precision | registers per thread | stack per thread | occupancy limit |
|---|---|---|---|
| fp64 | 60–254 | 0–14,400 bytes | 12.5–50% |
| fp32 | 40–152 | 0–7,200 bytes | 18.75–75% |

The occupancy is the limit that the registers allow, not a measurement.

### Boys function, precision and screening

These come from the CPU backend on an Apple M3.

- 3,900 Boys values against SciPy: worst relative error 4.94e-14.
- Nearly equal exponents and nearly coincident centres: worst fp32 error 1.18e-06 (scaled).
- Screening at 1e-8 skips 0% of quartets for water/6-31G\*, 7.5% for benzene/STO-3G and
  11.0% for benzene/6-31G. The largest error, 9.50e-09, stays below the tolerance.

Full tables: [A40](results/RESULTS.md) and [A100](results/a100/RESULTS.md).

## What is validated

| | status |
|---|---|
| CPU backend | tests and PySCF comparison; CI with GCC and Clang |
| CUDA backend, including batches | 9 CTest suites and 9 pytest checks pass on an A100 and an A40 |
| CUDA integral code without a GPU | CI compiles it, and runs the same source on the CPU |
| Hartree–Fock | nine cases against PySCF |
| Measured GPU occupancy | not done: the rented GPU did not allow access to performance counters |

## How to run

You need CMake 3.22+, a C++17 compiler and Python 3. The CUDA backend is built when
`nvcc` is found; set the architecture to match your GPU (80 for A100, 86 for A40).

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
- The CPU backend is slow: it took 40 ms on one Xeon thread for water/6-31G\*, where the new
  GPU code compiled for the CPU took 6 ms. Compare the GPU with libcint, not with it.
- The full tensor needs `nbf⁴` doubles in GPU memory, which limits molecule size.
- Rys is slower than McMurchie–Davidson for nearly all cases; it is kept as a check.
- An installed package finds its basis data through `CUEST_DATA_DIR` or the source path.

## What I learned

- Porting a CPU loop one output per thread can multiply the work. Each thread rebuilt tables
  that a whole quartet could share, up to 1,296 times for (dd|dd).
- My first guesses were idle threads and scratch size. Reading what each thread computed
  showed the larger cause.
- Once the kernels were fast, the copy to the host was the bottleneck. Two pinned buffers and
  parallel host copies made it several times shorter.
- A baseline has to do the same work. Against libcint without symmetry the A100 looked 3.6
  times faster; against libcint with symmetry it is 1.6 times.
