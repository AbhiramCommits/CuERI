#!/usr/bin/env python3
"""Time libcint with and without permutation symmetry; writes results/libcint_symmetry.csv."""
import csv
import os
import statistics
import time

from pyscf import ao2mo, lib

from validate_vs_pyscf import load_pyscf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [("h2", "sto-3g"), ("h2o", "sto-3g"), ("h2o", "6-31g"), ("h2o", "6-31g*"),
         ("ch4", "6-31g"), ("benzene", "sto-3g"), ("benzene", "6-31g"), ("benzene", "6-31g*")]


def median_ms(f) -> float:
    f()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        f()
        times.append((time.perf_counter() - start) * 1e3)
    return round(statistics.median(times), 3)


def main() -> None:
    rows = []
    for molecule, basis in CASES:
        mol = load_pyscf(os.path.join(ROOT, "data", "molecules", f"{molecule}.json"), basis)
        rows.append({
            "molecule": molecule, "basis": basis, "threads": lib.num_threads(), "nbf": mol.nao,
            "full_ms": median_ms(lambda: mol.intor("int2e")),
            "s8_ms": median_ms(lambda: mol.intor("int2e", aosym="s8")),
            "s8_then_full_ms": median_ms(
                lambda: ao2mo.restore(1, mol.intor("int2e", aosym="s8"), mol.nao)),
        })
        print(rows[-1], flush=True)
    with open(os.path.join(ROOT, "results", "libcint_symmetry.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
