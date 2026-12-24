#!/usr/bin/env python3
"""Registers, stack and occupancy limit of every ERI kernel.

Reads results/ptxas_verbose.txt, which the CMake build writes when it finds nvcc,
and writes results/occupancy.csv.  The occupancy is the upper limit that the
registers allow, computed from the compiler's figures, not a measurement:
measuring it needs access to the GPU's performance counters (ncu).
"""
from __future__ import annotations

import csv
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BLOCK_THREADS = 128
# Register file and thread limit of one SM, the same from Volta to Ada.
REGS_PER_SM = 65536
THREADS_PER_SM = 2048
# Registers are given to a warp of 32 threads in units of 256.
REG_UNIT = 256


def occupancy_limit(regs_per_thread: int) -> float:
    per_warp = -(-regs_per_thread * 32 // REG_UNIT) * REG_UNIT
    blocks = min(REGS_PER_SM // (per_warp * BLOCK_THREADS // 32), THREADS_PER_SM // BLOCK_THREADS)
    return blocks * BLOCK_THREADS / THREADS_PER_SM


def parse_ptxas(path: str) -> list[dict]:
    text = open(path, encoding="utf-8", errors="replace").read()
    out = []
    # One entry: "Compiling entry function 'NAME' for 'sm_86'" ... "Used N registers, ..."
    for part in re.split(r"Compiling entry function '", text)[1:]:
        name, arch = re.match(r"(\S+?)' for '(\w+)'", part).groups()
        kernel = re.search(r"cuest_eri_kernelI([fd])Lb([01])ELi(\d)ELi(\d)ELi(\d)ELi(\d)E", name)
        regs = re.search(r"Used (\d+) registers", part)
        if not kernel or not regs:
            continue
        number = lambda pat: int(m.group(1)) if (m := re.search(pat, part)) else 0  # noqa: E731
        shells = "".join("spd"[int(x)] for x in kernel.groups()[2:])
        out.append(dict(
            angular_class=f"{shells[:2]}|{shells[2:]}",
            method="Rys" if kernel.group(2) == "1" else "MD",
            precision="fp32" if kernel.group(1) == "f" else "fp64", architecture=arch,
            registers_per_thread=int(regs.group(1)),
            stack_bytes_per_thread=number(r"(\d+) bytes cumulative stack size"),
            spill_store_bytes=number(r"(\d+) bytes spill stores"),
            spill_load_bytes=number(r"(\d+) bytes spill loads"),
            occupancy_limit_pct=round(100 * occupancy_limit(int(regs.group(1))), 2)))
    return sorted(out, key=lambda r: (r["method"], r["precision"], r["angular_class"]))


def main() -> int:
    rows = parse_ptxas(os.path.join(ROOT, "results", "ptxas_verbose.txt"))
    if not rows:
        print("[occupancy] results/ptxas_verbose.txt has no kernels (build with CUDA first)")
        return 1
    with open(os.path.join(ROOT, "results", "occupancy.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[occupancy] wrote {len(rows)} kernels")
    for r in sorted(rows, key=lambda r: -r["registers_per_thread"])[:5]:
        print("  ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
