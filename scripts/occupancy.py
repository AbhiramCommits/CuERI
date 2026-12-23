#!/usr/bin/env python3
"""Occupancy / register-pressure reporting.

Tier A: ptxas report as below, plus one Nsight Compute (ncu) run when the
        machine allows access to the hardware counters.
Tier B: parses results/ptxas_verbose.txt for registers, stack frame and spills
        per kernel and computes the occupancy limit for sm_80.
Tier C: writes only "not measured" rows with the reason.

Output: results/occupancy.csv (and, at Tier C, results/ptxas_verbose.txt with
the same explanation).
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

NOT_MEASURED = "not measured (no GPU on build machine)"

CLASSES = ["ss-ss", "ss-sp", "ss-pp", "sp-sp", "sp-pp", "pp-pp", "ss-sd", "sp-sd", "pp-sd",
           "sd-sd", "ss-pd", "sp-pd", "pp-pd", "pd-pd", "ss-dd", "sp-dd", "pp-dd", "sd-dd",
           "pd-dd", "dd-dd"]

# Conservative analytic-occupancy constants for sm_80 (Ampere GA100/GA102):
# 65536 registers per SM, 2048 threads per SM, 64 warps per SM, 101376 bytes of
# shared memory per SM.  Used only at Tier B.
SM80 = dict(regs_per_sm=65536, threads_per_sm=2048, warps_per_sm=64, smem_per_sm=101376,
            reg_alloc_granularity=256, smem_alloc_granularity=256)


def tier_of() -> str:
    try:
        with open(os.path.join(ROOT, "results", "environment.json"), encoding="utf-8") as fh:
            return json.load(fh)["tier"]
    except OSError:
        return "C"


def analytic_occupancy(regs_per_thread: int, smem_bytes: int = 0, block: int = 128) -> dict:
    """Upper bound on occupancy from registers, threads and shared memory."""
    regs_block = -(-regs_per_thread // 8) * 8 * block  # allocated in steps of 8 per thread
    blocks_reg = SM80["regs_per_sm"] // regs_block
    blocks_thread = SM80["threads_per_sm"] // block
    smem_block = -(-smem_bytes // SM80["smem_alloc_granularity"]) * SM80["smem_alloc_granularity"]
    blocks_smem = SM80["smem_per_sm"] // smem_block if smem_block > 0 else blocks_thread
    blocks = max(0, min(blocks_reg, blocks_thread, blocks_smem))
    return dict(blocks_per_sm=blocks, occupancy=(blocks * block) / SM80["threads_per_sm"])


def kernel_label(mangled: str) -> str:
    """'(dd|dd) fp64' for an ERI kernel, the plain function name for the others."""
    m = re.search(r"cuest_eri_kernelI([df])Li(\d)ELi(\d)ELi(\d)ELi(\d)E", mangled)
    if m:
        am = ["spd"[int(x)] for x in m.groups()[1:]]
        return f"({am[0]}{am[1]}|{am[2]}{am[3]}) {'fp64' if m.group(1) == 'd' else 'fp32'}"
    m = re.search(r"\d+(cuest_\w+?_kernel)(I[df]E)?", mangled)
    if not m:
        return mangled
    return m.group(1) + {"IdE": " fp64", "IfE": " fp32"}.get(m.group(2), "")


def parse_ptxas(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    out = []
    for entry in re.split(r"(?=Compiling entry function ')", text)[1:]:
        name, arch = re.match(r"Compiling entry function '([^']+)' for '([^']+)'", entry).groups()

        def value(pattern: str) -> int:
            m = re.search(pattern, entry)
            return int(m.group(1)) if m else 0

        out.append(dict(kernel=kernel_label(name), arch=arch,
                        registers=value(r"Used (\d+) registers"),
                        stack=value(r"(\d+) bytes stack frame"),
                        spill_stores=value(r"(\d+) bytes spill stores"),
                        spill_loads=value(r"(\d+) bytes spill loads"),
                        shared_memory=value(r"(\d+) bytes smem")))
    return sorted(out, key=lambda k: k["kernel"])


def run_ncu() -> str:
    """Profile one ERI tensor with ncu. Returns why there are no counters, or ''."""
    if shutil.which("ncu") is None:
        return "ncu not installed"
    out_csv = os.path.join(ROOT, "results", "ncu_eri.csv")
    code = ("import sys; sys.path.insert(0, 'python'); from cuest import Cuest; lib = Cuest(); "
            "assert lib.backend() == 'cuda'; "
            "lib.eri_tensor(lib.basis('data/molecules/h2o.json', '6-31g*'))")
    metrics = ("sm__warps_active.avg.pct_of_peak_sustained_active,"
               "sass__inst_executed_local_loads,sass__inst_executed_local_stores")
    proc = subprocess.run(["ncu", "--csv", "--metrics", metrics, sys.executable, "-c", code],
                          capture_output=True, text=True, cwd=ROOT)
    text = proc.stdout + proc.stderr
    error = re.search(r"==ERROR==\s*(.+)", text)
    if proc.returncode != 0 or error:
        return "ncu: " + (error.group(1) if error else f"exit {proc.returncode}")
    with open(out_csv, "w", encoding="utf-8") as fh:
        fh.write(proc.stdout)
    return ""


def main() -> int:
    tier = tier_of()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    rows = []
    if tier in ("A", "B"):
        blocked = run_ncu() if tier == "A" else "no GPU"
        counters = f"not measured ({blocked})" if blocked else "see results/ncu_eri.csv"
        for k in parse_ptxas(os.path.join(ROOT, "results", "ptxas_verbose.txt")):
            occ = analytic_occupancy(k["registers"], k["shared_memory"])
            rows.append(dict(angular_class=k["kernel"], status="measured (ptxas)",
                             arch=k["arch"], registers_per_thread=k["registers"],
                             stack_frame_bytes=k["stack"],
                             occupancy_pct=f"{100 * occ['occupancy']:.2f}",
                             memory_throughput_pct=counters, sm_throughput_pct=counters,
                             spill_stores=k["spill_stores"], spill_loads=k["spill_loads"],
                             blocks_per_sm=occ["blocks_per_sm"],
                             shared_memory_bytes=k["shared_memory"],
                             note="occupancy is the limit set by registers, not a counter"))
        if not rows:
            tier = "C"
    if tier == "C":
        reason = ("Tier C build: no CUDA toolkit and no NVIDIA GPU on the build machine; "
                  "no kernel was compiled or run, so registers, spills and occupancy do not exist")
        for cls in CLASSES:
            rows.append(dict(angular_class=cls, status="not measured", arch="",
                             stack_frame_bytes=NOT_MEASURED, registers_per_thread=NOT_MEASURED, occupancy_pct=NOT_MEASURED,
                             memory_throughput_pct=NOT_MEASURED, sm_throughput_pct=NOT_MEASURED,
                             spill_stores=NOT_MEASURED, spill_loads=NOT_MEASURED,
                             blocks_per_sm=NOT_MEASURED, shared_memory_bytes=NOT_MEASURED,
                             note=reason))
        with open(os.path.join(ROOT, "results", "ptxas_verbose.txt"), "w", encoding="utf-8") as fh:
            fh.write("results/ptxas_verbose.txt\n")
            fh.write("=======================\n")
            fh.write(reason + "\n\n")
            fh.write("The CMake build adds -lineinfo -Xptxas -v and runs a ptxas capture "
                     "target only when a CUDA toolkit is found. This build found no nvcc.\n")

    with open(os.path.join(ROOT, "results", "occupancy.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[occupancy] tier {tier}: wrote {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
