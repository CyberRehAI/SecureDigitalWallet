"""
MPI Scaling Benchmark Script (1, 2, 4 MPI Ranks x 3 Repeated Trials).

Measures median MPI.Wtime(), computes:
  - Speedup:    S(p) = T_1 / T_p
  - Efficiency: E(p) = (S(p) / p) * 100%
  - Communication / synchronization overhead and rank load balance.

Outputs:
  - results/mpi_benchmark.csv
  - results/mpi_scaling.png
"""
from __future__ import annotations

import csv
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DATASET_DIR, RESULTS_DIR


def run_mpi_benchmark(
    ranks_list: List[int] = [1, 2, 4],
    trials: int = 3,
    query_path: Path = DATASET_DIR / "queries" / "query_subject.jpg",
    dataset_dir: Path = DATASET_DIR,
) -> List[Dict[str, Any]]:
    mpiexec = shutil.which("mpiexec")
    if not mpiexec:
        raise RuntimeError(
            "mpiexec not found on PATH. Run this benchmark on Google Colab / Linux with OpenMPI installed."
        )
    if not query_path.exists():
        raise FileNotFoundError(f"Query image missing: {query_path}. Run scripts/generate_dataset.py first.")

    is_linux = platform.system().lower() == "linux"
    summary_rows: List[Dict[str, Any]] = []

    for p in ranks_list:
        wall_times: List[float] = []
        comm_times: List[float] = []
        max_comp_times: List[float] = []
        last_report: Dict[str, Any] = {}

        for trial in range(1, trials + 1):
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                out_path = Path(tf.name)

            cmd = [mpiexec]
            if is_linux:
                cmd += ["--allow-run-as-root", "--oversubscribe"]
            cmd += [
                "-n",
                str(p),
                sys.executable,
                str(PROJECT_ROOT / "core" / "mpi_search.py"),
                "--query",
                str(query_path),
                "--mode",
                "general",
                "--dataset",
                str(dataset_dir),
                "--out",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                out_path.unlink(missing_ok=True)
                raise RuntimeError(f"MPI run failed for p={p}, trial={trial}: {proc.stderr}")

            rep = json.loads(out_path.read_text(encoding="utf-8"))
            out_path.unlink(missing_ok=True)
            wall_times.append(float(rep["wall_time_s"]))
            comm_times.append(float(rep.get("comm_and_overhead_s", 0.0)))
            max_comp_times.append(float(rep.get("max_worker_compute_s", 0.0)))
            last_report = rep
            print(
                f"  [MPI p={p} | trial {trial}/{trials}] wall={rep['wall_time_s']:.4f}s | "
                f"compute={rep['max_worker_compute_s']:.4f}s | overhead={rep['comm_and_overhead_s']:.4f}s | "
                f"matches={rep['matches_found']}/{rep['total_candidates_scanned']}"
            )

        med_wall = statistics.median(wall_times)
        med_comm = statistics.median(comm_times)
        med_comp = statistics.median(max_comp_times)
        rank_counts = [r["processed_count"] for r in last_report.get("rank_telemetry", [])]

        summary_rows.append(
            {
                "mpi_ranks": p,
                "trials": trials,
                "trial_times_s": ";".join(f"{t:.6f}" for t in wall_times),
                "median_wall_time_s": round(med_wall, 6),
                "median_max_compute_s": round(med_comp, 6),
                "median_comm_overhead_s": round(med_comm, 6),
                "candidates_per_rank": str(rank_counts),
                "matches_found": last_report.get("matches_found", 0),
                "total_candidates": last_report.get("total_candidates_scanned", 0),
            }
        )

    t1 = summary_rows[0]["median_wall_time_s"]
    for row in summary_rows:
        tp = row["median_wall_time_s"]
        p = row["mpi_ranks"]
        speedup = t1 / tp if tp > 0 else 0.0
        efficiency = (speedup / p) * 100.0
        row["speedup"] = round(speedup, 4)
        row["efficiency_pct"] = round(efficiency, 2)

    # Save CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "mpi_benchmark.csv"
    fieldnames = list(summary_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plot publication-quality 3-panel chart
    ranks = [r["mpi_ranks"] for r in summary_rows]
    med_t = [r["median_wall_time_s"] for r in summary_rows]
    sp = [r["speedup"] for r in summary_rows]
    eff = [r["efficiency_pct"] for r in summary_rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    fig.suptitle("SecureDigitalWallet — MPI Distributed Search Scaling (1, 2, 4 Ranks)", fontsize=12, fontweight="bold")

    axes[0].plot(ranks, med_t, marker="o", linewidth=2, color="#0f4c81")
    axes[0].set_title("Median Wall Time (MPI.Wtime)")
    axes[0].set_xlabel("MPI Ranks (P)")
    axes[0].set_ylabel("Seconds (lower is better)")
    axes[0].set_xticks(ranks)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(ranks, sp, marker="s", linewidth=2, color="#0d9488", label="Measured S = T1/Tp")
    axes[1].plot(ranks, ranks, linestyle="--", color="#94a3b8", label="Ideal Linear Speedup")
    axes[1].set_title("Speedup (S = T1 / Tp)")
    axes[1].set_xlabel("MPI Ranks (P)")
    axes[1].set_ylabel("Speedup (x)")
    axes[1].set_xticks(ranks)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].bar([str(r) for r in ranks], eff, color="#1d4ed8", width=0.5)
    axes[2].axhline(100.0, linestyle="--", color="#94a3b8")
    axes[2].set_title("Parallel Efficiency (E = S/P x 100%)")
    axes[2].set_xlabel("MPI Ranks (P)")
    axes[2].set_ylabel("Efficiency (%)")
    axes[2].set_ylim(0, max(115, max(eff) + 15))
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    chart_path = RESULTS_DIR / "mpi_scaling.png"
    plt.savefig(chart_path)
    plt.close(fig)

    print(f"\nSaved MPI benchmark CSV: {csv_path}")
    print(f"Saved MPI scaling chart: {chart_path}")
    return summary_rows


if __name__ == "__main__":
    run_mpi_benchmark()
