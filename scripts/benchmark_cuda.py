"""
CPU vs. NVIDIA CUDA GPU Benchmark Script (CS426 Assignment 3).

Compares identical test images across:
  1. CPU Preprocessing (Pillow + NumPy) + CPU PyTorch Deepfake Inference
  2. Custom Numba CUDA Kernel Preprocessing (H2D + @cuda.jit + D2H with cuda.synchronize)
     + PyTorch CUDA GPU Deepfake Inference

Outputs:
  - results/cuda_benchmark.csv
  - results/cuda_speedup.png
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DATASET_DIR, RESULTS_DIR
from core.cuda_deepfake import DeepfakeDetector, get_cuda_device_info


def run_cuda_benchmark(num_images: int = 8) -> Dict[str, Any]:
    manifest_path = DATASET_DIR / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Dataset manifest missing. Run scripts/generate_dataset.py first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_paths = [
        DATASET_DIR / item["relative_path"]
        for item in manifest["candidates"][:num_images]
    ]

    device_info = get_cuda_device_info()
    print(f"CUDA Device Info: {json.dumps(device_info, indent=2)}")

    # Initialize both detectors
    det_cpu = DeepfakeDetector(mode="cpu")
    det_gpu = DeepfakeDetector(mode="gpu")

    # Warm-up (critical for Numba CUDA JIT compilation & PyTorch cuDNN autotuner)
    print("Running warm-up pass on CPU and CUDA GPU...")
    det_cpu.analyze_image(image_paths[0])
    det_gpu.analyze_image(image_paths[0])

    rows: List[Dict[str, Any]] = []
    for idx, img_path in enumerate(image_paths, start=1):
        res_cpu = det_cpu.analyze_image(img_path)
        res_gpu = det_gpu.analyze_image(img_path)

        cpu_pre = res_cpu["preprocessing"]["total_preprocess_ms"]
        cpu_inf = res_cpu["inference_time_ms"]
        cpu_tot = res_cpu["total_pipeline_ms"]

        gpu_h2d = res_gpu["preprocessing"]["h2d_time_ms"]
        gpu_ker = res_gpu["preprocessing"]["kernel_time_ms"]
        gpu_d2h = res_gpu["preprocessing"]["d2h_time_ms"]
        gpu_pre = res_gpu["preprocessing"]["total_preprocess_ms"]
        gpu_inf = res_gpu["inference_time_ms"]
        gpu_tot = res_gpu["total_pipeline_ms"]

        speedup = cpu_tot / gpu_tot if gpu_tot > 0 else 0.0
        rows.append(
            {
                "image": img_path.name,
                "cpu_preprocess_ms": cpu_pre,
                "cpu_inference_ms": cpu_inf,
                "cpu_total_ms": cpu_tot,
                "gpu_h2d_ms": gpu_h2d,
                "gpu_kernel_ms": gpu_ker,
                "gpu_d2h_ms": gpu_d2h,
                "gpu_preprocess_ms": gpu_pre,
                "gpu_inference_ms": gpu_inf,
                "gpu_total_ms": gpu_tot,
                "speedup_x": round(speedup, 3),
                "deepfake_score_gpu": res_gpu["deepfake_score"],
                "grid_config": str(res_gpu["preprocessing"]["blocks_per_grid"]),
                "block_config": str(res_gpu["preprocessing"]["threads_per_block"]),
            }
        )
        print(
            f"  [{idx}/{len(image_paths)}] {img_path.name}: "
            f"CPU={cpu_tot:.2f}ms | GPU={gpu_tot:.2f}ms (H2D={gpu_h2d:.2f}, Kernel={gpu_ker:.2f}, D2H={gpu_d2h:.2f}, Inf={gpu_inf:.2f}) | "
            f"Speedup={speedup:.2f}x"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "cuda_benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    med_cpu_pre = statistics.median([r["cpu_preprocess_ms"] for r in rows])
    med_cpu_inf = statistics.median([r["cpu_inference_ms"] for r in rows])
    med_cpu_tot = statistics.median([r["cpu_total_ms"] for r in rows])
    med_gpu_pre = statistics.median([r["gpu_preprocess_ms"] for r in rows])
    med_gpu_inf = statistics.median([r["gpu_inference_ms"] for r in rows])
    med_gpu_tot = statistics.median([r["gpu_total_ms"] for r in rows])
    med_speedup = med_cpu_tot / med_gpu_tot if med_gpu_tot > 0 else 0.0

    # Chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    fig.suptitle(
        f"CPU vs. NVIDIA CUDA GPU Deepfake Pipeline ({device_info['device_name']})",
        fontsize=11.5,
        fontweight="bold",
    )

    labels = ["CPU\n(Pillow+PyTorch)", "CUDA GPU\n(Numba Kernel+PyTorch)"]
    axes[0].bar(labels, [med_cpu_pre, med_gpu_pre], label="Preprocessing (+H2D/D2H)", color="#0f4c81", width=0.45)
    axes[0].bar(
        labels,
        [med_cpu_inf, med_gpu_inf],
        bottom=[med_cpu_pre, med_gpu_pre],
        label="Deepfake Inference",
        color="#0d9488",
        width=0.45,
    )
    axes[0].set_title("Median Latency Breakdown (ms)")
    axes[0].set_ylabel("Milliseconds (lower is better)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)

    img_labels = [f"Img {i+1}" for i in range(len(rows))]
    axes[1].bar(img_labels, [r["speedup_x"] for r in rows], color="#1d4ed8", width=0.55)
    axes[1].axhline(med_speedup, linestyle="--", color="#dc2626", label=f"Median Speedup: {med_speedup:.2f}x")
    axes[1].set_title("Per-Image End-to-End GPU Speedup")
    axes[1].set_ylabel("Speedup (CPU / GPU)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    chart_path = RESULTS_DIR / "cuda_speedup.png"
    plt.savefig(chart_path)
    plt.close(fig)

    summary = {
        "device_info": device_info,
        "images_benchmarked": len(rows),
        "median_cpu_total_ms": round(med_cpu_tot, 4),
        "median_gpu_total_ms": round(med_gpu_tot, 4),
        "median_speedup_x": round(med_speedup, 3),
        "csv_path": str(csv_path),
        "chart_path": str(chart_path),
    }
    print(f"\nSummary: {json.dumps(summary, indent=2)}")
    return summary


if __name__ == "__main__":
    run_cuda_benchmark()
