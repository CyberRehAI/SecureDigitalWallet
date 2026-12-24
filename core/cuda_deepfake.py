"""
Mandatory NVIDIA CUDA GPU-Accelerated Deepfake Detection Module (CS426 Assignment 3).

Components:
1. Custom Numba CUDA kernel (`cuda_bilinear_resize_normalize_kernel`):
   - Runs a 2D CUDA thread grid (blocks_per_grid x threads_per_block) to perform
     parallel bilinear resize to 224x224 and ImageNet RGB normalization into CHW float32.
   - Explicitly records GPU device metadata, grid/block configuration, host-to-device (H2D)
     transfer time, kernel execution time with `cuda.synchronize()`, and device-to-host (D2H) time.
2. Pretrained Deepfake Image Classifier on PyTorch CUDA:
   - Loads `dima806/deepfake_vs_real_image_detection` (ViT-based deepfake detector, 224x224)
     with automatic fallback to `prithivMLmods/Deep-Fake-Detector-v2-Model`.
   - Outputs deepfake likelihood score (0-100%), configurable classification threshold (default 50%),
     uncertain-band flag (40-60%), and mandatory forensic disclaimer.
3. CPU comparison path (`--mode cpu`) strictly for CPU-vs-GPU benchmark evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    DEEPFAKE_DISCLAIMER,
    DEFAULT_DEEPFAKE_THRESHOLD,
    ENSEMBLE_DEEPFAKE_MODELS,
    ENSEMBLE_DISAGREE_SPREAD,
    ENSEMBLE_ENABLED,
    FALLBACK_DEEPFAKE_MODEL,
    MODEL_INPUT_SIZE,
    PRIMARY_DEEPFAKE_MODEL,
    UNCERTAIN_BAND_HIGH,
    UNCERTAIN_BAND_LOW,
)

# Default normalization constants matching dima806/deepfake_vs_real_image_detection;
# overridden dynamically from AutoImageProcessor in DeepfakeDetector._load_model().
NORM_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
NORM_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

# Optional GPU imports (present on Google Colab T4 / CUDA hosts)
try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False

try:
    from numba import cuda as numba_cuda
    HAS_NUMBA_CUDA = bool(numba_cuda.is_available())
except Exception:
    numba_cuda = None  # type: ignore
    HAS_NUMBA_CUDA = False


# ---------------------------------------------------------------------------
# 1. Custom Numba CUDA Kernel: Parallel 2D Bilinear Resize + RGB Normalization
# ---------------------------------------------------------------------------
if numba_cuda is not None:
    @numba_cuda.jit
    def cuda_bilinear_resize_normalize_kernel(
        src_img,   # uint8 [H, W, 3]
        dst_chw,   # float32 [3, out_h, out_w]
        mean_arr,  # float32 [3]
        std_arr,   # float32 [3]
    ):
        """
        Custom 2D CUDA kernel: each GPU thread computes one output pixel (y, x)
        across all 3 RGB channels using bilinear interpolation and ImageNet normalization.
        """
        x, y = numba_cuda.grid(2)
        out_h = dst_chw.shape[1]
        out_w = dst_chw.shape[2]

        if x >= out_w or y >= out_h:
            return

        src_h = src_img.shape[0]
        src_w = src_img.shape[1]

        scale_y = float(src_h) / float(out_h)
        scale_x = float(src_w) / float(out_w)

        fy = (y + 0.5) * scale_y - 0.5
        fx = (x + 0.5) * scale_x - 0.5

        if fy < 0.0:
            fy = 0.0
        if fx < 0.0:
            fx = 0.0

        y0 = int(math.floor(fy))
        x0 = int(math.floor(fx))
        y1 = y0 + 1 if y0 + 1 < src_h else src_h - 1
        x1 = x0 + 1 if x0 + 1 < src_w else src_w - 1

        wy = fy - y0
        wx = fx - x0
        w00 = (1.0 - wy) * (1.0 - wx)
        w01 = (1.0 - wy) * wx
        w10 = wy * (1.0 - wx)
        w11 = wy * wx

        for c in range(3):
            p00 = float(src_img[y0, x0, c])
            p01 = float(src_img[y0, x1, c])
            p10 = float(src_img[y1, x0, c])
            p11 = float(src_img[y1, x1, c])
            val = (w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11) / 255.0
            dst_chw[c, y, x] = (val - mean_arr[c]) / std_arr[c]


def get_cuda_device_info() -> Dict[str, Any]:
    """Collect verifiable NVIDIA GPU evidence for reporting and runtime validation."""
    info: Dict[str, Any] = {
        "torch_installed": HAS_TORCH,
        "torch_cuda_available": bool(HAS_TORCH and torch.cuda.is_available()),
        "numba_cuda_available": HAS_NUMBA_CUDA,
        "device_name": "CPU (No NVIDIA CUDA GPU detected)",
        "compute_capability": None,
        "total_vram_gb": None,
        "cuda_version": None,
    }
    if HAS_TORCH and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = torch.cuda.get_device_name(0)
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["total_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["cuda_version"] = torch.version.cuda
    return info


def preprocess_image_cuda(
    rgb_uint8: np.ndarray,
    out_size: int = MODEL_INPUT_SIZE,
    threads_per_block: Tuple[int, int] = (16, 16),
    norm_mean: np.ndarray = NORM_MEAN,
    norm_std: np.ndarray = NORM_STD,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Execute custom Numba CUDA kernel for 224x224 bilinear resize + normalization.
    Explicitly measures H2D transfer, CUDA kernel execution (with cuda.synchronize),
    and D2H transfer times.
    """
    if not HAS_NUMBA_CUDA:
        raise RuntimeError("Numba CUDA GPU is not available on this host.")

    rgb_contig = np.ascontiguousarray(rgb_uint8, dtype=np.uint8)
    blocks_x = math.ceil(out_size / threads_per_block[0])
    blocks_y = math.ceil(out_size / threads_per_block[1])
    blocks_per_grid = (blocks_x, blocks_y)

    # Host-to-Device (H2D)
    t0 = time.perf_counter()
    d_src = numba_cuda.to_device(rgb_contig)
    d_dst = numba_cuda.device_array((3, out_size, out_size), dtype=np.float32)
    d_mean = numba_cuda.to_device(np.ascontiguousarray(norm_mean, dtype=np.float32))
    d_std = numba_cuda.to_device(np.ascontiguousarray(norm_std, dtype=np.float32))
    numba_cuda.synchronize()
    h2d_s = time.perf_counter() - t0

    # Custom CUDA Kernel Execution
    t1 = time.perf_counter()
    cuda_bilinear_resize_normalize_kernel[blocks_per_grid, threads_per_block](
        d_src, d_dst, d_mean, d_std
    )
    numba_cuda.synchronize()
    kernel_s = time.perf_counter() - t1

    # Device-to-Host (D2H)
    t2 = time.perf_counter()
    chw_host = d_dst.copy_to_host()
    numba_cuda.synchronize()
    d2h_s = time.perf_counter() - t2

    telemetry = {
        "backend": "numba_cuda_custom_kernel",
        "kernel_name": "cuda_bilinear_resize_normalize_kernel",
        "threads_per_block": list(threads_per_block),
        "blocks_per_grid": list(blocks_per_grid),
        "input_shape": list(rgb_contig.shape),
        "output_shape": [3, out_size, out_size],
        "h2d_time_ms": round(h2d_s * 1000.0, 4),
        "kernel_time_ms": round(kernel_s * 1000.0, 4),
        "d2h_time_ms": round(d2h_s * 1000.0, 4),
        "total_preprocess_ms": round((h2d_s + kernel_s + d2h_s) * 1000.0, 4),
    }
    return chw_host, telemetry


def preprocess_image_cpu(
    rgb_uint8: np.ndarray,
    out_size: int = MODEL_INPUT_SIZE,
    norm_mean: np.ndarray = NORM_MEAN,
    norm_std: np.ndarray = NORM_STD,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """CPU reference implementation of bilinear resize + RGB normalization for benchmarking."""
    t0 = time.perf_counter()
    pil_img = Image.fromarray(rgb_uint8, mode="RGB").resize(
        (out_size, out_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    arr = (arr - norm_mean[None, None, :]) / norm_std[None, None, :]
    chw = np.transpose(arr, (2, 0, 1)).astype(np.float32)
    elapsed_s = time.perf_counter() - t0
    return chw, {
        "backend": "cpu_pillow_numpy",
        "kernel_name": "cpu_bilinear_normalize",
        "threads_per_block": None,
        "blocks_per_grid": None,
        "input_shape": list(rgb_uint8.shape),
        "output_shape": [3, out_size, out_size],
        "h2d_time_ms": 0.0,
        "kernel_time_ms": round(elapsed_s * 1000.0, 4),
        "d2h_time_ms": 0.0,
        "total_preprocess_ms": round(elapsed_s * 1000.0, 4),
    }


# ---------------------------------------------------------------------------
# 2. Pretrained Deepfake Classifier Wrapper (PyTorch CUDA + CPU Benchmark)
# ---------------------------------------------------------------------------
class DeepfakeDetector:
    """
    Loads a documented pretrained HuggingFace ViT deepfake classifier on NVIDIA CUDA GPU
    (or CPU when explicitly requested for CPU-vs-GPU benchmarking).
    """

    def __init__(self, mode: str = "gpu", model_name: str = PRIMARY_DEEPFAKE_MODEL) -> None:
        self.mode = mode.lower()
        self.model_name = model_name
        self.device_info = get_cuda_device_info()
        self.model = None
        self.ensemble: List[Dict[str, Any]] = []
        self.fake_label_idx: int = 1
        self.id2label: Dict[int, str] = {0: "Real", 1: "Fake"}
        self.input_size: int = MODEL_INPUT_SIZE
        self.norm_mean: np.ndarray = NORM_MEAN.copy()
        self.norm_std: np.ndarray = NORM_STD.copy()
        self.using_pretrained_weights = False
        self.device_str = "cpu"

        if self.mode == "gpu":
            if HAS_TORCH and torch.cuda.is_available():
                self.device_str = "cuda"
            else:
                self.device_str = "cpu"
        else:
            self.device_str = "cpu"

        self._load_model()

    def _load_model(self) -> None:
        if not HAS_TORCH:
            return
        try:
            from transformers import AutoModelForImageClassification
        except ImportError:
            return

        for candidate_model in (self.model_name, FALLBACK_DEEPFAKE_MODEL):
            try:
                model = AutoModelForImageClassification.from_pretrained(candidate_model)
                model.eval()
                model.to(self.device_str)
                self.model = model
                self.model_name = candidate_model
                self.using_pretrained_weights = True
                if getattr(model.config, "image_size", None):
                    self.input_size = int(model.config.image_size)
                try:
                    from transformers import AutoImageProcessor
                    proc = AutoImageProcessor.from_pretrained(candidate_model)
                    if getattr(proc, "image_mean", None) and getattr(proc, "image_std", None):
                        self.norm_mean = np.array(proc.image_mean, dtype=np.float32)
                        self.norm_std = np.array(proc.image_std, dtype=np.float32)
                except Exception:
                    pass
                if hasattr(model.config, "id2label") and model.config.id2label:
                    self.id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
                    for idx, lbl in self.id2label.items():
                        if any(tok in lbl.lower() for tok in ("fake", "deepfake", "artificial", "spoof", "manipulated")):
                            self.fake_label_idx = idx
                            break
                break
            except Exception:
                continue

        # Load additional models for 3-model consensus when enabled
        if ENSEMBLE_ENABLED and self.model is not None:
            for m_name, weight in ENSEMBLE_DEEPFAKE_MODELS:
                if m_name == self.model_name:
                    self.ensemble.append({
                        "name": m_name,
                        "short": m_name.split("/")[-1],
                        "weight": weight,
                        "model": self.model,
                        "proc": None,
                        "fake_idx": self.fake_label_idx,
                    })
                    continue
                try:
                    from transformers import AutoImageProcessor
                    em = AutoModelForImageClassification.from_pretrained(m_name)
                    em.eval()
                    em.to(self.device_str)
                    ep = AutoImageProcessor.from_pretrained(m_name)
                    eid2 = {int(k): str(v) for k, v in (getattr(em.config, "id2label", None) or {}).items()}
                    efake = 1
                    for idx, lbl in eid2.items():
                        if any(tok in lbl.lower() for tok in ("fake", "deepfake", "artificial", "spoof", "manipulated")):
                            efake = idx
                            break
                    self.ensemble.append({
                        "name": m_name,
                        "short": m_name.split("/")[-1],
                        "weight": weight,
                        "model": em,
                        "proc": ep,
                        "fake_idx": efake,
                    })
                except Exception:
                    continue

    def _heuristic_fallback_score(self, rgb_uint8: np.ndarray) -> float:
        """
        Deterministic frequency/noise heuristic ONLY when offline without PyTorch/HF weights.
        Clearly flagged in output (`using_pretrained_weights: false`).
        """
        gray = rgb_uint8.mean(axis=2).astype(np.float32)
        gx = np.abs(np.diff(gray, axis=1)).mean()
        gy = np.abs(np.diff(gray, axis=0)).mean()
        lap_var = float(np.var(gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]))
        score = 50.0 + 18.0 * math.tanh((lap_var - 250.0) / 300.0) - 8.0 * math.tanh((gx + gy - 15.0) / 20.0)
        return round(max(1.0, min(99.0, score)), 2)

    def analyze_image(
        self,
        image_path: str | Path,
        threshold: float = DEFAULT_DEEPFAKE_THRESHOLD,
    ) -> Dict[str, Any]:
        """Run preprocessing + pretrained deepfake inference with full telemetry & error handling."""
        path = Path(image_path)
        if not path.exists():
            return {
                "status": "error",
                "error": f"Image file not found: {path}",
                "deepfake_score": None,
                "deepfake_label": "UNSUPPORTED_OR_MISSING",
                "is_uncertain": True,
                "disclaimer": DEEPFAKE_DISCLAIMER,
            }

        try:
            with Image.open(path) as img:
                rgb_uint8 = np.asarray(img.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return {
                "status": "error",
                "error": f"Corrupted or unsupported image format: {exc}",
                "deepfake_score": None,
                "deepfake_label": "CORRUPTED_IMAGE",
                "is_uncertain": True,
                "disclaimer": DEEPFAKE_DISCLAIMER,
            }

        # Step 1: Preprocessing (Custom CUDA kernel when mode=='gpu' and Numba CUDA is available)
        if self.mode == "gpu" and HAS_NUMBA_CUDA:
            chw, pre_tel = preprocess_image_cuda(
                rgb_uint8,
                out_size=self.input_size,
                norm_mean=self.norm_mean,
                norm_std=self.norm_std,
            )
        else:
            chw, pre_tel = preprocess_image_cpu(
                rgb_uint8,
                out_size=self.input_size,
                norm_mean=self.norm_mean,
                norm_std=self.norm_std,
            )

        # Step 2: Inference (3-Model Consensus + Disagreement Gate when available)
        t_inf_start = time.perf_counter()
        model_votes: List[Dict[str, Any]] = []
        disagreement = False
        if self.model is not None and HAS_TORCH:
            pil_rgb = Image.fromarray(rgb_uint8, mode="RGB")
            with torch.no_grad():
                tensor = torch.from_numpy(chw).unsqueeze(0).to(self.device_str)
                if self.device_str == "cuda":
                    torch.cuda.synchronize()
                logits = self.model(pixel_values=tensor).logits
                probs = torch.softmax(logits, dim=-1)[0]
                if self.device_str == "cuda":
                    torch.cuda.synchronize()
                primary_prob = round(float(probs[self.fake_label_idx].item()) * 100.0, 2)

                if len(self.ensemble) >= 2:
                    w_sum = 0.0
                    s_sum = 0.0
                    raw_scores: List[float] = []
                    for entry in self.ensemble:
                        if entry["model"] is self.model:
                            sc = primary_prob
                        else:
                            ep = entry["proc"]
                            inputs = ep(images=pil_rgb, return_tensors="pt")
                            inputs = {k: v.to(self.device_str) for k, v in inputs.items()}
                            e_logits = entry["model"](**inputs).logits
                            e_probs = torch.softmax(e_logits, dim=-1)[0]
                            sc = round(float(e_probs[entry["fake_idx"]].item()) * 100.0, 2)
                        raw_scores.append(sc)
                        w_sum += float(entry["weight"])
                        s_sum += float(entry["weight"]) * sc
                        model_votes.append({"model": entry["short"], "score": sc})
                    deepfake_score = round(s_sum / w_sum, 2) if w_sum > 0 else primary_prob
                    spread = max(raw_scores) - min(raw_scores)
                    split_across = any(x >= threshold for x in raw_scores) and any(x < threshold for x in raw_scores)
                    disagreement = bool(split_across and spread >= ENSEMBLE_DISAGREE_SPREAD)
                else:
                    deepfake_score = primary_prob
        else:
            deepfake_score = self._heuristic_fallback_score(rgb_uint8)
        inf_ms = round((time.perf_counter() - t_inf_start) * 1000.0, 4)

        in_band = UNCERTAIN_BAND_LOW <= deepfake_score <= UNCERTAIN_BAND_HIGH
        is_uncertain = in_band or disagreement
        if disagreement:
            label = "UNCERTAIN (Models Disagree)"
        elif in_band:
            label = "UNCERTAIN (Manual Review Recommended)"
        elif deepfake_score >= threshold:
            label = "LIKELY_DEEPFAKE"
        else:
            label = "LIKELY_AUTHENTIC"

        if model_votes:
            vote_summary = " | ".join(f"{v['model']}: {v['score']:.0f}%" for v in model_votes)
            display_model_name = f"3-Model Consensus [{vote_summary}]"
        elif self.using_pretrained_weights:
            display_model_name = self.model_name
        else:
            display_model_name = f"{self.model_name} (offline-fallback)"

        return {
            "status": "ok",
            "image_path": str(path),
            "mode_requested": self.mode,
            "execution_device": self.device_str,
            "cuda_device_name": self.device_info["device_name"],
            "compute_capability": self.device_info["compute_capability"],
            "total_vram_gb": self.device_info["total_vram_gb"],
            "model_name": display_model_name,
            "model_votes": model_votes,
            "models_disagree": disagreement,
            "using_pretrained_weights": self.using_pretrained_weights,
            "model_input_size": f"{MODEL_INPUT_SIZE}x{MODEL_INPUT_SIZE}",
            "threshold_used": threshold,
            "deepfake_score": deepfake_score,
            "deepfake_label": label,
            "is_uncertain": is_uncertain,
            "uncertain_band": [UNCERTAIN_BAND_LOW, UNCERTAIN_BAND_HIGH],
            "preprocessing": pre_tel,
            "inference_time_ms": inf_ms,
            "total_pipeline_ms": round(pre_tel["total_preprocess_ms"] + inf_ms, 4),
            "disclaimer": DEEPFAKE_DISCLAIMER,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA-Accelerated Deepfake Detection Engine")
    parser.add_argument("--image", required=True, help="Path to image to analyze")
    parser.add_argument("--mode", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--threshold", type=float, default=DEFAULT_DEEPFAKE_THRESHOLD)
    parser.add_argument("--model", default=PRIMARY_DEEPFAKE_MODEL)
    args = parser.parse_args()

    detector = DeepfakeDetector(mode=args.mode, model_name=args.model)
    result = detector.analyze_image(args.image, threshold=args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
