"""Optional Stage-2 TAENet Spatial Explainer integration for SecureDigitalWallet.

Runs the trained dual-branch TAENet autoencoder from DigitalForensics/TAENet-Implementation
on flagged or uncertain (40-60%) Stage-1 ViT matches to produce interpretable real-map and
fake-map heat overlays plus forgery-scope classification (localized_swap vs full_synthesis).

Gracefully degrades when disabled, when PyTorch is unavailable, or when the TAENet repo /
checkpoint weights are not present.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from core.config import (
    TAENET_CHECKPOINT_PATH,
    TAENET_ENABLED,
    TAENET_FAKE_THRESHOLD,
    TAENET_REPO_DIR,
)

try:
    import torch
    from torchvision.transforms.functional import to_tensor
    HAS_TORCH_TV = True
except ImportError:
    torch = None  # type: ignore
    to_tensor = None  # type: ignore
    HAS_TORCH_TV = False


def get_taenet_status() -> Dict[str, Any]:
    """Report whether the optional Stage-2 TAENet explainer can be loaded."""
    repo_exists = TAENET_REPO_DIR.is_dir() and (TAENET_REPO_DIR / "taenet").is_dir()
    ckpt_exists = TAENET_CHECKPOINT_PATH.is_file()
    return {
        "enabled": TAENET_ENABLED,
        "torch_available": HAS_TORCH_TV,
        "repo_exists": repo_exists,
        "checkpoint_exists": ckpt_exists,
        "repo_dir": str(TAENET_REPO_DIR),
        "checkpoint_path": str(TAENET_CHECKPOINT_PATH),
        "available": bool(TAENET_ENABLED and HAS_TORCH_TV and repo_exists and ckpt_exists),
    }


class TAENetExplainer:
    """Lazy-loading wrapper around TAENet-Implementation checkpoint inference."""

    def __init__(self) -> None:
        self._loaded = False
        self._load_error: Optional[str] = None
        self._model = None
        self._image_size = 256
        self._device_str = "cpu"
        self._compute_forgery_scope = None
        self._save_panel = None

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._model is not None

        self._loaded = True
        status = get_taenet_status()
        if not status["available"]:
            missing = []
            if not status["enabled"]:
                missing.append("SDW_ENABLE_TAENET=0")
            if not status["torch_available"]:
                missing.append("torch/torchvision not installed")
            if not status["repo_exists"]:
                missing.append(f"repo not found ({TAENET_REPO_DIR})")
            if not status["checkpoint_exists"]:
                missing.append(f"checkpoint not found ({TAENET_CHECKPOINT_PATH})")
            self._load_error = "; ".join(missing)
            return False

        try:
            repo_str = str(TAENET_REPO_DIR)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

            from taenet.evaluate import compute_forgery_scope, load_checkpoint
            from taenet.visualize import save_panel

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, cfg = load_checkpoint(TAENET_CHECKPOINT_PATH, device)
            self._model = model
            self._image_size = int(cfg.get("data", {}).get("image_size", 256))
            self._device_str = str(device)
            self._compute_forgery_scope = compute_forgery_scope
            self._save_panel = save_panel
            return True
        except Exception as exc:
            self._load_error = f"Failed to load TAENet checkpoint: {exc}"
            self._model = None
            return False

    def explain_image(
        self,
        image_path: str | Path,
        save_panel_path: Optional[Path] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run TAENet spatial explanation on a single image path."""
        if not self._ensure_loaded():
            return {
                "status": "unavailable",
                "available": False,
                "note": self._load_error or "Stage-2 TAENet explainer unavailable.",
            }

        src = Path(image_path)
        if not src.exists():
            return {
                "status": "error",
                "available": False,
                "note": f"Image not found: {src}",
            }

        t0 = time.perf_counter()
        try:
            with Image.open(src) as img:
                rgb = np.asarray(img.convert("RGB"))
            resized = Image.fromarray(rgb).resize((self._image_size, self._image_size))
            x = to_tensor(resized).to(self._device_str)

            with torch.no_grad():
                out = self._model(x.unsqueeze(0))

            prob = float(torch.sigmoid(out["logit"][0]).item())
            ratio, scope = self._compute_forgery_scope(out["fake_map"][0])

            panel_filename: Optional[str] = None
            panel_path_str: Optional[str] = None
            if save_panel_path is not None and self._save_panel is not None:
                try:
                    self._save_panel(
                        x,
                        out["real_map"][0],
                        out["fake_map"][0],
                        prob,
                        save_panel_path,
                        title=title or src.name,
                    )
                    panel_filename = save_panel_path.name
                    panel_path_str = str(save_panel_path)
                except Exception:
                    panel_filename = None
                    panel_path_str = None

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            p_fake_pct = round(prob * 100.0, 2)
            ratio_f = round(float(ratio), 4)
            # Avoid claiming "localized_swap" when almost no residual activation exists
            heatmap_scope = "low_activation" if ratio_f < 0.02 else scope
            return {
                "status": "ok",
                "available": True,
                "role": "spatial_explainer",
                "p_fake": round(prob, 4),
                "p_fake_pct": p_fake_pct,
                "fake_threshold_used": TAENET_FAKE_THRESHOLD,
                "verdict": "FORGED" if p_fake_pct >= TAENET_FAKE_THRESHOLD else "SOMEWHAT_AUTHENTIC",
                "active_area_ratio": ratio_f,
                "forgery_scope": heatmap_scope,
                "panel_filename": panel_filename,
                "panel_path": panel_path_str,
                "device": self._device_str,
                "checkpoint": TAENET_CHECKPOINT_PATH.name,
                "inference_time_ms": elapsed_ms,
                "note": "Visual real-map/fake-map explainer only (primary verdict comes from Stage-1 ViT).",
            }
        except Exception as exc:
            return {
                "status": "error",
                "available": False,
                "note": f"TAENet inference error: {exc}",
            }


_TAENET_CACHE: Optional[TAENetExplainer] = None


def get_taenet_explainer() -> TAENetExplainer:
    global _TAENET_CACHE
    if _TAENET_CACHE is None:
        _TAENET_CACHE = TAENetExplainer()
    return _TAENET_CACHE
