"""Configuration loader and cache environment setup."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values


@dataclass
class RuntimeConfig:
    """Resolved project configuration and environment paths."""

    project_root: Path
    raw: dict[str, Any]
    hf_home: Path
    external_data_dir: Path
    out_model_dir: Path
    output_dir: Path
    hf_token: str | None = field(repr=False, default=None)
    device: str = "cpu"

    @property
    def run_mode(self) -> str:
        return str(self.raw["experiment"]["run_mode"]).lower()

    @property
    def seed(self) -> int:
        return int(self.raw["experiment"]["seed"])

    @property
    def batch_size(self) -> int:
        return int(self.raw["experiment"]["batch_size"])


def load_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> RuntimeConfig:
    """Load YAML config, load .env HF token, and configure cache directories BEFORE HF imports."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    cfg_file = Path(config_path) if config_path else root / "configs" / "experiment_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file

    with cfg_file.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    if overrides:
        _deep_update(raw, overrides)

    paths = raw["paths"]
    hf_home = Path(paths["hf_home"])
    external_data_dir = Path(paths["external_data_dir"])
    out_model_dir = Path(paths["out_model_dir"])
    output_dir = Path(paths["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    for d in (hf_home, external_data_dir, out_model_dir, output_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Set HuggingFace environment variables BEFORE huggingface_hub/datasets/transformers are imported
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    env_path = Path(paths["env_file"])
    if not env_path.is_absolute():
        env_path = root / env_path
    hf_token = None
    if env_path.exists():
        env_vals = dotenv_values(env_path)
        hf_token = env_vals.get(paths["hf_token_env_key"]) or env_vals.get("HF_TOKEN")
    if not hf_token:
        hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    requested_device = str(raw["experiment"].get("device", "auto")).lower()
    device = _resolve_device(requested_device)

    return RuntimeConfig(
        project_root=root,
        raw=raw,
        hf_home=hf_home,
        external_data_dir=external_data_dir,
        out_model_dir=out_model_dir,
        output_dir=output_dir,
        hf_token=hf_token,
        device=device,
    )


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> None:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
