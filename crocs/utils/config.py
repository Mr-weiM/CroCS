"""YAML configuration loader with CLI override support."""

import yaml
from pathlib import Path


def load_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_cli_overrides(config: dict, args: dict) -> dict:
    """Apply CLI argument overrides to config sections.

    Non-None CLI values override config values. Handles: stage1, stage2, eval, model, system, data.
    Path-like args (image_dir, vector_dir, etc.) from CLI always take precedence if provided.
    """
    cli_flat = {k: v for k, v in args.items() if v is not None}

    section_map = {
        # CLI arg prefix -> (config section, config key)
        "lr": ("stage1", "lr"),
        "tau": ("stage1", "tau"),
        "lambda_seg": ("stage1", "lambda_seg"),
        "grad_clip": ("stage1", "grad_clip"),
        "batch_size": ("stage1", "batch_size"),
        "epochs": ("stage1", "epochs"),
        "val_every": ("stage1", "val_every"),
        "device": ("system", "device"),
        "num_workers": ("system", "num_workers"),
        "seed": ("system", "seed"),
    }

    for cli_key, value in cli_flat.items():
        if cli_key in section_map:
            section, key = section_map[cli_key]
            if section in config:
                config[section][key] = value

    # Path overrides: CLI paths always win
    for cli_key, value in cli_flat.items():
        if "dir" in cli_key or cli_key == "sam_checkpoint" or cli_key == "output_dir" or cli_key == "ckpt":
            # These are handled directly by scripts, not via config sections
            pass

    return config
