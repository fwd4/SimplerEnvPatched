#!/usr/bin/env python
"""Resolve experiment action config from Hydra ConfigStore.

Imports the experiment config module, walks the ConfigStore defaults chain,
and extracts action_type / action_normalization / action_normalization_only_xyz.

If the experiment is not registered in ConfigStore, falls back to name-based
defaults with a warning.

Usage:
    # Shell-friendly output (eval-able)
    python resolve_experiment_config.py --shell bridge_orig_lerobot_clean_8b_from_exp001_003_chunk16_oob0_policy

    # In bash:
    eval "$(python resolve_experiment_config.py --shell EXPERIMENT_NAME)"
"""
from __future__ import annotations

import argparse
import re
import sys

ACTION_TYPE_MAP = {
    "absolute": "absolute",
    "step_relative": "relative",
    "raw": "raw",
    "raw_action": "raw",
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _flatten(d: dict, prefix: str = "") -> dict[str, object]:
    items: dict[str, object] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.update(_flatten(v, key))
        else:
            items[key] = v
    return items


def _resolve_node(name: str, repo: dict) -> dict:
    key = name + ".yaml" if not name.endswith(".yaml") else name
    if key not in repo:
        return {}

    from omegaconf import OmegaConf

    node = repo[key]
    cfg = OmegaConf.to_container(node.node, resolve=False)
    defaults = cfg.pop("defaults", [])

    merged: dict = {}
    for d in defaults:
        if isinstance(d, dict):
            for dk, dv in d.items():
                if dk.startswith("override"):
                    continue
                ref = dv.strip("/").split("/")[-1]
                merged = _deep_merge(merged, _resolve_node(ref, repo))
        elif isinstance(d, str) and d != "_self_":
            ref = d.strip("/").split("/")[-1]
            merged = _deep_merge(merged, _resolve_node(ref, repo))

    return _deep_merge(merged, cfg)


def _resolve_from_configstore(experiment_name: str) -> dict[str, str] | None:
    """Try resolving from Hydra ConfigStore.  Returns None if not found."""
    try:
        from hydra.core.config_store import ConfigStore

        import projects.cosmos3.uva.configs.base.experiment.bridge_orig_lerobot_experiment  # noqa: F401
    except Exception:
        return None

    cs = ConfigStore.instance()
    repo = cs.repo.get("experiment", {})

    if experiment_name + ".yaml" not in repo:
        return None

    merged = _resolve_node(experiment_name, repo)
    flat = _flatten(merged)

    target_fields = {"action_type", "action_normalization", "action_normalization_only_xyz"}
    train_vals: dict[str, object] = {}
    for fk, fv in flat.items():
        short = fk.rsplit(".", 1)[-1]
        if short in target_fields and "dataloader_train" in fk:
            train_vals[short] = fv

    action_type_raw = str(train_vals.get("action_type", "absolute"))
    action_type = ACTION_TYPE_MAP.get(action_type_raw, action_type_raw)

    norm_raw = train_vals.get("action_normalization", "quantile")
    norm = "none" if norm_raw is None or str(norm_raw) == "None" else str(norm_raw)

    only_xyz = train_vals.get("action_normalization_only_xyz", False)
    if isinstance(only_xyz, str):
        only_xyz = only_xyz.lower() in ("true", "1", "yes")

    chunk_match = re.search(r"chunk(\d+)", experiment_name)
    num_steps = int(chunk_match.group(1)) if chunk_match else 16

    return {
        "ACTION_TYPE": action_type,
        "ACTION_NORMALIZATION": norm,
        "ACTION_NORMALIZATION_ONLY_XYZ": str(only_xyz),
        "NUM_STEPS": str(num_steps),
    }


def _fallback_from_name(experiment_name: str) -> dict[str, str]:
    """Name-based fallback when ConfigStore lookup fails."""
    name = experiment_name

    if "step_rel" in name:
        action_type = "relative"
    elif "raw_action" in name:
        action_type = "raw"
    else:
        action_type = "absolute"

    norm = "none" if "nonorm" in name else "quantile"
    only_xyz = "xyz_only" in name or "only_xyz" in name

    chunk_match = re.search(r"chunk(\d+)", name)
    num_steps = int(chunk_match.group(1)) if chunk_match else 16

    print(
        f"WARNING: '{name}' not found in ConfigStore, using name-based defaults. "
        f"Verify ACTION_TYPE={action_type}, ACTION_NORMALIZATION={norm}, "
        f"ACTION_NORMALIZATION_ONLY_XYZ={only_xyz} match your training config.",
        file=sys.stderr,
    )

    return {
        "ACTION_TYPE": action_type,
        "ACTION_NORMALIZATION": norm,
        "ACTION_NORMALIZATION_ONLY_XYZ": str(only_xyz),
        "NUM_STEPS": str(num_steps),
    }


def resolve(experiment_name: str) -> dict[str, str]:
    result = _resolve_from_configstore(experiment_name)
    if result is not None:
        return result
    return _fallback_from_name(experiment_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_name", nargs="?")
    parser.add_argument("--shell", metavar="NAME")
    args = parser.parse_args()

    name = args.shell or args.experiment_name
    if not name:
        parser.error("Provide experiment name as positional arg or --shell NAME")

    result = resolve(name)

    if args.shell:
        for k, v in result.items():
            print(f'{k}="{v}"')
    else:
        for k, v in result.items():
            print(f"{k}={v}")


if __name__ == "__main__":
    main()
