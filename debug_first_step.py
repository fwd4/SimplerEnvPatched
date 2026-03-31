#!/usr/bin/env python
"""Run a single env step for MS2 or MS3 and save the observation + server response.

Usage:
    python debug_first_step.py --backend ms2 --server_ip 127.0.0.1 --server_port 8000
    python debug_first_step.py --backend ms3 --server_ip 127.0.0.1 --server_port 8000

    # Then compare:
    python debug_first_step.py --compare debug_out/ms2 debug_out/ms3
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys

import numpy as np
import requests
from PIL import Image


def encode_image_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ======================================================
# === Backend: MS2 (SimplerEnv) ========================
# ======================================================

def get_obs_ms2(episode_id: int = 0) -> tuple[np.ndarray, str]:
    """Reset SimplerEnv spoon-on-towel and return (image, instruction)."""
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    env = simpler_env.make("widowx_spoon_on_towel")
    obs, _ = env.reset(options={"obj_init_options": {"episode_id": episode_id}})
    instruction = env.get_language_instruction()
    image = get_image_from_maniskill2_obs_dict(env, obs)
    env.close()
    return image, instruction


# ======================================================
# === Backend: MS3 (ManiSkill3) ========================
# ======================================================

_ms3_patched = False


def _patch_maniskill3() -> None:
    """Apply monkey-patches for known ManiSkill3 warnings and segfault."""
    global _ms3_patched
    if _ms3_patched:
        return
    _ms3_patched = True

    import atexit
    import os as _os

    import sapien
    from mani_skill.agents.controllers.pd_joint_pos import (
        PDJointPosMimicControllerConfig,
    )
    from mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.base_env import (
        BaseBridgeEnv,
        WidowX250SBridgeDatasetFlatTable,
    )

    _orig_ctrl_fget = WidowX250SBridgeDatasetFlatTable._controller_configs.fget

    def _ctrl_with_mimic(self):
        configs = _orig_ctrl_fget(self)
        for ctrl_dict in configs.values():
            gcfg = ctrl_dict.get("gripper")
            if isinstance(gcfg, PDJointPosMimicControllerConfig) and not gcfg.mimic:
                gcfg.mimic = {
                    self.gripper_joint_names[0]: {
                        "joint": self.gripper_joint_names[1],
                        "multiplier": 1.0,
                        "offset": 0.0,
                    }
                }
        return configs

    WidowX250SBridgeDatasetFlatTable._controller_configs = property(_ctrl_with_mimic)

    _orig_build = BaseBridgeEnv._build_actor_helper

    def _build_with_pose(self, model_id, scale=1, kinematic=False, initial_pose=None):
        if initial_pose is None:
            initial_pose = sapien.Pose([0, 0, 0.88])
        return _orig_build(
            self, model_id, scale=scale, kinematic=kinematic, initial_pose=initial_pose,
        )

    BaseBridgeEnv._build_actor_helper = _build_with_pose

    atexit.register(lambda: _os._exit(0))


def get_obs_ms3(episode_id: int = 0) -> tuple[np.ndarray, str]:
    """Reset ManiSkill3 spoon-on-towel and return (image, instruction)."""
    import torch
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    _patch_maniskill3()

    env = gym.make("PutSpoonOnTableClothInScene-v1", obs_mode="rgb+segmentation", num_envs=1)
    obs, _ = env.reset(seed=episode_id, options={"episode_id": torch.tensor([episode_id])})

    try:
        instr = env.unwrapped.get_language_instruction()
        if isinstance(instr, (list, tuple)):
            instruction = str(instr[0])
        else:
            instruction = str(instr)
    except (AttributeError, NotImplementedError):
        instruction = "put the spoon on the towel"

    camera_priority = ["overhead_camera", "3rd_view_camera", "base_camera"]
    sensor = obs["sensor_data"]
    cam = next((c for c in camera_priority if c in sensor), next(iter(sensor)))
    img = sensor[cam]["rgb"]
    if isinstance(img, torch.Tensor):
        img = img.cpu().numpy()
    img = img.astype(np.uint8)
    if img.ndim == 4:
        img = img[0]

    env.close()
    return img, instruction


# ======================================================
# === Server query =====================================
# ======================================================

def query_server(
    host: str, port: int, image: np.ndarray, instruction: str,
    domain_name: str = "bridge_orig_lerobot", image_size: int = 256,
    num_steps: int = 16,
) -> dict:
    url = f"http://{host}:{port}/predict"
    payload = {
        "image": encode_image_b64(image),
        "prompt": instruction,
        "domain_name": domain_name,
        "image_size": image_size,
        "num_steps": num_steps,
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


# ======================================================
# === Save / compare ===================================
# ======================================================

def save_debug(out_dir: str, image: np.ndarray, instruction: str, response: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)

    Image.fromarray(image.astype(np.uint8)).save(os.path.join(out_dir, "observation.png"))

    actions = np.array(response["action"], dtype=np.float64)
    first_action = actions[0]

    summary = {
        "instruction": instruction,
        "image_shape": list(image.shape),
        "image_mean_rgb": [round(float(v), 2) for v in image.mean(axis=(0, 1))],
        "action_chunk_shape": list(actions.shape),
        "first_action_full": [round(float(v), 6) for v in first_action],
        "first_action_xyz": [round(float(v), 6) for v in first_action[:3]],
        "first_action_rot6d": [round(float(v), 6) for v in first_action[3:9]],
        "first_action_gripper": round(float(first_action[9]), 6),
        "first_action_residual_10plus": [round(float(v), 6) for v in first_action[10:]],
    }

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(out_dir, "action_output.json"), "w") as f:
        json.dump({"action": response["action"]}, f, indent=2)

    print(f"\nSaved to {out_dir}/")
    print(f"  instruction:    {instruction}")
    print(f"  image shape:    {image.shape}")
    print(f"  image mean RGB: {summary['image_mean_rgb']}")
    print(f"  action chunk:   {actions.shape}")
    print(f"  first action:")
    print(f"    xyz:          {summary['first_action_xyz']}")
    print(f"    rot6d:        {summary['first_action_rot6d']}")
    print(f"    gripper:      {summary['first_action_gripper']}")


def compare_dirs(dir_a: str, dir_b: str) -> None:
    """Load two debug outputs and print a side-by-side comparison."""
    with open(os.path.join(dir_a, "summary.json")) as f:
        a = json.load(f)
    with open(os.path.join(dir_b, "summary.json")) as f:
        b = json.load(f)

    label_a = os.path.basename(dir_a)
    label_b = os.path.basename(dir_b)

    print(f"\n{'=' * 70}")
    print(f"Comparison: {label_a} vs {label_b}")
    print(f"{'=' * 70}")

    def _row(key: str, va, vb):
        if isinstance(va, list) and isinstance(vb, list):
            diff = [round(float(x) - float(y), 6) for x, y in zip(va, vb)]
            max_d = max(abs(d) for d in diff)
            print(f"\n  {key}:")
            print(f"    {label_a:5s}: {va}")
            print(f"    {label_b:5s}: {vb}")
            print(f"    diff:  {diff}  (max={max_d:.6f})")
        else:
            eq = "==" if va == vb else "!="
            print(f"\n  {key}:")
            print(f"    {label_a:5s}: {va}")
            print(f"    {label_b:5s}: {vb}  ({eq})")

    _row("instruction", a["instruction"], b["instruction"])
    _row("image_shape", a["image_shape"], b["image_shape"])
    _row("image_mean_rgb", a["image_mean_rgb"], b["image_mean_rgb"])
    _row("first_action_xyz", a["first_action_xyz"], b["first_action_xyz"])
    _row("first_action_rot6d", a["first_action_rot6d"], b["first_action_rot6d"])
    _row("first_action_gripper", a["first_action_gripper"], b["first_action_gripper"])

    # Pixel-level image comparison
    img_a = np.array(Image.open(os.path.join(dir_a, "observation.png")))
    img_b = np.array(Image.open(os.path.join(dir_b, "observation.png")))
    if img_a.shape == img_b.shape:
        pixel_diff = np.abs(img_a.astype(float) - img_b.astype(float))
        print(f"\n  pixel_diff (L1):")
        print(f"    mean: {pixel_diff.mean():.2f}")
        print(f"    max:  {pixel_diff.max():.0f}")
        diff_img = np.clip(pixel_diff * 5, 0, 255).astype(np.uint8)
        Image.fromarray(diff_img).save(os.path.join(dir_a, "..", "obs_diff_5x.png"))
        print(f"    saved amplified diff -> {os.path.join(dir_a, '..', 'obs_diff_5x.png')}")
    else:
        print(f"\n  pixel_diff: SHAPES DIFFER {img_a.shape} vs {img_b.shape}")

    print(f"\n{'=' * 70}")


# ======================================================
# === Main =============================================
# ======================================================

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    run_p = sub.add_parser("run", help="Run first step and save debug output")
    run_p.add_argument("--backend", required=True, choices=["ms2", "ms3"])
    run_p.add_argument("--server_ip", required=True)
    run_p.add_argument("--server_port", type=int, required=True)
    run_p.add_argument("--episode_id", type=int, default=0)
    run_p.add_argument("--out_dir", default="debug_out")
    run_p.add_argument("--out_name", default=None,
                       help="Subdirectory name under --out_dir (defaults to backend name)")
    run_p.add_argument("--num_steps", type=int, default=16)
    run_p.add_argument("--domain_name", default="bridge_orig_lerobot")
    run_p.add_argument("--image_size", type=int, default=256)
    run_p.add_argument("--image", default=None,
                       help="Path to a saved observation image (skips env creation, uses this image instead)")
    run_p.add_argument("--instruction", default=None,
                       help="Override instruction text (required when --image is used without an env)")

    cmp_p = sub.add_parser("compare", help="Compare two debug outputs")
    cmp_p.add_argument("dir_a")
    cmp_p.add_argument("dir_b")

    args = parser.parse_args()

    if args.cmd == "compare":
        compare_dirs(args.dir_a, args.dir_b)
        return

    if args.cmd != "run":
        parser.print_help()
        sys.exit(1)

    backend = args.backend
    out = os.path.join(args.out_dir, args.out_name or backend)

    if args.image:
        print(f"[{backend}] Loading image from {args.image}")
        image = np.array(Image.open(args.image).convert("RGB"))
        instruction = args.instruction or "put the spoon on the towel"
        print(f"[{backend}] Using instruction: {instruction!r}")
    else:
        print(f"[{backend}] Creating env and resetting episode {args.episode_id}...")
        if backend == "ms2":
            image, instruction = get_obs_ms2(args.episode_id)
        else:
            image, instruction = get_obs_ms3(args.episode_id)

    print(f"[{backend}] Querying server at {args.server_ip}:{args.server_port}...")
    response = query_server(
        args.server_ip, args.server_port, image, instruction,
        domain_name=args.domain_name, image_size=args.image_size,
        num_steps=args.num_steps,
    )

    save_debug(out, image, instruction, response)


if __name__ == "__main__":
    main()
