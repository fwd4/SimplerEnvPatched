"""ManiSkill3 Evaluation Client for UVA HTTP inference server.

Replaces the SimplerEnv (ManiSkill2) client with native ManiSkill3 environments.
Uses the same UVA HTTP server API (POST /predict, GET /info).

Server API (unchanged):
    POST /predict
        Request:  {"image": "<base64_png>", "prompt": str, "domain_name": str, "image_size": int, "num_steps": int}
        Response: {"action": [[a0_0, ...], ..., [aN_0, ...]], "video": ["<base64_png>", ...]}
    GET  /info
        Response: {"run_name": str, "checkpoint": str}

Usage examples:
    # Single task (ManiSkill3 env ID)
    python client_ms3.py --task PutCarrotOnPlateInScene-v1 \\
        --server_ip 127.0.0.1 --server_port 8000

    # Full bridge suite
    python client_ms3.py --task bridge \\
        --server_ip 127.0.0.1 --server_port 8000

    # Multiple individual tasks
    python client_ms3.py --task StackGreenCubeOnYellowCubeBakedTexInScene-v1 PutSpoonOnTableClothInScene-v1 \\
        --server_ip 127.0.0.1 --server_port 8000
"""

from __future__ import annotations

import argparse
import base64
import collections
import datetime
import io
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R


# ======================================================
# === ManiSkill3 task suites ===========================
# ======================================================

TASK_SUITES: dict[str, list[str]] = {
    "bridge": [
        "PutCarrotOnPlateInScene-v1",
        #"PutSpoonOnTableClothInScene-v1",
        "StackGreenCubeOnYellowCubeBakedTexInScene-v1",
        "PutEggplantInBasketScene-v1",
    ],
    "tabletop": [
        "PickCube-v1",
        "StackCube-v1",
        "PushCube-v1",
        "PlugCharger-v1",
        "PegInsertionSide-v1",
    ],
}

TASK_CONFIGS: dict[str, dict] = {
    "PutCarrotOnPlateInScene-v1": {
        "gripper_threshold": 0.95,
        "max_steps": 120,
    },
    # "PutSpoonOnTableClothInScene-v1": {
    #     "gripper_threshold": 0.7,
    #     "max_steps": 120,
    # },
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1": {
        "gripper_threshold": 0.91,
        "max_steps": 120,
    },
    "PutEggplantInBasketScene-v1": {
        "gripper_threshold": 0.8,
        "max_steps": 120,
        "action_offset": [0.015, -0.065, 0.015],
    },
    "PickCube-v1":          {"gripper_threshold": 0.9, "max_steps": 200},
    "StackCube-v1":         {"gripper_threshold": 0.9, "max_steps": 200},
    "PushCube-v1":          {"gripper_threshold": 0.9, "max_steps": 200},
    "PlugCharger-v1":       {"gripper_threshold": 0.9, "max_steps": 200},
    "PegInsertionSide-v1":  {"gripper_threshold": 0.9, "max_steps": 200},
}

_MAIN_CAMERA_CANDIDATES = [
    "overhead_camera",
    "3rd_view_camera",
    "base_camera",
    "front_camera",
]


def resolve_tasks(task_args: list[str]) -> list[str]:
    """Expand suite names and validate individual env IDs."""
    tasks: list[str] = []
    for t in task_args:
        if t in TASK_SUITES:
            tasks.extend(TASK_SUITES[t])
        else:
            tasks.append(t)
    return tasks


# ======================================================
# === ManiSkill3 environment helpers ===================
# ======================================================

_ms3_patched = False


def _patch_maniskill3() -> None:
    """Monkey-patch known ManiSkill3 issues before any env is created.

    1. Adds explicit ``mimic`` dict to the WidowX gripper controller config
       so ``PDJointPosMimicController`` doesn't warn about missing targets.
    2. Provides a default ``initial_pose`` in ``_build_actor_helper`` so the
       actor builder doesn't warn about missing poses.
    3. Registers an ``atexit`` handler that calls ``os._exit(0)`` to avoid the
       SAPIEN Vulkan cleanup segfault on process teardown.
    """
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

    # --- Fix 1: explicit mimic targets for the WidowX gripper ---------------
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

    # --- Fix 2: default initial pose for scene actors -----------------------
    _orig_build = BaseBridgeEnv._build_actor_helper

    def _build_with_pose(self, model_id, scale=1, kinematic=False, initial_pose=None):
        if initial_pose is None:
            initial_pose = sapien.Pose([0, 0, 0.88])
        return _orig_build(
            self, model_id, scale=scale, kinematic=kinematic, initial_pose=initial_pose,
        )

    BaseBridgeEnv._build_actor_helper = _build_with_pose

    # --- Fix 3: prevent SAPIEN Vulkan cleanup segfault ----------------------
    atexit.register(lambda: _os._exit(0))


def create_env(env_id: str, action_type: str = "absolute", **env_kwargs: Any):
    """Create a single ManiSkill3 environment.

    When *action_type* is ``"absolute"`` the arm EE-pose controller is
    switched from delta-pose mode (ManiSkill3 default) to absolute-pose
    mode so the 7-D ``[x, y, z, euler_x, euler_y, euler_z, gripper]``
    actions produced by the policy are interpreted as target poses in
    the robot base frame rather than deltas.
    """
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401 – registers gym envs

    _patch_maniskill3()
    env = gym.make(env_id, obs_mode="rgb+segmentation", num_envs=1, **env_kwargs)

    if action_type == "absolute":
        arm_ctrl = env.unwrapped.agent.controller.controllers["arm"]
        arm_ctrl.config.use_delta = False

    return env


def extract_image(obs: dict, camera_name: str | None = None) -> np.ndarray:
    """Extract RGB image (H, W, 3) uint8 from a ManiSkill3 observation dict."""
    sensor_data = obs["sensor_data"]

    if camera_name is None:
        for candidate in _MAIN_CAMERA_CANDIDATES:
            if candidate in sensor_data:
                camera_name = candidate
                break
        if camera_name is None:
            camera_name = next(iter(sensor_data))

    img = sensor_data[camera_name]["rgb"]
    if isinstance(img, torch.Tensor):
        img = img.cpu().numpy()
    img = img.astype(np.uint8)
    if img.ndim == 4:
        img = img[0]
    return img


def get_language_instruction(env) -> str:
    """Get the language instruction from a ManiSkill3 env."""
    try:
        instr = env.unwrapped.get_language_instruction()
        if isinstance(instr, (list, tuple)):
            return str(instr[0])
        return str(instr)
    except (AttributeError, NotImplementedError):
        return ""


# ======================================================
# === Rotation utilities ===============================
# ======================================================

def quat_to_rotate6d(q: np.ndarray) -> np.ndarray:
    return R.from_quat(q).as_matrix()[..., :, :2].reshape(q.shape[:-1] + (6,))


def rotate6d_to_euler_xyz(v6: np.ndarray) -> np.ndarray:
    v6 = np.asarray(v6)
    a1 = v6[..., 0:3]
    a2 = v6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    rot_mats = np.stack((b1, b2, b3), axis=-1)
    return R.from_matrix(rot_mats).as_euler("xyz")


# ======================================================
# === Video I/O ========================================
# ======================================================

def write_video(path: str, frames: list[np.ndarray], fps: int = 10) -> None:
    """Write a list of uint8 RGB frames to an MP4 file."""
    try:
        import imageio.v3 as iio
        iio.imwrite(path, np.stack(frames), fps=fps, codec="h264")
    except Exception:
        import imageio
        writer = imageio.get_writer(path, fps=fps)
        for f in frames:
            writer.append_data(f)
        writer.close()


def write_gif(path: str, frames: list[np.ndarray], duration_ms: int = 100) -> None:
    pil_frames = [Image.fromarray(f.astype(np.uint8)) for f in frames]
    pil_frames[0].save(
        path, save_all=True, append_images=pil_frames[1:],
        duration=duration_ms, loop=0, optimize=False,
    )


# ======================================================
# === UVA HTTP Client ==================================
# ======================================================

class UVAClient:
    """HTTP client for the UVA inference server.

    Handles request/response encoding, action chunk caching,
    denormalization, and 6D rotation -> Euler conversion.
    """

    def __init__(
        self,
        host: str,
        port: int,
        task_config: dict,
        *,
        timeout: int = 60,
        domain_name: str = "bridge_orig_lerobot",
        image_size: int = 256,
        num_steps: int = 30,
        action_start: int = 0,
        action_end: int | None = None,
        save_rollout_video: bool = False,
        debug: bool = False,
        action_stats_path: str | None = None,
        action_normalization: str | None = None,
        action_type: str = "absolute",
        action_offset: list[float] | None = None,
    ) -> None:
        if action_type not in ("absolute", "relative"):
            raise ValueError(f"action_type must be 'absolute' or 'relative', got {action_type!r}")
        self.action_type = action_type
        self.base_url = f"http://{host}:{port}"
        self.predict_url = f"{self.base_url}/predict"
        self.info_url = f"{self.base_url}/info"
        self.debug = debug
        self.timeout = None if debug else timeout
        self.domain_name = domain_name
        self.image_size = image_size
        self.num_steps = num_steps
        self.action_start = action_start
        self.action_end = action_end
        self.save_rollout_video = save_rollout_video
        self.gripper_threshold: float = task_config.get("gripper_threshold", 0.9)
        self.last_rollout_video_b64: list[str] = []
        self.server_rollout_frames: list[np.ndarray] = []
        self.server_rollout_fps: int = 5
        self.save_dir: str | None = None
        self.debug_log: list[dict] = []
        self._step_counter: int = 0
        self._request_counter: int = 0

        self._action_normalization = action_normalization
        self._action_stats: dict[str, np.ndarray] | None = None
        if action_stats_path is not None and action_normalization is not None:
            with open(action_stats_path, "r") as f:
                raw = json.load(f)
            self._action_stats = {k: np.array(v, dtype=np.float32) for k, v in raw.items()}
            print(f"Loaded action stats from {action_stats_path} (normalization={action_normalization})")

        if action_offset is not None:
            _offset = action_offset
        else:
            _offset = task_config.get("action_offset", [0.0, 0.0, 0.0])
        self.action_offset: np.ndarray = np.array(_offset, dtype=np.float64)
        if np.any(self.action_offset != 0.0):
            print(f"Action offset (base frame): {self.action_offset.tolist()}")

        self.reset()

    # --- Denormalization ---

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        if self._action_stats is None or self._action_normalization is None:
            return action
        stat_dim = len(next(iter(self._action_stats.values())))
        act = action[..., :stat_dim]
        gripper = act[..., -1].copy()
        if self._action_normalization == "quantile":
            q01, q99 = self._action_stats["q01"], self._action_stats["q99"]
            denom = np.where(np.abs(q99 - q01) < 1e-8, 1.0, q99 - q01)
            act = (act + 1.0) / 2.0 * denom + q01
        elif self._action_normalization == "meanstd":
            mean, std = self._action_stats["mean"], self._action_stats["std"]
            std = np.where(np.abs(std) < 1e-8, 1.0, std)
            act = act * std + mean
        else:
            return action
        act[..., -1] = gripper
        denormed = action.copy()
        denormed[..., :stat_dim] = act
        return denormed

    # --- Server communication ---

    def check_server(self) -> dict:
        import requests
        resp = requests.get(self.info_url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def reset(self, instruction: str | None = None) -> None:
        self.instruction = instruction
        self.action_plan: collections.deque[list[float]] = collections.deque()
        self.last_rollout_video_b64 = []
        self.server_rollout_frames = []
        self.debug_log = []
        self._step_counter = 0
        self._request_counter = 0

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction

    @staticmethod
    def _encode_image_base64(image: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(image.astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    @staticmethod
    def _decode_rollout_frames(video_b64: list[str]) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for b64_str in video_b64:
            with Image.open(io.BytesIO(base64.b64decode(b64_str))) as img:
                frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8).copy())
        return frames

    # --- Core step ---

    def step(self, image: np.ndarray) -> np.ndarray:
        """Query the server for the next action and post-process it.

        Returns (7,) array: [x, y, z, euler_x, euler_y, euler_z, gripper].
        """
        import requests

        new_request = False
        if not self.action_plan:
            new_request = True
            self._request_counter += 1
            payload: dict = {
                "image": self._encode_image_base64(image),
                "prompt": self.instruction,
                "domain_name": self.domain_name,
                "image_size": self.image_size,
                "num_steps": self.num_steps,
            }
            if self.save_dir:
                payload["save_dir"] = self.save_dir
            try:
                t0 = time.monotonic()
                resp = requests.post(self.predict_url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                result: dict = resp.json()
                if self.debug:
                    print(f"  [request {self._request_counter}] "
                          f"{time.monotonic() - t0:.2f}s, "
                          f"action_shape=({len(result.get('action', []))}, ...)")

                action_list = np.array(result["action"], dtype=np.float32).tolist()
                total = len(action_list)
                start = self.action_start
                end = self.action_end if self.action_end is not None else total
                action_list = action_list[start:end]
                self.action_plan.extend(action_list)

                if self.save_rollout_video:
                    self.last_rollout_video_b64 = result.get("video", [])
                    self.server_rollout_frames.extend(
                        self._decode_rollout_frames(self.last_rollout_video_b64)
                    )
            except Exception as e:
                print(f"  POST /predict failed: {e}")
                if self.debug:
                    import traceback; traceback.print_exc()
                return np.zeros(7, dtype=np.float32)

        action_pred = np.array(self.action_plan.popleft(), dtype=np.float32)
        action_pred = self._denormalize_action(action_pred)

        if self.action_type == "relative":
            action_final = self._postprocess_relative(action_pred)
        else:
            action_final = self._postprocess_absolute(action_pred)

        if self.debug:
            self._step_counter += 1
            self.debug_log.append({
                "step": self._step_counter,
                "request_id": self._request_counter,
                "new_request": new_request,
                "raw": [round(float(v), 6) for v in action_pred],
                "final": [round(float(v), 6) for v in action_final],
            })

        return action_final

    def _postprocess_absolute(self, action_pred: np.ndarray) -> np.ndarray:
        xyz = action_pred[:3] + self.action_offset
        euler = rotate6d_to_euler_xyz(action_pred[3:9])
        euler = euler + np.array([0.0, math.pi / 2, 0.0])
        gripper = -1.0 if action_pred[9] < self.gripper_threshold else 1.0
        return np.concatenate([xyz, euler, np.array([gripper])])

    def _postprocess_relative(self, action_pred: np.ndarray) -> np.ndarray:
        delta_xyz = action_pred[:3]
        rot_axangle = R.from_euler("xyz", action_pred[3:6]).as_rotvec()
        gripper = 2.0 * (action_pred[6] > self.gripper_threshold) - 1.0
        return np.concatenate([delta_xyz, rot_axangle, np.array([gripper])])

    # --- Debug / video helpers ---

    def save_debug_log(self, path: str) -> None:
        if not self.debug or not self.debug_log:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.debug_log, f, indent=2)

    def save_server_rollout_video(self, path: str) -> str | None:
        if not self.server_rollout_frames:
            return None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write_video(path, self.server_rollout_frames, fps=self.server_rollout_fps)
        return path


# ======================================================
# === Evaluation =======================================
# ======================================================

def evaluate_episode(
    client: UVAClient,
    env_id: str,
    task_config: dict,
    episode_id: int,
    episode_dir: str,
    *,
    camera: str | None = None,
    save_episode_video: bool = True,
    save_rollout_gif: bool = True,
    uva_results_dir: str | None = None,
) -> dict | None:
    """Run a single ManiSkill3 evaluation episode."""
    os.makedirs(episode_dir, exist_ok=True)
    max_steps: int = task_config.get("max_steps", 200)

    client.save_dir = uva_results_dir

    env = create_env(env_id, action_type=client.action_type)

    obs, _ = env.reset(seed=episode_id, options={"episode_id": torch.tensor([episode_id])})
    instruction = get_language_instruction(env)
    if not instruction:
        instruction = env_id

    print(f"  Episode {episode_id} | {env_id} | \"{instruction}\"")
    client.reset(instruction)
    client.save_dir = uva_results_dir

    images: list[np.ndarray] = []
    reward = 0.0
    success = False
    step_idx = 0
    t0 = time.time()

    for step_idx in range(max_steps):
        image = extract_image(obs, camera)
        action = client.step(image)
        images.append(image.copy())

        action_t = torch.from_numpy(action).float().unsqueeze(0)
        obs, rew, terminated, truncated, info = env.step(action_t)

        if isinstance(rew, torch.Tensor):
            reward = float(rew.item())
        else:
            reward = float(rew)

        suc = info.get("success", terminated)
        if isinstance(suc, torch.Tensor):
            success = bool(suc.item())
        else:
            success = bool(suc)

        done = bool(terminated.item() if isinstance(terminated, torch.Tensor) else terminated)
        if done or success:
            print(f"    -> completed in {step_idx + 1} steps (success={success})")
            break

    duration = time.time() - t0
    env.close()

    # Save outputs
    video_path = os.path.join(episode_dir, f"{env_id}_{episode_id}_{float(success):.2f}.mp4")
    if save_episode_video and images:
        write_video(video_path, images, fps=10)

    gif_path = os.path.join(episode_dir, f"{env_id}_{episode_id}_rollout.gif")
    if save_rollout_gif and images:
        write_gif(gif_path, images)

    server_rollout_path = os.path.join(episode_dir, f"{env_id}_{episode_id}_server_rollout.mp4")
    client.save_server_rollout_video(server_rollout_path)

    debug_path = os.path.join(episode_dir, f"{env_id}_{episode_id}_debug.json")
    client.save_debug_log(debug_path)

    result = {
        "env_id": env_id,
        "episode_id": episode_id,
        "success": success,
        "reward": reward,
        "steps": step_idx + 1,
        "duration_sec": duration,
    }
    with open(os.path.join(episode_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    return result


# ======================================================
# === CLI ==============================================
# ======================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ManiSkill3 evaluation client for UVA HTTP inference server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--task", type=str, nargs="+", required=True,
        help="ManiSkill3 env ID(s) or suite name (e.g. 'bridge', "
             "'PutCarrotOnPlateInScene-v1')",
    )
    p.add_argument("--server_ip", type=str, required=True)
    p.add_argument("--server_port", type=int, required=True)
    p.add_argument("--domain_name", type=str, default="bridge_orig_lerobot")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--num_steps", type=int, default=30,
                   help="Denoising steps per server request")
    p.add_argument("--action_start", type=int, default=0)
    p.add_argument("--action_end", type=int, default=None)
    p.add_argument("--num_episodes", type=int, default=24)
    p.add_argument("--output_dir", type=str, default="results/")
    p.add_argument("--camera", type=str, default=None,
                   help="Camera name for observation (auto-detected if omitted)")
    p.add_argument("--save_rollout_video", action="store_true")
    p.add_argument("--no_episode_video", action="store_true")
    p.add_argument("--no_rollout_gif", action="store_true")
    p.add_argument("--no_server_dump", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--action_stats", type=str, default=None)
    p.add_argument("--action_normalization", type=str, default=None,
                   choices=["quantile", "meanstd"])
    p.add_argument("--action_type", type=str, default="absolute",
                   choices=["absolute", "relative"])
    p.add_argument("--action_offset", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"))
    p.add_argument("--expected_run_name", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tasks = resolve_tasks(args.task)
    print(f"[ms3-client] Tasks: {tasks}")

    # Verify server
    dummy_cfg = TASK_CONFIGS.get(tasks[0], {"gripper_threshold": 0.9})
    client = UVAClient(
        args.server_ip, args.server_port, dummy_cfg,
        domain_name=args.domain_name, image_size=args.image_size,
        num_steps=args.num_steps, action_start=args.action_start,
        action_end=args.action_end, save_rollout_video=args.save_rollout_video,
        debug=args.debug, action_stats_path=args.action_stats,
        action_normalization=args.action_normalization,
        action_type=args.action_type, action_offset=args.action_offset,
    )
    server_info = client.check_server()
    print(f"[ms3-client] Server: run_name={server_info.get('run_name')}, "
          f"checkpoint={server_info.get('checkpoint')}")

    if args.expected_run_name:
        actual = server_info.get("run_name", "")
        if args.expected_run_name not in actual:
            print(f"ERROR: server run_name mismatch: expected '{args.expected_run_name}' "
                  f"in '{actual}'")
            sys.exit(1)

    # Save experiment params
    params = {
        "server": {k: server_info.get(k, "") for k in
                   ["run_name", "checkpoint", "guidance", "seed", "fps",
                    "action_chunk_size", "max_action_dim"]},
        "client": {
            "tasks": tasks, "num_episodes": args.num_episodes,
            "action_type": args.action_type, "image_size": args.image_size,
            "num_steps": args.num_steps, "domain_name": args.domain_name,
            "action_start": args.action_start, "action_end": args.action_end,
        },
    }
    with open(os.path.join(args.output_dir, "params.json"), "w") as f:
        json.dump(params, f, indent=2)

    # Run evaluation
    all_summaries: list[dict] = []

    for env_id in tasks:
        task_cfg = TASK_CONFIGS.get(env_id, {"gripper_threshold": 0.9, "max_steps": 200})
        task_dir = os.path.join(args.output_dir, env_id)
        os.makedirs(task_dir, exist_ok=True)

        task_client = UVAClient(
            args.server_ip, args.server_port, task_cfg,
            domain_name=args.domain_name, image_size=args.image_size,
            num_steps=args.num_steps, action_start=args.action_start,
            action_end=args.action_end, save_rollout_video=args.save_rollout_video,
            debug=args.debug, action_stats_path=args.action_stats,
            action_normalization=args.action_normalization,
            action_type=args.action_type, action_offset=args.action_offset,
        )
        task_client.server_rollout_fps = int(server_info.get("fps", 5) or 5)

        print(f"\n{'=' * 60}")
        print(f"Task: {env_id}  ({args.num_episodes} episodes)")
        print(f"{'=' * 60}")

        success_count = 0
        for ep in range(args.num_episodes):
            ep_dir = os.path.join(task_dir, f"episode_{ep}")
            uva_dir = None if args.no_server_dump else os.path.join(ep_dir, "uva_results")
            try:
                result = evaluate_episode(
                    task_client, env_id, task_cfg, ep, ep_dir,
                    camera=args.camera,
                    save_episode_video=not args.no_episode_video,
                    save_rollout_gif=not args.no_rollout_gif,
                    uva_results_dir=uva_dir,
                )
                if result and result.get("success"):
                    success_count += 1
            except KeyboardInterrupt:
                print("\nInterrupted. Exiting.")
                sys.exit(0)
            except Exception as e:
                print(f"  Episode {ep} failed: {e}")
                if args.debug:
                    import traceback; traceback.print_exc()

        rate = success_count / args.num_episodes * 100
        summary = {
            "env_id": env_id,
            "num_episodes": args.num_episodes,
            "success_count": success_count,
            "success_rate": rate,
        }
        all_summaries.append(summary)
        with open(os.path.join(task_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n  {env_id}: {success_count}/{args.num_episodes} = {rate:.1f}%")

    # Final summary
    print(f"\n{'=' * 60}")
    print("Results:")
    print(f"{'=' * 60}")
    for s in all_summaries:
        print(f"  {s['env_id']:50s} {s['success_count']:3d}/{s['num_episodes']:3d} "
              f"= {s['success_rate']:.1f}%")

    with open(os.path.join(args.output_dir, "all_summaries.json"), "w") as f:
        json.dump(all_summaries, f, indent=2)

    print(f"\nOutputs saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
