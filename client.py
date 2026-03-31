"""Unified WidowX Evaluation Client for UVA HTTP inference server.

Designed to work with:
    projects/cosmos3/uva/evaluation/http_inference_server_action.py

Server API:
    POST /predict
        Request:  {"image": "<base64_png>", "prompt": str, "domain_name": str, "image_size": int, "num_steps": int}
        Response: {"action": [[a0_0, ...], ..., [aN_0, ...]], "video": ["<base64_png>", ...]}
    GET  /info
        Response: {"run_name": str, "checkpoint": str}

Usage examples:
    # Single task
    python client.py --task widowx_stack_cube \\
        --server_ip 127.0.0.1 --server_port 8000

    # Multiple tasks
    python client.py --task widowx_stack_cube widowx_spoon_on_towel \\
        --server_ip 127.0.0.1 --server_port 8000

    # With connection info file
    python client.py --task widowx_carrot_on_plate \\
        --connection_info /path/to/info.json

    # Custom config + episode count + save rollout videos
    python client.py --task widowx_stack_cube \\
        --config my_config.json --num_episodes 48 --save_rollout_video \\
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

import numpy as np
import requests
from PIL import Image
from scipy.spatial.transform import Rotation as R

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.utils.visualization import write_video



# ======================================================
# === Task configurations ==============================
# ======================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CONFIG_PATH = os.path.join(_SCRIPT_DIR, "configs", "task_configs.json")

def load_task_configs(config_path: str | None = None) -> dict[str, dict]:
    """Load task configurations from a JSON file."""
    path = config_path or _DEFAULT_CONFIG_PATH
    with open(path, "r") as f:
        return json.load(f)


# ======================================================
# === Utility: Rotation conversions ====================
# ======================================================

def quat_to_rotate6d(q: np.ndarray) -> np.ndarray:
    """Convert quaternion to 6D rotation representation."""
    return R.from_quat(q).as_matrix()[..., :, :2].reshape(q.shape[:-1] + (6,))


def rotate6d_to_euler_xyz(v6: np.ndarray) -> np.ndarray:
    """Convert 6D rotation representation back to Euler angles (xyz).

    6D layout (consecutive): [col0_r0, col0_r1, col0_r2, col1_r0, col1_r1, col1_r2]
    i.e. the first two columns of the rotation matrix flattened consecutively.

    Args:
        v6: (..., 6) array of 6D rotation values.

    Returns:
        (..., 3) Euler angles in xyz convention.
    """
    v6 = np.asarray(v6)
    if v6.shape[-1] != 6:
        raise ValueError(f"Last dimension must be 6, got {v6.shape[-1]}")

    a1 = v6[..., 0:3]  # first column of rotation matrix
    a2 = v6[..., 3:6]  # second column of rotation matrix

    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    rot_mats = np.stack((b1, b2, b3), axis=-1)
    return R.from_matrix(rot_mats).as_euler("xyz")


# ======================================================
# === UVA HTTP Client ==================================
# ======================================================

class WidowXClient:
    """HTTP client for the UVA HTTP inference server (http_inference_server_action.py).

    Calls POST /predict with:
        {"image": "<base64_png>", "prompt": str, "domain_name": str, "image_size": int, "num_steps": int}
    and receives:
        {"action": [[a0_0, ...], ..., [aN_0, ...]], "video": ["<base64_png>", ...]}

    Post-processing (denormalization + 6D rotation -> Euler + gripper binarisation) is
    handled internally based on the task configuration.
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
        # Stores the latest rollout video frames (base64 PNGs) from the server
        self.last_rollout_video_b64: list[str] = []
        # Accumulates all server-predicted rollout frames across the episode.
        self.server_rollout_frames: list[np.ndarray] = []
        self.server_rollout_fps: int = 5
        # Server-side save directory for the current episode (sent in each request)
        self.save_dir: str | None = None
        # Debug logging: per-step action trace
        self.debug_log: list[dict] = []
        self._step_counter: int = 0
        self._request_counter: int = 0

        # Action denormalization
        self._action_normalization = action_normalization
        self._action_stats: dict[str, np.ndarray] | None = None
        if action_stats_path is not None and action_normalization is not None:
            self._action_stats = self._load_action_stats(action_stats_path)
            print(f"📊 Loaded action stats from {action_stats_path} "
                  f"(normalization={action_normalization})")

        # Spatial offset applied to absolute action xyz (in robot base frame).
        # CLI --action_offset overrides per-task config.
        if action_offset is not None:
            _offset = action_offset
        else:
            _offset = task_config.get("action_offset", [0.0, 0.0, 0.0])
        self.action_offset: np.ndarray = np.array(_offset, dtype=np.float64)
        if np.any(self.action_offset != 0.0):
            print(f"📐 Action offset (base frame): {self.action_offset.tolist()}")

        self.reset()

    # ------------------------------------------------------------------
    # Action denormalization
    # ------------------------------------------------------------------

    @staticmethod
    def _load_action_stats(path: str) -> dict[str, np.ndarray]:
        """Load pre-computed action normalization stats from a JSON file.

        Expected keys: q01, q99 (for quantile) or mean, std (for meanstd).
        Stats are generated by scripts/compute_bridge_action_stats.py and
        stored at ``<shard_root>/meta/action_stats_<action_type>_<rotation>.json``.

        TODO: auto-download from dataset shard_root when not found locally.
        """
        with open(path, "r") as f:
            raw = json.load(f)
        return {k: np.array(v, dtype=np.float32) for k, v in raw.items()}

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        """Inverse of BridgeOrigLeRobotDataset._normalize_action.

        The server may return padded actions (e.g. 32-dim when the real action
        is only 10-dim).  We only denormalize the first ``D`` dimensions where
        ``D = len(stats)``, and leave the padding untouched.

        Within those ``D`` dims the **last one is the gripper** which was never
        normalized during training, so it is preserved as-is.
        """
        if self._action_stats is None or self._action_normalization is None:
            return action

        stat_dim = len(next(iter(self._action_stats.values())))
        act = action[..., :stat_dim]
        gripper = act[..., -1].copy()

        if self._action_normalization == "quantile":
            q01 = self._action_stats["q01"]
            q99 = self._action_stats["q99"]
            denom = q99 - q01
            denom = np.where(np.abs(denom) < 1e-8, 1.0, denom)
            act = (act + 1.0) / 2.0 * denom + q01
        elif self._action_normalization == "meanstd":
            mean = self._action_stats["mean"]
            std = self._action_stats["std"]
            std = np.where(np.abs(std) < 1e-8, 1.0, std)
            act = act * std + mean
        else:
            return action

        act[..., -1] = gripper
        denormed = action.copy()
        denormed[..., :stat_dim] = act
        return denormed

    # ------------------------------------------------------------------
    # Server connectivity
    # ------------------------------------------------------------------

    def check_server(self) -> dict:
        """Call GET /info to verify server connectivity and return model info."""
        if self.debug:
            print(f"[DEBUG] GET {self.info_url} (timeout={self.timeout})")
        response = requests.get(self.info_url, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self, proprio: np.ndarray | None = None, instruction: str | None = None) -> None:
        self.proprio = proprio
        self.instruction = instruction
        self.action_plan: collections.deque[list[float]] = collections.deque()
        self.last_rollout_video_b64 = []
        self.server_rollout_frames = []
        self.debug_log = []
        self._step_counter = 0
        self._request_counter = 0

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction

    # ------------------------------------------------------------------
    # Image encoding (matches server's _decode_base64_png_to_rgb_uint8)
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_image_base64(image: np.ndarray) -> str:
        """Convert numpy HWC uint8 image to base64-encoded PNG string."""
        pil_img = Image.fromarray(image.astype(np.uint8))
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _decode_rollout_video_frames(video_b64: list[str]) -> list[np.ndarray]:
        """Decode server-returned PNG frames into RGB uint8 numpy arrays."""
        frames: list[np.ndarray] = []
        for b64_str in video_b64:
            raw = base64.b64decode(b64_str)
            with Image.open(io.BytesIO(raw)) as img:
                frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8).copy())
        return frames

    # ------------------------------------------------------------------
    # Core step
    # ------------------------------------------------------------------

    def step(self, image: np.ndarray) -> np.ndarray:
        """Query POST /predict for the next action and post-process it.

        The server returns ``action_chunk_size`` steps at once; this method
        caches the chunk and pops one step per call.

        Returns:
            np.ndarray of shape ``(7,)`` – ``[x, y, z, euler_x, euler_y, euler_z, gripper]``.
        """
        new_request = False
        if not self.action_plan:
            new_request = True
            self._request_counter += 1
            # Build payload matching server's expected request format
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
                if self.debug:
                    t0 = time.monotonic()
                    print(f"[DEBUG] POST {self.predict_url} (timeout={self.timeout}, "
                          f"image={image.shape}, prompt={self.instruction!r})")
                response = requests.post(self.predict_url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                result: dict = response.json()
                if self.debug:
                    elapsed = time.monotonic() - t0
                    print(f"[DEBUG] POST /predict returned in {elapsed:.2f}s, "
                          f"action_shape=({len(result.get('action', []))}, ...), "
                          f"video_frames={len(result.get('video', []))}")

                # Server returns {"action": [[...], ...], "video": ["<b64>", ...]}
                action_seq = np.array(result["action"], dtype=np.float32)  # (T, D)
                action_list = action_seq.tolist()
                total = len(action_list)
                start = self.action_start
                end = self.action_end if self.action_end is not None else total
                if start != 0 or end != total:
                    if self.debug:
                        print(f"[DEBUG] Slicing action chunk: action[{start}:{end}] "
                              f"(using {end - start}/{total} steps)")
                    action_list = action_list[start:end]
                self.action_plan.extend(action_list)

                # Optionally keep rollout video for saving later
                if self.save_rollout_video:
                    self.last_rollout_video_b64 = result.get("video", [])
                    self.server_rollout_frames.extend(
                        self._decode_rollout_video_frames(self.last_rollout_video_b64)
                    )

            except Exception as e:
                print(f"[Client] POST /predict failed: {e}")
                if self.debug:
                    import traceback
                    traceback.print_exc()
                return np.zeros_like(self.proprio)

        action_pred = np.array(self.action_plan.popleft(), dtype=np.float32)

        # Denormalize model output back to real action space
        action_pred = self._denormalize_action(action_pred)

        if self.action_type == "relative":
            action_final = self._postprocess_relative(action_pred)
        else:
            action_final = self._postprocess_absolute(action_pred)

        # --- Debug logging ---
        if self.debug:
            self._step_counter += 1
            log_entry: dict = {
                "step":             self._step_counter,
                "request_id":       self._request_counter,
                "new_request":      new_request,
                "action_type":      self.action_type,
                "raw_action_pred":  [round(float(v), 6) for v in action_pred],
                "gripper_threshold": self.gripper_threshold,
                "action_final":     [round(float(v), 6) for v in action_final],
            }
            if self.action_type == "absolute":
                log_entry.update({
                    "xyz":          [round(float(v), 6) for v in action_pred[:3]],
                    "rot6d":        [round(float(v), 6) for v in action_pred[3:9]],
                    "gripper_raw":  round(float(action_pred[9]), 6),
                })
            else:
                log_entry.update({
                    "delta_xyz":        [round(float(v), 6) for v in action_pred[:3]],
                    "delta_euler_rpy":  [round(float(v), 6) for v in action_pred[3:6]],
                    "gripper_raw":      round(float(action_pred[6]), 6),
                })
            self.debug_log.append(log_entry)

        return action_final

    def _postprocess_absolute(self, action_pred: np.ndarray) -> np.ndarray:
        """Post-process absolute action: 10D [xyz(3), rot6d(6), gripper(1)] -> 7D env action."""
        self.proprio[:10] = action_pred[:10]

        xyz = action_pred[:3] + self.action_offset

        euler = rotate6d_to_euler_xyz(action_pred[3:9])
        euler = euler + np.array([0.0, math.pi / 2, 0.0])

        gripper = -1.0 if action_pred[9] < self.gripper_threshold else 1.0
        return np.concatenate([xyz, euler, np.array([gripper])])

    def _postprocess_relative(self, action_pred: np.ndarray) -> np.ndarray:
        """Post-process relative action: 7D [Δxyz(3), Δeuler_rpy(3), gripper(1)] -> 7D env action.

        Converts Euler RPY deltas to axis-angle for the SimplerEnv delta-pose controller
        (``arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos``).
        """
        delta_xyz = action_pred[:3]
        delta_euler = action_pred[3:6]

        rot_axangle = R.from_euler("xyz", delta_euler).as_rotvec()

        gripper = 2.0 * (action_pred[6] > self.gripper_threshold) - 1.0
        return np.concatenate([delta_xyz, rot_axangle, np.array([gripper])])

    # ------------------------------------------------------------------
    # Debug log helpers
    # ------------------------------------------------------------------

    def save_debug_log(self, path: str) -> None:
        """Save the per-step debug log as a compact JSON file.

        Each entry contains raw model output, post-processed action, and
        gripper information for easy inspection and debugging.
        List values (e.g. action arrays) are kept on a single line for readability.

        The file is only written when ``self.debug`` is True and at least
        one step has been recorded.
        """
        if not self.debug or not self.debug_log:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        class _CompactListEncoder(json.JSONEncoder):
            """JSON encoder that keeps flat numeric lists on one line."""

            def encode(self, o: object) -> str:
                return self._encode(o, indent_level=0)

            def _encode(self, o: object, indent_level: int) -> str:
                indent = "  " * indent_level
                child_indent = "  " * (indent_level + 1)
                if isinstance(o, dict):
                    if not o:
                        return "{}"
                    items = []
                    for k, v in o.items():
                        items.append(f"{child_indent}{json.dumps(k)}: {self._encode(v, indent_level + 1)}")
                    return "{\n" + ",\n".join(items) + "\n" + indent + "}"
                elif isinstance(o, list) and o and all(isinstance(x, (int, float)) for x in o):
                    # Flat numeric list → single line
                    return "[" + ", ".join(json.dumps(x) for x in o) + "]"
                elif isinstance(o, list):
                    if not o:
                        return "[]"
                    items = [f"{child_indent}{self._encode(x, indent_level + 1)}" for x in o]
                    return "[\n" + ",\n".join(items) + "\n" + indent + "]"
                else:
                    return json.dumps(o)

        with open(path, "w") as f:
            f.write(_CompactListEncoder().encode(self.debug_log))
            f.write("\n")
        print(f"🐛 Saved debug action log ({len(self.debug_log)} steps) → {path}")

    # ------------------------------------------------------------------
    # Rollout video helpers
    # ------------------------------------------------------------------

    def save_server_rollout_video(self, path: str) -> str | None:
        """Save all server-predicted rollout frames for the episode as an MP4."""
        if not self.server_rollout_frames:
            return None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write_video(path, self.server_rollout_frames, fps=self.server_rollout_fps)
        print(f"🎞️  Saved server rollout MP4 ({len(self.server_rollout_frames)} frames) → {path}")
        return path




# ======================================================
# === Evaluation routine ===============================
# ======================================================

def evaluate_policy_widowx(
    client: WidowXClient,
    task: str,
    task_config: dict,
    episode_dir: str,
    proc_id: int,
    uva_results_dir: str | None = None,
    no_overlay: bool = False,
    save_episode_video: bool = True,
    save_rollout_gif: bool = True,
) -> dict | None:
    """Run a single evaluation episode for *task* and return the result dict.

    Args:
        client: WidowX HTTP client instance.
        task: Task name (e.g. ``widowx_stack_cube``).
        task_config: Task-specific config dict.
        episode_dir: Directory to save episode outputs (video, GIF, logs).
        proc_id: Episode / process id.
        uva_results_dir: If set, the server will dump inference results here.
        no_overlay: If True, disable RGB overlay to show raw sim rendering.
    """
    os.makedirs(episode_dir, exist_ok=True)
    log_path = os.path.join(episode_dir, "widowx_results.txt")

    max_steps: int = task_config.get("max_steps", 120)

    # Tell the server where to dump inference results for this episode
    client.save_dir = uva_results_dir

    print("\n" + "=" * 70)
    print(f"🧩 Eval Task: {task} | Proc ID: {proc_id}")
    if uva_results_dir:
        print(f"📂 Server dump → {uva_results_dir}")
    print("=" * 70)

    try:
        images: list[np.ndarray] = []
        env_kwargs: dict = {}
        if client.action_type == "relative":
            env_kwargs["control_mode"] = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
        env = simpler_env.make(task, **env_kwargs)
        if no_overlay:
            env.rgb_overlay_img = None
        obs, _ = env.reset(options={"obj_init_options": {"episode_id": proc_id}})
        instruction = env.get_language_instruction()
        print(f"📝 Instruction: {instruction}")

        # Initialise proprio (zeros; UVA server does not use proprio) & reset client
        proprio = np.zeros(20, dtype=np.float32)
        client.reset(proprio, instruction)
        # Restore save_dir after reset (reset clears action plan but not save_dir)
        client.save_dir = uva_results_dir

        # === Run environment loop ===
        task_start = time.time()
        reward = 0.0
        done = False
        step_idx = 0
        for step_idx in range(max_steps):
            new_instruction = env.get_language_instruction()
            if new_instruction != client.instruction:
                client.set_instruction(new_instruction)
                print(f"📝 Instruction updated: {new_instruction}")

            image = get_image_from_maniskill2_obs_dict(env, obs)
            action = client.step(image)
            obs, reward, done, _, _ = env.step(action)
            images.append(image.copy())

            if done:
                print(f"✅ Task {task} completed in {step_idx + 1} steps (suc={done})")
                break

        # === Save video & log ===
        duration = time.time() - task_start
        out_video = os.path.join(episode_dir, f"{task}_{proc_id}_{done:.2f}.mp4")
        if save_episode_video:
            write_video(out_video, images, fps=10)

        server_rollout_video_path = os.path.join(
            episode_dir, "server_predictions", f"{task}_{proc_id}_server_rollout.mp4"
        )
        saved_server_rollout_video = client.save_server_rollout_video(server_rollout_video_path)

        # Save actual rollout as GIF
        rollout_gif_path = os.path.join(episode_dir, f"{task}_{proc_id}_rollout.gif")
        if save_rollout_gif and images:
            pil_frames = [Image.fromarray(img.astype(np.uint8)) for img in images]
            pil_frames[0].save(
                rollout_gif_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=100,
                loop=0,
                optimize=False,
            )
            print(f"🎞️  Saved rollout GIF ({len(pil_frames)} frames) → {rollout_gif_path}")

        # Save per-step debug action log when debug mode is enabled
        debug_log_path = os.path.join(episode_dir, f"{task}_{proc_id}_debug_actions.json")
        client.save_debug_log(debug_log_path)

        result = {
            "task": task,
            "reward": float(reward),
            "done": bool(done),
            "steps": step_idx + 1,
            "duration_sec": duration,
            "output": out_video if save_episode_video else "",
            "server_rollout_output": saved_server_rollout_video or "",
            "proc_id": proc_id,
            "episode_dir": episode_dir,
        }

        with open(log_path, "a+") as f:
            f.write(json.dumps(result) + "\n")

        print(f"🎥 Saved video to {out_video}")
        print(f"🕒 Task duration: {duration:.1f}s")
        return result

    except Exception as e:
        print(f"❌ Error during task {task}: {e}")
        with open(log_path, "a+") as f:
            f.write(json.dumps({"task": task, "proc_id": proc_id, "error": str(e)}) + "\n")
        return None


# ======================================================
# === CLI helpers ======================================
# ======================================================

def wait_for_connection_info(path: str) -> tuple[str, int]:
    """Block until the server writes its connection info JSON, then return (host, port)."""
    print(f"🔍 Waiting for connection info file: {path}")
    spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    i = 0
    while not os.path.exists(path):
        sys.stdout.write(f"\r{spinner[i % len(spinner)]} Waiting for UVA server to start...")
        sys.stdout.flush()
        time.sleep(0.5)
        i += 1
    print("\n✅ Connection info file found!")

    with open(path, "r") as f:
        infos = json.load(f)
    host, port = infos["host"], infos["port"]
    print(f"🔗 Loaded UVA server info: host={host}, port={port}")
    return host, port


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified WidowX Evaluation Client for UVA HTTP inference server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--task",
        type=str,
        nargs="+",
        required=True,
        help="Task(s) to evaluate (e.g. widowx_stack_cube widowx_put_eggplant_in_basket)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a custom task config JSON (default: configs/task_configs.json)",
    )
    parser.add_argument("--connection_info", type=str, default=None, help="Path to server info.json")
    parser.add_argument("--server_ip", type=str, default=None, help="Manual server IP")
    parser.add_argument("--server_port", type=int, default=None, help="Manual server port")
    parser.add_argument(
        "--domain_name",
        type=str,
        default="bridge_orig_lerobot",
        help="Domain name passed to POST /predict (default: bridge_orig_lerobot)",
    )
    parser.add_argument("--image_size", type=int, default=256, help="Image size passed to POST /predict")
    parser.add_argument(
        "--num_steps",
        type=int,
        default=30,
        help="Number of denoising steps sent in each POST /predict request",
    )
    parser.add_argument(
        "--action_start",
        type=int,
        default=0,
        help="Start index of action slice from each chunk (default: 0). "
             "Example: --action_start 5 --action_end 10 uses action[5:10].",
    )
    parser.add_argument(
        "--action_end",
        type=int,
        default=None,
        help="End index of action slice from each chunk (default: use all). "
             "Example: --action_start 5 --action_end 10 uses action[5:10].",
    )
    parser.add_argument("--num_episodes", type=int, default=24, help="Number of episodes per task")
    parser.add_argument("--output_dir", type=str, default="logs/", help="Output directory for videos and logs")
    parser.add_argument(
        "--save_rollout_video",
        action="store_true",
        help="Save an MP4 that concatenates all server-predicted rollout frames across the episode",
    )
    parser.add_argument(
        "--no_server_dump",
        action="store_true",
        help="Disable per-request server-side dumps under episode/uva_results",
    )
    parser.add_argument(
        "--no_episode_video",
        action="store_true",
        help="Disable saving the environment rollout MP4 for each episode",
    )
    parser.add_argument(
        "--no_rollout_gif",
        action="store_true",
        help="Disable saving the environment rollout GIF for each episode",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: disable HTTP timeout, print verbose request/response logs and full tracebacks",
    )
    parser.add_argument(
        "--no_overlay",
        action="store_true",
        help="Disable RGB overlay (greenscreen) to see raw simulation rendering",
    )
    parser.add_argument(
        "--action_stats",
        type=str,
        default=None,
        help="Path to action normalization stats JSON "
             "(e.g. action_stats_absolute_rot6d.json from <shard_root>/meta/)",
    )
    parser.add_argument(
        "--action_normalization",
        type=str,
        default=None,
        choices=["quantile", "meanstd"],
        help="Action normalization type used during training (requires --action_stats)",
    )
    parser.add_argument(
        "--action_type",
        type=str,
        default="absolute",
        choices=["absolute", "relative"],
        help="Action type: 'absolute' for 10D [xyz, rot6d, gripper] with absolute pose controller; "
             "'relative' for 7D [Δxyz, Δeuler_rpy, gripper] with delta-pose controller",
    )
    parser.add_argument(
        "--expected_run_name",
        type=str,
        default=None,
        help="If set, verify the server's run_name contains this string before evaluation. "
             "Catches stale-server bugs when using --net host with port reuse.",
    )
    parser.add_argument(
        "--action_offset",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Spatial xyz offset (in robot base frame) added to absolute action predictions. "
             "Use to compensate systematic spatial bias, e.g. --action_offset 0.0 -0.06 0.02",
    )
    return parser.parse_args()


# ======================================================
# === Entry ============================================
# ======================================================

def _parse_checkpoint_dirname(checkpoint_path: str) -> str:
    """Extract a human-readable directory name from the server checkpoint path.

    Expected patterns:
        .../2026-02-05_21-18-23_bridge_orig_lerobot_iter2e4_policy/checkpoints/iter_000020000
        .../some_experiment/checkpoints/iter_000004000

    Returns a string like ``bridge_orig_lerobot_iter2e4_policy_iter000020000``.
    Falls back to the last non-empty path segment if parsing fails.
    """
    parts = checkpoint_path.rstrip("/").split("/")
    # Find iter part (last segment starting with "iter_")
    iter_part = ""
    for p in reversed(parts):
        if p.startswith("iter_"):
            iter_part = p
            break

    # Find experiment name (segment before "checkpoints")
    exp_name = ""
    for i, p in enumerate(parts):
        if p == "checkpoints" and i > 0:
            exp_name = parts[i - 1]
            break

    if exp_name and iter_part:
        return f"{exp_name}_{iter_part}"
    if exp_name:
        return exp_name
    if iter_part:
        return iter_part
    # Fallback: last non-empty segment
    return parts[-1] if parts else "unknown_checkpoint"


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("🚀 [Client] Starting UVA WidowX evaluation client...")

    # 1. Resolve server address
    if args.connection_info is not None:
        host, port = wait_for_connection_info(args.connection_info)
    elif args.server_ip and args.server_port:
        host, port = args.server_ip, args.server_port
        print(f"🔗 Using manual server address: {host}:{port}")
    else:
        print("❌ Must specify either --connection_info or both --server_ip and --server_port.")
        sys.exit(1)

    # 2. Load task configs
    task_configs = load_task_configs(args.config)

    # 3. Connect to server and fetch full server info (once for all tasks)
    print(f"\n🛰️  Connecting to UVA server at {host}:{port} ...")
    # Use a temporary client (first task config) just to check connectivity
    first_task = args.task[0]
    if first_task not in task_configs:
        print(f"❌ Unknown task: {first_task}. Available: {list(task_configs.keys())}")
        sys.exit(1)
    tmp_client = WidowXClient(
        host, port, task_configs[first_task],
        domain_name=args.domain_name,
        image_size=args.image_size,
        num_steps=args.num_steps,
        action_start=args.action_start,
        action_end=args.action_end,
        save_rollout_video=args.save_rollout_video,
        debug=args.debug,
        action_stats_path=args.action_stats,
        action_normalization=args.action_normalization,
        action_type=args.action_type,
        action_offset=args.action_offset,
    )
    try:
        server_info = tmp_client.check_server()
        tmp_client.server_rollout_fps = int(server_info.get("fps", 5) or 5)
        print(f"✅ Server online: run_name={server_info.get('run_name')}, "
              f"checkpoint={server_info.get('checkpoint')}")
    except Exception as e:
        print(f"❌ Cannot reach UVA server at {host}:{port} (GET /info failed: {e})")
        sys.exit(1)

    if args.expected_run_name:
        actual_run_name = server_info.get("run_name", "")
        if args.expected_run_name not in actual_run_name:
            print(f"❌ Server run_name mismatch!")
            print(f"   expected (contains): {args.expected_run_name}")
            print(f"   actual:              {actual_run_name}")
            print(f"   This usually means a stale server from a previous job is still running on port {port}.")
            sys.exit(1)

    # 4. Results go directly into output_dir (caller is responsible for the
    #    directory hierarchy above this point).
    checkpoint_root = args.output_dir
    os.makedirs(checkpoint_root, exist_ok=True)

    # 5. Save params.json with both server and client parameters
    params = {
        "server": {
            "checkpoint": server_info.get("checkpoint", ""),
            "run_name": server_info.get("run_name", ""),
            "guidance": server_info.get("guidance", ""),
            "seed": server_info.get("seed", ""),
            "fps": server_info.get("fps", ""),
            "action_chunk_size": server_info.get("action_chunk_size", ""),
            "max_action_dim": server_info.get("max_action_dim", ""),
            "use_batched_cfg": server_info.get("use_batched_cfg", ""),
        },
        "client": {
            "server_ip": host,
            "server_port": port,
            "domain_name": args.domain_name,
            "image_size": args.image_size,
            "num_steps": args.num_steps,
            "action_start": args.action_start,
            "action_end": args.action_end,
            "num_episodes": args.num_episodes,
            "tasks": args.task,
            "debug": args.debug,
            "save_rollout_video": args.save_rollout_video,
            "save_server_dump_video": args.save_rollout_video,
            "server_dump_enabled": not args.no_server_dump,
            "save_episode_video": not args.no_episode_video,
            "save_rollout_gif": not args.no_rollout_gif,
            "action_stats": args.action_stats,
            "action_normalization": args.action_normalization,
            "action_type": args.action_type,
            "action_offset": args.action_offset,
        },
    }
    params_path = os.path.join(checkpoint_root, "params.json")
    with open(params_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"📋 Saved experiment params → {params_path}")

    # 6. Run evaluation for each requested task
    for task_name in args.task:
        if task_name not in task_configs:
            print(f"❌ Unknown task: {task_name}. Available: {list(task_configs.keys())}")
            sys.exit(1)

        task_cfg = task_configs[task_name]

        # Directory: checkpoint_root / task_name
        run_dir = os.path.join(checkpoint_root, task_name)
        os.makedirs(run_dir, exist_ok=True)

        # Create client and verify server connectivity via GET /info
        client = WidowXClient(
            host,
            port,
            task_cfg,
            domain_name=args.domain_name,
            image_size=args.image_size,
            num_steps=args.num_steps,
            action_start=args.action_start,
            action_end=args.action_end,
            save_rollout_video=args.save_rollout_video,
            debug=args.debug,
            action_stats_path=args.action_stats,
            action_normalization=args.action_normalization,
            action_type=args.action_type,
            action_offset=args.action_offset,
        )
        client.server_rollout_fps = int(server_info.get("fps", 5) or 5)

        print(f"\n🎯 Task: {task_name}")
        print(f"📁 Run dir → {os.path.abspath(run_dir)}")

        success_count = 0
        for proc_id in range(args.num_episodes):
            episode_name = f"episode_{proc_id}"
            episode_dir = os.path.join(run_dir, episode_name)
            uva_results_dir = None if args.no_server_dump else os.path.join(episode_dir, "uva_results")
            print(f"\n--- 🧩 Episode {proc_id}/{args.num_episodes} ({episode_name}) ---")
            try:
                result = evaluate_policy_widowx(
                    client, task_name, task_cfg, episode_dir, proc_id, uva_results_dir,
                    no_overlay=args.no_overlay,
                    save_episode_video=not args.no_episode_video,
                    save_rollout_gif=not args.no_rollout_gif,
                )
                if result and result.get("done"):
                    success_count += 1
            except KeyboardInterrupt:
                print("🛑 Interrupted by user. Exiting gracefully...")
                sys.exit(0)
            except Exception as e:
                print(f"⚠️ Episode {proc_id} failed: {e}")
                continue

        # Write task-level summary
        rate = success_count / args.num_episodes * 100
        summary = {
            "task": task_name,
            "checkpoint": server_info.get("checkpoint", ""),
            "num_episodes": args.num_episodes,
            "success_count": success_count,
            "success_rate": rate,
            "server_params": params["server"],
            "client_params": params["client"],
        }
        summary_path = os.path.join(run_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print("\n" + "=" * 70)
        print(f"🏁 Task '{task_name}' completed!")
        print(f"📊 Success rate: {success_count}/{args.num_episodes} = {rate:.1f}%")
        print(f"🎥 Results: {os.path.abspath(run_dir)}")
        print("=" * 70)

    print("\n✅ All tasks finished!")


if __name__ == "__main__":
    main()
