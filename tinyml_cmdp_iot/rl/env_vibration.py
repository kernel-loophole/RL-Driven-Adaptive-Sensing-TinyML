"""
Gymnasium CMDP Environment with Dual Energy Model (STM32L4 + IIS3DWB).
Follows Gymnasium v0.29+ API: reset() -> (obs, info), step() -> (obs, reward, terminated, truncated, info).
Safety constraint cost is returned in info["cost"].
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class _Space:
        pass

    class _Box(_Space):
        def __init__(self, low, high, shape, dtype=np.float32):
            self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

    class _Discrete(_Space):
        def __init__(self, n: int):
            self.n = n

    class _Env:
        metadata = {"render_modes": []}

    class _Spaces:
        Box = _Box
        Discrete = _Discrete

    class _GymShim:
        Env = _Env

    gym = _GymShim()  # type: ignore
    spaces = _Spaces()  # type: ignore


class FeatureNormalizer:
    """Z-score normalizer fitted on healthy nominal windows."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "FeatureNormalizer":
        self.mean = np.mean(x, axis=0)
        self.std = np.std(x, axis=0) + self.eps
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return x
        return ((x - self.mean) / self.std).astype(np.float32)


class VibrationCMDPEnv(gym.Env):
    """
    Hardware-Coupled Constrained MDP for Adaptive Edge Sensing.
    State (6-D): [tkeo_mean, tkeo_var, tkeo_kurt, tkeo_crest, ae_mse, prev_action]
    Action (Discrete 2): 0 = Tier 1 (100 Hz + AE), 1 = Tier 2 (4,000 Hz + 1D-CNN)
    """

    def __init__(
        self,
        tkeo_features: np.ndarray,
        ae_errors: np.ndarray,
        cnn_probs: np.ndarray,
        labels: np.ndarray,
        hw_cfg: Optional[Dict] = None,
        cmdp_cfg: Optional[Dict] = None,
        normalizer: Optional[FeatureNormalizer] = None,
        max_steps: Optional[int] = None,
    ):
        super().__init__()
        cfg_dir = Path(__file__).resolve().parents[1] / "configs"
        if hw_cfg is None:
            with open(cfg_dir / "hardware_power.yaml", "r") as f:
                hw_cfg = yaml.safe_load(f)
        if cmdp_cfg is None:
            with open(cfg_dir / "cmdp_config.yaml", "r") as f:
                cmdp_cfg = yaml.safe_load(f)

        self.hw_cfg = hw_cfg
        self.cmdp_cfg = cmdp_cfg
        self.e_cfg = hw_cfg["energy_per_window_mj"]

        self.N = len(labels)
        self.max_steps = max_steps or self.N
        self.labels = labels.astype(np.int64)
        self.ae_errors = ae_errors.astype(np.float32)
        self.cnn_probs = cnn_probs.astype(np.float32)

        raw_cont = np.column_stack([tkeo_features, ae_errors]).astype(np.float32)
        if normalizer is None:
            normalizer = FeatureNormalizer()
            healthy_mask = self.labels == 0
            normalizer.fit(raw_cont[healthy_mask] if healthy_mask.any() else raw_cont)
        self.normalizer = normalizer
        self.norm_cont = self.normalizer.transform(raw_cont)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

        self.idx = 0
        self.prev_action = 0
        self.steps = 0

    def _obs(self) -> np.ndarray:
        return np.append(self.norm_cont[self.idx], float(self.prev_action)).astype(np.float32)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        start_idx = 0
        if options and "start_idx" in options:
            start_idx = int(options["start_idx"]) % self.N
        elif seed is not None:
            rng = np.random.RandomState(seed)
            start_idx = int(rng.randint(0, max(1, self.N - self.max_steps + 1)))

        self.idx = start_idx
        self.prev_action = 0
        self.steps = 0
        return self._obs(), {"start_idx": start_idx}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = int(action)
        label = int(self.labels[self.idx])

        e_base = self.e_cfg["tier1_total_mj"] if action == 0 else self.e_cfg["tier2_total_mj"]
        switched = action != self.prev_action
        e_trans = 0.0
        if switched:
            e_trans = self.e_cfg["transition_0_to_1_mj"] if action == 1 else self.e_cfg["transition_1_to_0_mj"]
        e_total = float(e_base + e_trans)

        e_max = float(self.e_cfg["tier2_total_mj"])
        w_e = float(self.cmdp_cfg["cmdp"]["weight_energy"])
        w_h = float(self.cmdp_cfg["cmdp"]["hysteresis_penalty"])

        reward = float(w_e * max(0.0, (e_max - e_total) / e_max) - (w_h if switched else 0.0))

        # Safety constraint: False Negative if fault occurs while in Tier 1 (action 0)
        is_fn = label == 1 and action == 0
        is_fa = label == 0 and action == 1
        cost = 1.0 if is_fn else 0.0

        info = {
            "window_idx": self.idx,
            "action": action,
            "label": label,
            "energy_mj": e_total,
            "switched": switched,
            "false_negative": is_fn,
            "false_alarm": is_fa,
            "cost": cost,
            "cnn_prob": float(self.cnn_probs[self.idx]),
        }

        self.prev_action = action
        self.idx = (self.idx + 1) % self.N
        self.steps += 1
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, False, truncated, info
