"""
Primal-Dual Lagrangian DQN & PPO Trainer for Constrained Adaptive Sensing.
Optimizes max_theta min_{lambda>=0} E[R - lambda * (C - epsilon_fnr)].
"""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from tinyml_cmdp_iot.rl.env_vibration import VibrationCMDPEnv


class QNetwork(nn.Module):
    """Compact 2-layer Q-network (6 -> 32 -> 32 -> 2) for Cortex-M4 deployment."""

    def __init__(self, state_dim: int = 6, hidden_dim: int = 32, action_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCritic(nn.Module):
    """Compact Actor-Critic for optional Lagrangian PPO."""

    def __init__(self, state_dim: int = 6, hidden_dim: int = 32, action_dim: int = 2):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.actor(x), self.critic(x).squeeze(-1)


class StratifiedReplayBuffer:
    """Separates nominal and fault/escalated transitions to handle <0.1% imbalance."""

    def __init__(self, capacity: int = 15000):
        self.capacity = capacity
        self.nominal: List[Tuple] = []
        self.fault: List[Tuple] = []
        self.nom_pos = 0
        self.flt_pos = 0

    def push(self, s: np.ndarray, a: int, r: float, c: float, s_next: np.ndarray, done: bool):
        item = (s, a, r, c, s_next, done)
        if c > 0.0 or a == 1:
            cap_f = max(500, self.capacity // 4)
            if len(self.fault) < cap_f:
                self.fault.append(item)
            else:
                self.fault[self.flt_pos] = item
                self.flt_pos = (self.flt_pos + 1) % cap_f
        else:
            if len(self.nominal) < self.capacity:
                self.nominal.append(item)
            else:
                self.nominal[self.nom_pos] = item
                self.nom_pos = (self.nom_pos + 1) % self.capacity

    def sample(self, batch_size: int, current_lambda: float):
        n_f = min(12, len(self.fault))
        batch: List[Tuple] = []
        if n_f > 0:
            idx_f = np.random.choice(len(self.fault), n_f, replace=False)
            batch.extend(self.fault[i] for i in idx_f)
        n_n = batch_size - len(batch)
        if len(self.nominal) > 0:
            idx_n = np.random.choice(len(self.nominal), n_n, replace=(n_n > len(self.nominal)))
            batch.extend(self.nominal[i] for i in idx_n)

        s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
        a = torch.tensor([b[1] for b in batch], dtype=torch.long)
        r_base = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        c = torch.tensor([b[3] for b in batch], dtype=torch.float32)
        r_aug = r_base - current_lambda * c
        s_next = torch.tensor(np.array([b[4] for b in batch]), dtype=torch.float32)
        done = torch.tensor([float(b[5]) for b in batch], dtype=torch.float32)
        return s, a, r_aug, s_next, done

    def __len__(self) -> int:
        return len(self.nominal) + len(self.fault)


class LagrangianDQNAgent:
    """Primal-Dual Double DQN Agent."""

    def __init__(self, cfg: Dict, seed: int = 42):
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed)
        rl_cfg = cfg["rl"]
        cmdp_cfg = cfg["cmdp"]

        self.q_online = QNetwork(cmdp_cfg["state_dim"], rl_cfg["hidden_dim"], cmdp_cfg["action_dim"])
        self.q_target = QNetwork(cmdp_cfg["state_dim"], rl_cfg["hidden_dim"], cmdp_cfg["action_dim"])
        self.q_target.load_state_dict(self.q_online.state_dict())

        self.optimizer = torch.optim.Adam(self.q_online.parameters(), lr=rl_cfg["lr"])
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = StratifiedReplayBuffer(rl_cfg["buffer_capacity"])

        self.gamma = cmdp_cfg["gamma"]
        self.batch_size = rl_cfg["batch_size"]
        self.epsilon = rl_cfg["epsilon_start"]
        self.eps_end = rl_cfg["epsilon_end"]
        self.eps_decay = rl_cfg["epsilon_decay"]
        self.lambda_cost = rl_cfg["initial_lambda"]
        self.eta_lambda = rl_cfg["eta_lambda"]
        self.max_lambda = rl_cfg["max_lambda"]
        self.target_fnr = cmdp_cfg["epsilon_fnr"]

    @torch.no_grad()
    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode and self.rng.rand() < self.epsilon:
            return int(self.rng.randint(0, 2))
        st = torch.from_numpy(state).float().unsqueeze(0)
        return int(torch.argmax(self.q_online(st), dim=1).item())

    def update_primal(self) -> float:
        if len(self.buffer) < self.batch_size:
            return 0.0
        s, a, r_aug, s_next, done = self.buffer.sample(self.batch_size, self.lambda_cost)
        q_curr = self.q_online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best_a = torch.argmax(self.q_online(s_next), dim=1, keepdim=True)
            q_next = self.q_target(s_next).gather(1, best_a).squeeze(1)
            target = r_aug + self.gamma * (1.0 - done) * q_next

        loss = self.loss_fn(q_curr, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_online.parameters(), 5.0)
        self.optimizer.step()
        return float(loss.item())

    def update_dual(self, fnr: float) -> float:
        self.lambda_cost = float(
            np.clip(self.lambda_cost + self.eta_lambda * (fnr - self.target_fnr), 0.0, self.max_lambda)
        )
        return self.lambda_cost

    def end_episode(self, ep: int, target_freq: int):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)
        if (ep + 1) % target_freq == 0:
            self.q_target.load_state_dict(self.q_online.state_dict())


def train_lagrangian_agent(env: VibrationCMDPEnv, cfg: Dict, seed: int = 42, verbose: bool = True) -> LagrangianDQNAgent:
    """Trains a Primal-Dual Double DQN agent on the VibrationCMDPEnv."""
    rl_cfg = cfg["rl"]
    agent = LagrangianDQNAgent(cfg, seed=seed)
    episodes = rl_cfg["episodes"]
    ep_len = min(rl_cfg["episode_length"], env.N)
    rng = np.random.RandomState(seed)

    for ep in range(episodes):
        start_idx = int(rng.randint(0, max(1, env.N - ep_len + 1)))
        obs, _ = env.reset(options={"start_idx": start_idx})

        faults, fn_count = 0, 0
        e_total = 0.0

        for _ in range(ep_len):
            act = agent.select_action(obs, eval_mode=False)
            next_obs, reward, terminated, truncated, info = env.step(act)
            done = terminated or truncated

            agent.buffer.push(obs, act, reward, info["cost"], next_obs, done)
            agent.update_primal()

            e_total += info["energy_mj"]
            if info["label"] == 1:
                faults += 1
                if info["false_negative"]:
                    fn_count += 1
            obs = next_obs
            if done:
                break

        fnr = (fn_count / faults) if faults > 0 else 0.0
        lam = agent.update_dual(fnr)
        agent.end_episode(ep, rl_cfg["target_update_freq"])

        if verbose and ((ep + 1) % 5 == 0 or ep == episodes - 1):
            e_max = env.e_cfg["tier2_total_mj"] * ep_len
            sav = (1.0 - e_total / e_max) * 100.0
            print(f"[RL Seed {seed}] Ep {ep+1:2d}/{episodes} | Lambda: {lam:6.2f} | Eps: {agent.epsilon:.3f} | FNR: {fnr*100:5.1f}% | Energy Sav: {sav:5.1f}%")

    return agent
