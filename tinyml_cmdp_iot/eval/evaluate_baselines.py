"""
Evaluates 4 baselines + Primal-Dual CMDP RL across 5 random seeds on held-out
file-split CWRU evaluation streams. Exports INT8 C-arrays and saves JSON metrics.
"""

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from tinyml_cmdp_iot.data.preprocess_cwru import run_preprocessing
from tinyml_cmdp_iot.models.export_tflite import export_c_header
from tinyml_cmdp_iot.models.tier1_ae import compute_ae_errors, train_tier1_ae
from tinyml_cmdp_iot.models.tier2_cnn import predict_fault_probs, train_tier2_cnn
from tinyml_cmdp_iot.rl.env_vibration import VibrationCMDPEnv
from tinyml_cmdp_iot.rl.train_lagrangian import train_lagrangian_agent


def rollout_policy(env: VibrationCMDPEnv, policy_fn: Callable[[np.ndarray, int], int]) -> Dict[str, float]:
    obs, _ = env.reset(options={"start_idx": 0})
    energies, fn_list, fa_list, switches = [], [], [], []
    fault_total, healthy_total = 0, 0

    for step in range(env.N):
        act = policy_fn(obs, step)
        obs, _, terminated, truncated, info = env.step(act)
        energies.append(info["energy_mj"])
        fn_list.append(int(info["false_negative"]))
        fa_list.append(int(info["false_alarm"]))
        switches.append(int(info["switched"]))
        if info["label"] == 1:
            fault_total += 1
        else:
            healthy_total += 1
        if terminated or truncated:
            break

    total_e_mj = float(np.sum(energies))
    e_max_mj = float(env.e_cfg["tier2_total_mj"] * len(energies))
    energy_savings_pct = (1.0 - total_e_mj / e_max_mj) * 100.0
    avg_power_mw = (total_e_mj * 1e-3) / (len(energies) * env.hw_cfg["window"]["duration_sec"]) * 1000.0
    fnr_pct = (sum(fn_list) / max(1, fault_total)) * 100.0
    far_pct = (sum(fa_list) / max(1, healthy_total)) * 100.0

    windows_per_day = 86400.0 / env.hw_cfg["window"]["duration_sec"]
    joules_per_day = (total_e_mj / len(energies)) * 1e-3 * windows_per_day
    batt_years = (env.hw_cfg["battery"]["total_energy_joules"] / max(1e-6, joules_per_day)) / 365.25

    return {
        "energy_savings_pct": float(energy_savings_pct),
        "avg_power_mw": float(avg_power_mw),
        "fnr_pct": float(fnr_pct),
        "far_pct": float(far_pct),
        "switches": int(sum(switches)),
        "battery_life_years": float(batt_years),
    }


def evaluate_all() -> Dict:
    cfg_dir = PKG_ROOT / "configs"
    with open(cfg_dir / "hardware_power.yaml", "r") as f:
        hw_cfg = yaml.safe_load(f)
    with open(cfg_dir / "cmdp_config.yaml", "r") as f:
        cmdp_cfg = yaml.safe_load(f)

    proc_dir = PKG_ROOT / "data" / "processed"
    if not (proc_dir / "train_stream.npz").exists() or not (proc_dir / "eval_stream.npz").exists():
        run_preprocessing(proc_dir, cfg_dir / "cmdp_config.yaml")

    train_data = np.load(proc_dir / "train_stream.npz")
    eval_data = np.load(proc_dir / "eval_stream.npz")

    # Pre-train Tier-1 AE & Tier-2 CNN on train split
    m_cfg = cmdp_cfg["models"]
    tr_labels = train_data["labels"]
    ae_model = train_tier1_ae(
        train_data["tier1"][tr_labels == 0],
        input_dim=m_cfg["tier1_ae"]["input_dim"],
        hidden_dim=m_cfg["tier1_ae"]["hidden_dim"],
        latent_dim=m_cfg["tier1_ae"]["latent_dim"],
        epochs=m_cfg["tier1_ae"]["epochs"],
        batch_size=m_cfg["tier1_ae"]["batch_size"],
        lr=m_cfg["tier1_ae"]["lr"],
    )
    cnn_model = train_tier2_cnn(
        train_data["tier2"],
        tr_labels,
        epochs=m_cfg["tier2_cnn"]["epochs"],
        batch_size=m_cfg["tier2_cnn"]["batch_size"],
        lr=m_cfg["tier2_cnn"]["lr"],
        fault_weight=m_cfg["tier2_cnn"]["fault_class_weight"],
    )

    tr_ae_err = compute_ae_errors(ae_model, train_data["tier1"])
    tr_cnn_p = predict_fault_probs(cnn_model, train_data["tier2"])
    ev_ae_err = compute_ae_errors(ae_model, eval_data["tier1"])
    ev_cnn_p = predict_fault_probs(cnn_model, eval_data["tier2"])

    train_env = VibrationCMDPEnv(train_data["tkeo"], tr_ae_err, tr_cnn_p, tr_labels, hw_cfg, cmdp_cfg)
    eval_env = VibrationCMDPEnv(
        eval_data["tkeo"], ev_ae_err, ev_cnn_p, eval_data["labels"], hw_cfg, cmdp_cfg, normalizer=train_env.normalizer
    )

    # Export INT8 C-arrays
    res_dir = PKG_ROOT / "eval" / "results"
    hdr_dir = res_dir / "c_headers"
    ae_mem = export_c_header(ae_model, "tier1_ae", hdr_dir / "tier1_ae_weights.h")
    cnn_mem = export_c_header(cnn_model, "tier2_cnn", hdr_dir / "tier2_cnn_weights.h")

    seeds: List[int] = cmdp_cfg["evaluation"]["seeds"]
    dc_int = cmdp_cfg["evaluation"]["duty_cycle_interval"]
    k_th = cmdp_cfg["evaluation"]["heuristic_kurtosis_thresh"]
    ae_th = cmdp_cfg["evaluation"]["heuristic_ae_thresh"]

    policy_runs: Dict[str, List[Dict[str, float]]] = {
        "Static 4kHz (Always-On)": [],
        "Static 100Hz (Always-Low)": [],
        f"Periodic Duty-Cycle (1/{dc_int})": [],
        "Heuristic Threshold": [],
        "CMDP Primal-Dual RL": [],
    }

    last_agent = None
    for seed in seeds:
        print(f"\n--- Running Seed {seed} ---")
        agent = train_lagrangian_agent(train_env, cmdp_cfg, seed=seed, verbose=True)
        last_agent = agent

        policy_runs["Static 4kHz (Always-On)"].append(rollout_policy(eval_env, lambda s, t: 1))
        policy_runs["Static 100Hz (Always-Low)"].append(rollout_policy(eval_env, lambda s, t: 0))
        policy_runs[f"Periodic Duty-Cycle (1/{dc_int})"].append(
            rollout_policy(eval_env, lambda s, t, d=dc_int: 1 if (t % d == 0) else 0)
        )
        policy_runs["Heuristic Threshold"].append(
            rollout_policy(eval_env, lambda s, t: 1 if (s[2] > k_th or s[4] > ae_th) else 0)
        )
        policy_runs["CMDP Primal-Dual RL"].append(
            rollout_policy(eval_env, lambda s, t, ag=agent: ag.select_action(s, eval_mode=True))
        )

    rl_mem = export_c_header(last_agent.q_online, "cmdp_dqn", hdr_dir / "cmdp_dqn_weights.h") if last_agent else {}

    summary: Dict[str, Dict] = {}
    print("\n" + "=" * 95)
    print(f"{'Policy (5-Seed Mean +/- Std)':<32} | {'Power (mW)':<14} | {'Energy Sav %':<15} | {'FNR %':<14} | {'Batt (Yrs)':<10}")
    print("-" * 95)
    for name, runs in policy_runs.items():
        agg = {}
        for k in runs[0]:
            vals = [r[k] for r in runs]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        summary[name] = agg
        print(
            f"{name:<32} | "
            f"{agg['avg_power_mw_mean']:5.2f} +/- {agg['avg_power_mw_std']:4.2f} | "
            f"{agg['energy_savings_pct_mean']:5.1f} +/- {agg['energy_savings_pct_std']:4.1f}   | "
            f"{agg['fnr_pct_mean']:5.2f} +/- {agg['fnr_pct_std']:4.2f} | "
            f"{agg['battery_life_years_mean']:5.2f}"
        )
    print("=" * 95)

    out_payload = {
        "seeds": seeds,
        "summary": summary,
        "raw_runs": policy_runs,
        "int8_flash_footprint": {"tier1_ae": ae_mem, "tier2_cnn": cnn_mem, "cmdp_dqn": rl_mem},
    }
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = res_dir / "benchmark_5seeds.json"
    with open(out_json, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"[evaluate_baselines] Saved 5-seed benchmark results to {out_json}")
    return out_payload


if __name__ == "__main__":
    evaluate_all()
