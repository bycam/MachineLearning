"""
Multi-agent training loop.

All agents learn simultaneously in wards drawn from the MIT-BIH TRAINING
patients (the validation patients are used to pick the checkpoint; test
patients and the INCART hospital are never seen in training). Exploration
(epsilon-greedy) decays linearly from 1 to 0.05 over the first half of
training for detectors and coordinator, and from 1 to 0.1 for the learner.
Every `eval_every` episodes the greedy system is evaluated on validation wards;
the checkpoint with the best validation reward is kept.

Outputs: runs/<name>/history.csv (training and validation metrics per episode),
         runs/<name>/config.json, checkpoints/<name>.npz

Usage (from final_project/):
  python src/train.py --experiment main --seeds 42 43 44
  python src/train.py --experiment all            # main + ablations + scalability + robustness
  python src/train.py --experiment main --episodes 5 --smoke
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from environment.ward import Hospital, WardEnv, load_gan
from system import DEFAULT, MultiAgentSystem

FP_DIR = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FP_DATA", FP_DIR / "data"))
RUNS, CKPT = FP_DIR / "runs", FP_DIR / "checkpoints"

# Every experiment = changes with respect to DEFAULT (system.py). Learned systems only;
# rule-based baselines need no training and are evaluated in evaluate.py.
EXPERIMENTS = {
    "main": {},
    # ablations (remove one component)
    "abl_rule_coordinator": {"coordinator": "or"},
    "abl_heuristic_detectors": {"detectors": "heuristic"},
    "abl_linear_q": {"hidden": ()},
    "abl_no_cnn_sensor": {"sensors": ("rhythm", "novelty")},
    "abl_no_vae_latent": {"use_mu": False},
    "abl_no_gan": {"gan": False, "gan_rate": 0.0},
    "abl_no_learner": {"learner": False},
    "abl_individual_reward": {"reward": "individual"},
    # scalability
    "scale_K4": {"K": 4, "B": 1},
    "scale_K16": {"K": 16, "B": 4},
    "scale_K16_B2": {"K": 16, "B": 2},
    # robustness: a compromised novelty sensor that spams alerts during training
    "robust_spam_train": {"adversary": {"kind": "spam", "sensor": "novelty", "rate": 0.3}},
}
GROUPS = {"all": list(EXPERIMENTS), "ablations": [e for e in EXPERIMENTS if e.startswith("abl_")],
          "scalability": [e for e in EXPERIMENTS if e.startswith("scale_")]}


def load_data(prefix="obs"):
    train = Hospital(DATA / f"{prefix}_mitbih.npz", "train", "MIT-BIH train")
    val = Hospital(DATA / f"{prefix}_mitbih.npz", "val", "MIT-BIH validation")
    gan = load_gan(DATA / f"{prefix}_gan.npz")
    return train, val, gan


def evaluate_val(system, val, n=3, T=600):
    rows = []
    for k in range(n):
        env = WardEnv(val, system.cfg["K"], T, seed=5000 + k)
        m, _ = system.run_episode(env, train=False)
        rows.append(m)
    return pd.DataFrame(rows).mean(numeric_only=True)


def train_one(name, cfg, data, eval_every=10, verbose=True):
    train_h, val_h, gan = data
    cfg = {**DEFAULT, **cfg}
    system = MultiAgentSystem(cfg, train_h, gan if cfg["gan"] else None)
    env = WardEnv(train_h, cfg["K"], cfg["T"], seed=cfg["seed"], shift_prob=cfg["shift_prob"],
                  gan=gan if cfg["gan"] else None, gan_rate=cfg["gan_rate"])
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    hist, best = [], -np.inf
    E = cfg["episodes"]
    t0 = time.time()
    for ep in range(1, E + 1):
        frac = min(1.0, (ep - 1) / max(1, cfg["eps_frac"] * E))
        eps, l_eps = 1.0 - 0.95 * frac, 1.0 - 0.9 * frac
        m, _ = system.run_episode(env, train=True, eps=eps, learner_eps=l_eps)
        row = {"episode": ep, "epsilon": eps, **{f"train {k}": v for k, v in m.items()}}
        if ep % eval_every == 0 or ep == E:
            v = evaluate_val(system, val_h)
            row |= {f"val {k}": v[k] for k in v.index}
            if v["reward per beat"] > best:
                best = v["reward per beat"]
                system.save(CKPT / f"{name}.npz")
                row["saved"] = 1
            if verbose:
                print(f"  [{name}] ep {ep:3d}/{E} eps {eps:.2f} | train reward/beat {m['reward per beat']:+.3f} "
                      f"Se {m['sensitivity']:.2f} PPV {m['PPV']:.2f} | val reward/beat {v['reward per beat']:+.3f} "
                      f"Se {v['sensitivity']:.2f} PPV {v['PPV']:.2f} FA/h {v['false escalations / patient-hour']:.0f}"
                      f" | {time.time() - t0:.0f}s", flush=True)
        hist.append(row)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="main", help="experiment name or group: " + ", ".join(GROUPS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--data", default="obs", help="prefix of the observation files in data/")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    CKPT.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    names = GROUPS.get(args.experiment, [args.experiment])
    for name in names:
        seeds = args.seeds if name == "main" else args.seeds[:1]
        for seed in seeds:
            cfg = {**EXPERIMENTS[name], "seed": seed}
            if args.episodes:
                cfg["episodes"] = args.episodes
            if args.smoke:
                cfg |= {"episodes": 2, "T": 200}
            run = f"{name}_s{seed}" + ("_smoke" if args.smoke else "")
            print(f"Training {run}: {EXPERIMENTS[name] or 'default configuration'}", flush=True)
            best = train_one(run, cfg, data, eval_every=1 if args.smoke else 10)
            print(f"  -> best validation reward per beat {best:+.4f}; checkpoint checkpoints/{run}.npz")


if __name__ == "__main__":
    main()
