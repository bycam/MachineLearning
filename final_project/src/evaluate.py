"""
Comprehensive evaluation of the trained multi-agent systems and baselines.

Held-out scenarios (never used in training):
  mitbih_test       new patients, same hospital
  incart_test       new patients AND new hospital (real distribution shift, Workshop 6)
  mitbih_shift      new patients + simulated device shift from the start of the episode
  gan_edge          new patients + 5% of normal beats replaced by W5 GAN synthetic anomalies
  spam / liar / dead  the novelty sensor is compromised (random alerts / inverted / silent)
Systems: the learned system (3 seeds), ablations, scalability variants, the
W1 rule-based baselines (OR, majority) and a centralized random forest.

Analyses: learning curves, strategy evolution and emergent behaviour indices
(specialization, free-riding, coordinator trust, learner policy), mutual
adaptation to a compromised agent, game-theoretic analysis of the alert game
(Nash equilibria, social optimum, price of anarchy, Pareto front).

Outputs: reports/*.csv and reports/*.png
Usage (from final_project/):  python src/evaluate.py [--episodes 6]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents import RandomForestCoordinator
from environment.ward import CLASS_WEIGHT, Hospital, WardEnv, load_gan
from system import DEFAULT, SENSORS, MultiAgentSystem
from train import CKPT, DATA, RUNS

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SCENARIOS = {
    "mitbih_test": dict(hospital="mitbih_test"),
    "incart_test": dict(hospital="incart_test"),
    "mitbih_shift": dict(hospital="mitbih_test", shift_prob=1.0),
    "gan_edge": dict(hospital="mitbih_test", gan_rate=0.05),
    "spam": dict(hospital="mitbih_test", adversary={"kind": "spam", "sensor": "novelty", "rate": 0.3}),
    "liar": dict(hospital="mitbih_test", adversary={"kind": "liar", "sensor": "novelty"}),
    "dead": dict(hospital="mitbih_test", adversary={"kind": "dead", "sensor": "morph"}),
}
KEY = ["reward per beat", "sensitivity", "PPV", "false escalations / patient-hour", "escalated S (%)",
       "escalated V (%)", "escalated F (%)", "escalated G (%)", "mean fatigue"]
COLORS = {"morph": "#d62728", "rhythm": "#1f77b4", "novelty": "#e0a800"}
LABEL = {"morph": "morphology (W2 CNN + W4 latent)", "rhythm": "rhythm (RR, W6)", "novelty": "novelty (W4 VAE)"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load_all():
    H = {"train": Hospital(DATA / "obs_mitbih.npz", "train"), "val": Hospital(DATA / "obs_mitbih.npz", "val"),
         "mitbih_test": Hospital(DATA / "obs_mitbih.npz", "test"),
         "incart_test": Hospital(DATA / "obs_incart.npz", "test")}
    return H, load_gan(DATA / "obs_gan.npz")


def build_system(name, H, gan):
    cfg = json.loads((RUNS / name / "config.json").read_text())
    cfg["hidden"] = tuple(cfg["hidden"])
    cfg["sensors"] = tuple(cfg["sensors"])
    s = MultiAgentSystem(cfg, H["train"], gan if cfg["gan"] else None)
    s.ckpt_path = CKPT / f"{name}.npz"
    s.load(s.ckpt_path)
    return s


def evaluate(system, H, gan, scenario, episodes, learner=True):
    sc = SCENARIOS[scenario]
    rows = []
    saved = system.learner
    if not learner:
        system.learner = None
    ckpt = getattr(system, "ckpt_path", None)
    for k in range(episodes):
        if ckpt is not None:                     # test-time adaptation must not leak between episodes
            system.load(ckpt)
        env = WardEnv(H[sc["hospital"]], system.cfg["K"], 1000, seed=9000 + k, shift_prob=sc.get("shift_prob", 0.0),
                      gan=gan, gan_rate=sc.get("gan_rate", 0.0))
        m, _ = system.run_episode(env, train=False, adversary=sc.get("adversary"))
        rows.append(m)
    system.learner = saved
    return pd.DataFrame(rows)


def summarize(df, system_name, scenario):
    out = {"system": system_name, "scenario": scenario}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            out[c] = df[c].mean()
            out[c + " sd"] = df[c].std()
    return out


# ------------------------------------------------------------------ game theory
def game_theory(H):
    """Two-detector alert game on the validation beats (no budget, OR coordinator)."""
    h = H["val"]
    p = 1 / (1 + np.exp(-h.morph[:, 0]))
    prem = h.rhythm[:, 0]
    y = h.label.astype(bool)
    w = np.array([CLASS_WEIGHT[c] for c in h.cls])
    t_m = [0.999, 0.99, 0.95, 0.784, 0.5, 0.2]                 # morphology thresholds (strict -> lax)
    t_r = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95]                     # prematurity thresholds (strict -> lax)
    c_fp, c_fn = DEFAULT["c_fp"], DEFAULT["c_fn"]
    n = len(y)
    team = np.zeros((6, 6))
    share = np.zeros((6, 6, 2))
    se = np.zeros((6, 6))
    fa = np.zeros((6, 6))
    for i, tm in enumerate(t_m):
        am = p >= tm
        for j, tr in enumerate(t_r):
            ar = prem < tr
            esc = am | ar
            team[i, j] = ((esc & y) * w - (esc & ~y) * c_fp - (~esc & y) * c_fn * w).sum() / n
            nalert = am.astype(int) + ar.astype(int)
            for k, a in enumerate([am, ar]):
                credit = np.where(a & y, w / np.maximum(nalert, 1), 0.0)      # detections credited in shares
                share[i, j, k] = (credit - (a & ~y) * c_fp - (~esc & y) * c_fn * w / 2).sum() / n
            se[i, j] = (esc & y).sum() / y.sum()
            fa[i, j] = (esc & ~y).sum() / h.rr.sum() * 3600
    # pure Nash equilibria of the credit-sharing game
    nash = [(i, j) for i in range(6) for j in range(6)
            if share[i, j, 0] >= share[:, j, 0].max() - 1e-12 and share[i, j, 1] >= share[i, :, 1].max() - 1e-12]
    opt = np.unravel_index(team.argmax(), team.shape)
    rows = [{"equilibrium": "social optimum (team reward)", "morph threshold": t_m[opt[0]],
             "prematurity threshold": t_r[opt[1]], "team payoff": team[opt], "sensitivity": se[opt],
             "false alarms / patient-hour": fa[opt]}]
    for i, j in nash:
        rows.append({"equilibrium": "Nash (credit sharing)", "morph threshold": t_m[i], "prematurity threshold": t_r[j],
                     "team payoff": team[i, j], "sensitivity": se[i, j], "false alarms / patient-hour": fa[i, j]})
    gt = pd.DataFrame(rows)
    worst_nash = min(team[i, j] for i, j in nash) if nash else np.nan
    gt["price of anarchy (opt - worst Nash)"] = team[opt] - worst_nash
    gt.to_csv(REPORTS / "game_theory.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    im = axes[0].imshow(team, cmap="RdYlGn")
    for i in range(6):
        for j in range(6):
            mark = "*" if (i, j) == tuple(opt) else ("N" if (i, j) in nash else "")
            axes[0].text(j, i, f"{team[i, j]:.3f}{mark}", ha="center", va="center", fontsize=7)
    axes[0].set_xticks(range(6), t_r)
    axes[0].set_yticks(range(6), t_m)
    axes[0].set_xlabel("rhythm detector: alert if prematurity <")
    axes[0].set_ylabel("morphology detector: alert if P >=")
    axes[0].set_title("Team payoff per beat (*: social optimum, N: Nash of credit-sharing game)", fontsize=9)
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    for k, (ax, nm) in enumerate(zip(axes[1:], ["morphology", "rhythm"])):
        im = ax.imshow(share[:, :, k], cmap="RdYlGn")
        best = share[:, :, k].argmax(0) if k == 0 else share[:, :, k].argmax(1)
        for i in range(6):
            for j in range(6):
                br = (k == 0 and best[j] == i) or (k == 1 and best[i] == j)
                ax.text(j, i, f"{share[i, j, k]:.3f}{'^' if br else ''}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(6), t_r)
        ax.set_yticks(range(6), t_m)
        ax.set_xlabel("rhythm threshold")
        ax.set_title(f"{nm} detector payoff, credit sharing (^: best response)", fontsize=9)
    fig.tight_layout()
    fig.savefig(REPORTS / "game_theory.png", dpi=170)
    plt.close(fig)
    return gt, (se, fa, team, t_m, t_r)


# ------------------------------------------------------------------ figures
def learning_curves(seeds):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    for s in seeds:
        h = pd.read_csv(RUNS / f"main_s{s}" / "history.csv")
        sm = h["train reward per beat"].rolling(5, min_periods=1).mean()
        axes[0].plot(h.episode, sm, label=f"seed {s}")
        v = h.dropna(subset=["val reward per beat"])
        axes[1].plot(v.episode, v["val reward per beat"], "o-", ms=3, label=f"seed {s}")
        axes[2].plot(v.episode, v["val sensitivity"], "o-", ms=3, color=f"C{seeds.index(s)}")
        axes[2].plot(v.episode, v["val PPV"], "s--", ms=3, color=f"C{seeds.index(s)}", alpha=0.7)
        axes[3].plot(v.episode, v["val false escalations / patient-hour"], "o-", ms=3)
    axes[0].set_title("Training reward per beat (5-episode mean)")
    axes[1].set_title("Validation reward per beat (greedy)")
    axes[2].set_title("Validation sensitivity (o) and PPV (s)")
    axes[3].set_title("Validation false escalations / patient-hour")
    for a in axes:
        a.set_xlabel("episode")
        a.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "learning_curves.png", dpi=170)
    plt.close(fig)


def strategy_evolution(seeds):
    hs = [pd.read_csv(RUNS / f"main_s{s}" / "history.csv") for s in seeds]
    fig, axes = plt.subplots(2, 3, figsize=(17, 7.4))
    for k, s in enumerate(SENSORS):
        ax = axes[0, k]
        for c, ls in [("N", ":"), ("S", "--"), ("V", "-"), ("G", "-.")]:
            col = f"train {s} alerts {c} (%)"
            v = np.mean([h[col].rolling(5, min_periods=1).mean() for h in hs], 0)
            ax.plot(hs[0].episode, v, ls, color=COLORS[s], label=f"{c} beats")
        ax.set_title(f"{LABEL[s]}: alert rate by beat class", fontsize=9)
        ax.set_ylabel("% of beats alerted")
        ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 0]
    pats = {1: "morph only", 2: "rhythm only", 4: "novelty only", 3: "morph + rhythm", 5: "morph + novelty",
            7: "all three"}
    for k, nm in pats.items():
        v = np.mean([h[f"train pattern{k} escalated (%)"].rolling(5, min_periods=1).mean() for h in hs], 0)
        ax.plot(hs[0].episode, v, label=nm)
    ax.set_title("Coordinator: % escalated given the alert pattern (trust)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 1]
    for s in SENSORS:
        a = np.mean([h[f"train {s} alert rate on abnormal | others alert (%)"].rolling(5, min_periods=1).mean()
                     for h in hs], 0)
        b = np.mean([h[f"train {s} alert rate on abnormal | others silent (%)"].rolling(5, min_periods=1).mean()
                     for h in hs], 0)
        ax.plot(hs[0].episode, a, color=COLORS[s], label=f"{s}: others alert")
        ax.plot(hs[0].episode, b, "--", color=COLORS[s], label=f"{s}: others silent")
    ax.set_title("Free-riding: alert rate on abnormal beats given the other detectors", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 2]
    for a in ["none", "recalibrate", "labels", "gan"]:
        col = f"train learner {a}"
        if col in hs[0]:
            v = np.mean([h[col].rolling(10, min_periods=1).mean() for h in hs], 0)
            ax.plot(hs[0].episode, v, label=a)
    ax.set_title("Learner: maintenance actions per episode", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for a in axes.flat:
        a.set_xlabel("episode")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "strategy_evolution.png", dpi=170)
    plt.close(fig)


def mutual_adaptation(H, gan, name, episodes=20):
    """Online: the trained system keeps learning while its novelty sensor starts spamming alerts."""
    system = build_system(name, H, gan)
    env = WardEnv(H["train"], system.cfg["K"], 600, seed=777)
    adv = {"kind": "spam", "sensor": "novelty", "rate": 0.3}
    rows = []
    for ep in range(1, episodes + 1):
        m, _ = system.run_episode(env, train=True, eps=0.05, learner_eps=0.1, adversary=adv)
        rows.append({"episode": ep, "reward per beat": m["reward per beat"], "PPV": m["PPV"],
                     "sensitivity": m["sensitivity"], "novelty-only escalated (%)": m["pattern4 escalated (%)"],
                     "morph-only escalated (%)": m["pattern1 escalated (%)"],
                     "false escalations / patient-hour": m["false escalations / patient-hour"]})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "mutual_adaptation.csv", index=False)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()
    REPORTS.mkdir(exist_ok=True)
    H, gan = load_all()
    E = args.episodes
    results = []

    # ---- baselines (no training)
    rf = RandomForestCoordinator(H["train"], n_estimators=100)
    rf.rf.n_jobs = 1
    baselines = {"W1 rules: any alert (OR)": {"detectors": "heuristic", "coordinator": "or", "learner": False},
                 "W1 rules: majority vote": {"detectors": "heuristic", "coordinator": "majority", "learner": False},
                 "W1 centralized random forest": {"detectors": "heuristic", "coordinator": "rf", "learner": False,
                                                  "rf_model": rf}}
    for name, cfg in baselines.items():
        s = MultiAgentSystem({**cfg, "seed": 0}, H["train"], None)
        for sc in SCENARIOS:
            results.append(summarize(evaluate(s, H, gan, sc, E), name, sc))
        print(f"evaluated {name}", flush=True)

    # ---- learned systems
    learned = sorted(d.name for d in RUNS.iterdir() if (CKPT / f"{d.name}.npz").exists() and "smoke" not in d.name)
    for name in learned:
        s = build_system(name, H, gan)
        scs = SCENARIOS if name.startswith(("main", "robust")) else ["mitbih_test", "incart_test"]
        for sc in scs:
            results.append(summarize(evaluate(s, H, gan, sc, E), name, sc))
        if name.startswith("main"):
            for sc in ["incart_test", "mitbih_shift"]:
                results.append(summarize(evaluate(s, H, gan, sc, E, learner=False), name + " (learner off)", sc))
        print(f"evaluated {name}", flush=True)
    res = pd.DataFrame(results)
    res.to_csv(REPORTS / "evaluation_all.csv", index=False)

    # ---- compact tables
    def group(name):
        return "main (3 seeds)" if name.startswith("main_s") and "learner off" not in name else (
            "main, learner off (3 seeds)" if name.startswith("main_s") else name)
    res["group"] = res["system"].map(lambda n: group(n.rsplit("_s", 1)[0] + "_s" if False else n))
    res["group"] = res["system"].map(group)
    comp = res.groupby(["group", "scenario"], sort=False)[KEY].mean()
    comp.to_csv(REPORTS / "evaluation_summary.csv")
    pd.set_option("display.width", 250)
    for sc in ["mitbih_test", "incart_test"]:
        print(f"\n=== {sc} ===")
        print(comp.xs(sc, level="scenario").round(3).to_string())
    print("\n=== robustness (main and baselines) ===")
    rob = comp[comp.index.get_level_values(0).str.startswith(("main", "W1", "robust"))]
    print(rob[["reward per beat", "sensitivity", "PPV", "false escalations / patient-hour",
               "escalated G (%)"]].round(3).to_string())

    # ---- analyses
    learning_curves(args.seeds)
    strategy_evolution(args.seeds)
    gt, _ = game_theory(H)
    print("\n=== game theory (validation beats) ===")
    print(gt.round(4).to_string(index=False))
    ma = mutual_adaptation(H, gan, f"main_s{args.seeds[0]}")
    print("\n=== mutual adaptation to a spamming novelty sensor (online learning) ===")
    print(ma.round(3).to_string(index=False))

    # specialization heatmap on MIT-BIH and INCART test
    spec = res[res.system.str.startswith("main_s") & ~res.system.str.contains("learner off") &
               res.scenario.isin(["mitbih_test", "incart_test", "gan_edge"])]
    rows = []
    for sc, d in spec.groupby("scenario"):
        for s in SENSORS:
            rows.append({"scenario": sc, "detector": s,
                         **{c: d[f"{s} alerts {c} (%)"].mean() for c in ["N", "S", "V", "F", "G"]
                            if f"{s} alerts {c} (%)" in d}})
    sp = pd.DataFrame(rows)
    sp.to_csv(REPORTS / "specialization.csv", index=False)
    print("\n=== specialization: alert rate (%) by detector and beat class ===")
    print(sp.round(1).to_string(index=False))
    print(f"\nSaved reports to {REPORTS}")


if __name__ == "__main__":
    main()
