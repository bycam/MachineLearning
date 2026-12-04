"""
Demonstration video (MP4, 1280x720) of the agents learning and interacting.

Segments (captions on screen summarize the narration in docs/video_script.md):
  1. title                      5. live ward playback on the INCART test hospital:
  2. the agents and their roles    detector alerts, coordinator escalations,
  3. learning curves (animated)    nurse fatigue, learner actions, running metrics
  4. strategy evolution          6. mutual adaptation to a spamming sensor
     (specialization, trust)     7. game theory   8. results and conclusions

Requires ffmpeg on the PATH. Usage (from final_project/, after train.py and evaluate.py):
  python src/make_video.py
"""
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from environment.ward import WardEnv
from evaluate import REPORTS, build_system, load_all
from system import SENSORS
from train import RUNS

FP_DIR = Path(__file__).resolve().parents[1]
OUT = FP_DIR / "video" / "ward_monitor_demo.mp4"
FPS, W, H = 10, 1280, 720
COL = {"morph": "#d62728", "rhythm": "#1f77b4", "novelty": "#e0a800"}
NAME = {"morph": "Morphology detector", "rhythm": "Rhythm detector", "novelty": "Novelty detector"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


class Writer:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                                   "-crf", "23", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        self.frames = 0

    def add(self, fig, repeat=1):
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        for _ in range(repeat):
            self.p.stdin.write(buf.tobytes())
            self.frames += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def canvas(title, caption):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor("white")
    fig.text(0.03, 0.95, title, fontsize=20, fontweight="bold", va="top")
    fig.text(0.5, 0.035, caption, fontsize=12.5, ha="center", va="bottom", wrap=True,
             bbox=dict(boxstyle="round,pad=0.5", fc="#f2f4f7", ec="#c9d3de"))
    return fig


def slide(writer, title, caption, body, seconds):
    fig = canvas(title, caption)
    body(fig)
    writer.add(fig, int(seconds * FPS))
    plt.close(fig)


# ------------------------------------------------------------------ segments
def seg_title(wr):
    def body(fig):
        fig.text(0.5, 0.62, "Ward Monitor", fontsize=44, fontweight="bold", ha="center")
        fig.text(0.5, 0.52, "A multi-agent system for distributed heartbeat anomaly detection", fontsize=20, ha="center")
        fig.text(0.5, 0.40, "Machine Learning 2026-III · Final project · Team 6 · Universidad Distrital", fontsize=14,
                 ha="center")
        fig.text(0.5, 0.33, "Brayan J. Ramírez Mendoza · Andrés N. Mendoza Silva · Juliana C. Rincón Rojas",
                 fontsize=13, ha="center")
    slide(wr, "", "Every heartbeat of every patient is watched by learning agents that must decide together "
          "when to call the nurse.", body, 8)


def seg_agents(wr):
    def body(fig):
        ax = fig.add_axes([0.03, 0.14, 0.94, 0.74])
        ax.axis("off")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6)

        def box(x, y, w, h, t, c):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#444", lw=1.2))
            ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=11.5)
        box(0.1, 2.2, 2.2, 1.6, "Ward: 8 patients\nreal ECG beats\n(MIT-BIH / INCART)", "#eef3f8")
        for k, (s, sub) in enumerate([("morph", "W2 CNN + W4 latent"), ("rhythm", "RR intervals (W6)"),
                                      ("novelty", "W4 VAE score")]):
            box(3.0, 4.2 - 1.8 * k, 2.6, 1.3, f"{NAME[s]}\n{sub}\nDQN: alert or not", COL[s] + "33")
            ax.annotate("", (3.0, 4.85 - 1.8 * k), (2.3, 3.0), arrowprops=dict(arrowstyle="->", color="#444"))
            ax.annotate("", (6.4, 3.0), (5.6, 4.85 - 1.8 * k), arrowprops=dict(arrowstyle="->", color="#444"))
        box(6.4, 2.2, 2.4, 1.6, "Coordinator (DQN)\nescalates at most\n2 beats per step", "#f4e8f7")
        box(9.5, 2.2, 2.3, 1.6, "Nurse\nreviews, gets tired\n(alarm fatigue)", "#eaf5ea")
        ax.annotate("", (9.5, 3.0), (8.8, 3.0), arrowprops=dict(arrowstyle="->", color="#444"))
        box(6.4, 0.1, 2.4, 1.4, "Learner (DQN)\nrecalibrate / labels /\nGAN beats (W5)", "#fff4d6")
        ax.annotate("", (4.3, 0.9), (6.4, 0.8), arrowprops=dict(arrowstyle="->", color="#444", ls="--"))
        ax.text(10.6, 1.6, "feedback: confirmed\nalerts -> trust", fontsize=10, ha="center")
        ax.text(1.2, 5.2, "W1 rules and a random forest\nare the baselines", fontsize=10.5, ha="center")
    slide(wr, "Five agents, six workshops", "Three detectors see different sensors; the coordinator has a limited "
          "nurse budget; the learner maintains the models. All of them learn with deep Q-learning.", body, 22)


def seg_learning(wr, seeds):
    hs = [pd.read_csv(RUNS / f"main_s{s}" / "history.csv") for s in seeds]
    E = len(hs[0])
    for e in range(5, E + 1, 2):
        fig = canvas("They learn: reward and alarm quality", "Episode by episode, the team reward rises while "
                     "exploration decreases; three independent seeds converge to the same level.")
        ax1, ax2 = fig.add_axes([0.06, 0.2, 0.42, 0.62]), fig.add_axes([0.56, 0.2, 0.41, 0.62])
        for k, h in enumerate(hs):
            d = h.iloc[:e]
            ax1.plot(d.episode, d["train reward per beat"].rolling(5, min_periods=1).mean(), color=f"C{k}",
                     label=f"seed {seeds[k]}")
            v = d.dropna(subset=["val reward per beat"])
            ax2.plot(v.episode, v["val sensitivity"], "o-", color=f"C{k}", ms=4)
            ax2.plot(v.episode, v["val PPV"], "s--", color=f"C{k}", ms=4)
        ax1.set(xlim=(0, E), ylim=(-0.3, 0.35), xlabel="episode", title="training reward per beat")
        ax2.set(xlim=(0, E), ylim=(0, 1.02), xlabel="episode", title="validation sensitivity (o) and PPV (s)")
        for a in (ax1, ax2):
            a.grid(alpha=0.3)
        ax1.legend(frameon=False)
        wr.add(fig, 6 if e < E - 1 else 40)
        plt.close(fig)


def seg_strategy(wr, seeds):
    hs = [pd.read_csv(RUNS / f"main_s{s}" / "history.csv") for s in seeds]
    E = len(hs[0])
    for e in range(5, E + 1, 3):
        fig = canvas("Emergent specialization", "Nobody told them: the rhythm detector becomes the expert in "
                     "premature (S) beats, the morphology detector in ventricular (V) beats and synthetic GAN anomalies.")
        for k, s in enumerate(SENSORS):
            ax = fig.add_axes([0.05 + 0.32 * k, 0.2, 0.27, 0.6])
            for c, ls in [("N", ":"), ("S", "--"), ("V", "-"), ("G", "-.")]:
                v = np.mean([h[f"train {s} alerts {c} (%)"].rolling(5, min_periods=1).mean() for h in hs], 0)[:e]
                ax.plot(hs[0].episode[:e], v, ls, color=COL[s], lw=2, label=c)
            ax.set(xlim=(0, E), ylim=(0, 100), title=NAME[s], xlabel="episode")
            ax.grid(alpha=0.3)
            if k == 0:
                ax.set_ylabel("% of beats with an alert")
                ax.legend(frameon=False, title="beat class")
        wr.add(fig, 8 if e < E - 2 else 40)
        plt.close(fig)


def seg_ward(wr, H, gan, run, steps=700, per_frame=2, window=60):
    system = build_system(run, H, gan)
    env = WardEnv(H["incart_test"], system.cfg["K"], steps, seed=9001)
    _, rec = system.run_episode(env, train=False, record=True)
    K = system.cfg["K"]
    tp = fp = fn = 0
    fat = []
    for t0 in range(0, len(rec), per_frame):
        for r in rec[t0:t0 + per_frame]:
            tp += int(((r["esc"] == 1) & (r["label"] == 1)).sum())
            fp += int(((r["esc"] == 1) & (r["label"] == 0)).sum())
            fn += int(((r["esc"] == 0) & (r["label"] == 1)).sum())
            fat.append(r["fatigue"])
        t = min(t0 + per_frame, len(rec))
        fig = canvas("Live: a new hospital (INCART, never seen in training)",
                     "Coloured ticks = detector alerts; black squares = beats escalated to the nurse; red dots = truly "
                     "abnormal beats. The coordinator escalates only when the evidence agrees.")
        ax = fig.add_axes([0.05, 0.17, 0.62, 0.68])
        lo = max(0, t - window)
        for k in range(K):
            yk = K - 1 - k
            for j, r in enumerate(rec[lo:t]):
                x = lo + j
                ax.plot(x, yk, "o", ms=4.5, color="#d62728" if r["label"][k] else "#c0c6cf")
                for m, s in enumerate(SENSORS):
                    if s in r["alerts"] and r["alerts"][s][k]:
                        ax.plot(x, yk + 0.18 + 0.1 * m, "|", ms=7, mew=2, color=COL[s])
                if r["esc"][k]:
                    ax.add_patch(Rectangle((x - 0.45, yk - 0.3), 0.9, 0.85, fill=False, ec="black", lw=1.4))
        ax.set_xlim(lo - 1, lo + window)
        ax.set_ylim(-0.7, K)
        ax.set_yticks(range(K), [f"bed {K - i}" for i in range(K)])
        ax.set_xlabel("heartbeat (time)")
        for s in SENSORS:
            ax.plot([], [], "|", ms=9, mew=2, color=COL[s], label=NAME[s])
        ax.legend(loc="upper left", fontsize=9, ncol=3, frameon=False, bbox_to_anchor=(0, 1.08))
        a2 = fig.add_axes([0.73, 0.55, 0.24, 0.27])
        a2.plot(fat, color="#6a3d9a")
        a2.set(xlim=(0, len(rec)), ylim=(0.9, 4), title="nurse fatigue")
        a2.grid(alpha=0.3)
        se, ppv = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
        fig.text(0.73, 0.43, f"step {t}/{len(rec)}", fontsize=13)
        fig.text(0.73, 0.37, f"sensitivity  {se:.2f}", fontsize=13)
        fig.text(0.73, 0.31, f"PPV          {ppv:.2f}", fontsize=13)
        fig.text(0.73, 0.25, f"learner: {rec[t - 1]['learner']}", fontsize=13, color="#b8860b")
        wr.add(fig, 1)
        plt.close(fig)


def seg_adaptation(wr):
    df = pd.read_csv(REPORTS / "mutual_adaptation.csv")
    for e in range(1, len(df) + 1):
        fig = canvas("Mutual adaptation: a sensor goes rogue",
                     "The novelty sensor starts spamming random alerts. The coordinator already gives little weight "
                     "to novelty-only alerts; learning online, precision fluctuates but stays far above the offline value (0.31).")
        ax1, ax2 = fig.add_axes([0.06, 0.2, 0.42, 0.6]), fig.add_axes([0.56, 0.2, 0.41, 0.6])
        d = df.iloc[:e]
        ax1.plot(d.episode, d["novelty-only escalated (%)"], "o-", color=COL["novelty"])
        ax1.set(xlim=(0, len(df) + 1), ylim=(0, max(5, df["novelty-only escalated (%)"].max() * 1.1)),
                title="% escalated when ONLY the novelty sensor alerts", xlabel="episode")
        ax2.plot(d.episode, d["PPV"], "o-", color="black", label="PPV")
        ax2.plot(d.episode, d["sensitivity"], "s--", color="#d62728", label="sensitivity")
        ax2.set(xlim=(0, len(df) + 1), ylim=(0, 1.02), title="escalation quality", xlabel="episode")
        ax2.legend(frameon=False)
        for a in (ax1, ax2):
            a.grid(alpha=0.3)
        wr.add(fig, 10 if e < len(df) else 40)
        plt.close(fig)


def seg_image(wr, title, caption, img, seconds):
    def body(fig):
        ax = fig.add_axes([0.03, 0.13, 0.94, 0.75])
        ax.imshow(plt.imread(img))
        ax.axis("off")
    slide(wr, title, caption, body, seconds)


def seg_results(wr):
    s = pd.read_csv(REPORTS / "evaluation_summary.csv")
    rows = [("W1 rules: any alert (OR)", "rules"), ("W1 centralized random forest", "random forest"),
            ("main (3 seeds)", "multi-agent RL")]

    def body(fig):
        for k, sc in enumerate(["mitbih_test", "incart_test", "spam"]):
            ax = fig.add_axes([0.06 + 0.32 * k, 0.22, 0.26, 0.58])
            vals = [s[(s.group == g) & (s.scenario == sc)]["reward per beat"].mean() for g, _ in rows]
            ax.bar(range(3), vals, color=["#9aa1ab", "#5c6f82", "#d62728"])
            ax.set_xticks(range(3), [n for _, n in rows], fontsize=9)
            ax.set_title({"mitbih_test": "new patients", "incart_test": "new hospital",
                          "spam": "rogue sensor"}[sc])
            ax.axhline(0, color="black", lw=0.8)
            ax.grid(axis="y", alpha=0.3)
            if k == 0:
                ax.set_ylabel("team reward per beat")
    slide(wr, "Results on held-out scenarios", "Learning pays off where it matters: in the new hospital and with a "
          "compromised sensor. Full numbers, ablations and limitations are in the report.", body, 25)


def seg_text(wr, title, lines, caption, seconds):
    def body(fig):
        for k, l in enumerate(lines):
            fig.text(0.07, 0.8 - 0.085 * k, l, fontsize=16, va="top")
    slide(wr, title, caption, body, seconds)


def main():
    H, gan = load_all()
    seeds = [42, 43, 44]
    F = FP_DIR / "reports"
    wr = Writer(OUT)
    seg_title(wr)
    seg_text(wr, "The problem: alarm fatigue", [
        "• A monitored patient produces ~4,500 heartbeats per hour.",
        "• In ICUs, up to 88.8% of arrhythmia alarms are false (Drew et al., 2014).",
        "• Evidence is distributed: shape, timing and novelty of each beat.",
        "• Nurse attention is a shared, scarce resource.",
        "• Question: can learning agents decide together when to call the nurse?"],
        "Ward Monitor turns the six course workshops into cooperating agents in a simulated cardiac ward.", 30)
    seg_agents(wr)
    seg_learning(wr, seeds)
    seg_strategy(wr, seeds)
    seg_image(wr, "Emergent trust", "The coordinator learns to escalate when independent sensors agree: 2% with no "
              "alert, 7-22% with one, 86% when all three alert. Novelty-only alerts are almost ignored.",
              F / "trust.png", 25)
    seg_image(wr, "Strategy evolution of all agents", "Top: detectors lower their alerts on normal beats and specialize. "
              "Bottom: coordinator trust, conditional alert rates, and the learner's changing maintenance policy.",
              F / "strategy_evolution.png", 30)
    seg_ward(wr, H, gan, "main_s44", steps=900)
    seg_image(wr, "Results against the baselines", "Partly learned systems (rule detectors + learned coordinator) and "
              "adversarially trained agents are the best; the fully learned system varies strongly between seeds.",
              F / "baselines.png", 30)
    seg_image(wr, "Robustness", "Rules and a single model collapse when a sensor lies or spams; the adversarially trained "
              "agents keep their reward, but they become dependent on the CNN sensor (dead-sensor test).",
              F / "robustness.png", 30)
    seg_adaptation(wr)
    seg_image(wr, "Game theory: the alert game", "With shared credit for detections, the best responses of the two "
              "detectors meet at the team optimum: here the Nash equilibrium is efficient (price of anarchy 0).",
              REPORTS / "game_theory.png", 25)
    seg_text(wr, "Lessons", [
        "• Coordination emerges: trust grows with agreement between sensors.",
        "• Specialization emerges: rhythm learns to ignore synthetic (GAN) beats.",
        "• Independent learners are unstable: seed-to-seed variance is large.",
        "• Adversarial training was the best regularizer we found.",
        "• Next: centralized critics (QMIX), more seeds, real alarm data."],
        "Full analysis, ablations, game theory and limitations are in the final report.", 30)
    wr.close()
    print(f"Saved {OUT} ({wr.frames / FPS / 60:.1f} min)")


if __name__ == "__main__":
    main()
