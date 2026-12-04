"""
The multi-agent system: wires the detectors, the coordinator and the learner
to the ward, computes the rewards and runs one episode (training or evaluation).

Interaction at every step t (one heartbeat of every patient):
  1. each detector d sees its normalized sensor reading + feedback and decides alert / silent
  2. the coordinator sees all alerts, confidences and patient context and escalates
     at most B patients to the nurse
  3. the nurse reviews the escalated beats: rewards, nurse fatigue, and the feedback
     signals (confirmed precision of each detector, patient risk) are updated
  4. every `shift` steps the learner observes ward statistics and applies a
     maintenance action (none / recalibrate / labels / gan)

Rewards (class weights w: V 1.5, S 1, F 1, synthetic G 1):
  ward (coordinator, per patient): escalated abnormal +w, escalated normal -c_fp * fatigue,
                                   missed abnormal -c_fn * w
  detectors, "team" mode:          the ward reward of that patient - alpha * alert (cooperative)
  detectors, "individual" mode:    own correctness: alert abnormal +w, alert normal -0.25,
                                   silent abnormal -0.5 w (each detector for itself)
  nurse fatigue = 1 + kappa * EMA(false escalations per step): alarm fatigue makes every
  false alarm more expensive, which couples consecutive decisions.
"""
import numpy as np

from agents import (LEARNER_ACTIONS, CoordinatorAgent, DetectorAgent, HeuristicCoordinator, HeuristicDetector,
                    LearnerAgent)
from agents.learner import ACTION_COST
from environment.ward import CLASS_WEIGHT

SENSORS = ["morph", "rhythm", "novelty"]
CLASSES = ["N", "S", "V", "F", "G"]

DEFAULT = dict(K=8, B=2, T=600, episodes=80, sensors=("morph", "rhythm", "novelty"), use_mu=True, hidden=(64, 64),
               reward="team", learner=True, gan=True, coordinator="learned", detectors="learned",
               c_fp=0.25, c_fn=1.0, alpha=0.02, kappa=2.0, shift_prob=0.6, gan_rate=0.01, shift=200,
               eps_frac=0.5, lr=1e-3, gamma_c=0.8, seed=42, adversary=None)


def sensor_dim(sensor, cfg):
    return {"morph": 17 if cfg["use_mu"] else 1, "rhythm": 4, "novelty": 2}[sensor]


class MultiAgentSystem:
    def __init__(self, cfg, train_hospital, gan=None):
        self.cfg = cfg = {**DEFAULT, **cfg}
        seed = cfg["seed"]
        self.train_stats = train_hospital.stats()
        self.q99 = train_hospital.normal_quantile(0.99)
        self.gan = gan
        self.sensors = [s for s in SENSORS if s in cfg["sensors"]]
        if cfg["detectors"] == "learned":
            self.det = {s: DetectorAgent(s, sensor_dim(s, cfg), cfg["hidden"], cfg["lr"], seed + 100 * k)
                        for k, s in enumerate(self.sensors)}
        else:
            self.det = {s: HeuristicDetector(s, self.q99) for s in self.sensors}
        if cfg["coordinator"] == "learned":
            self.coord = CoordinatorAgent(cfg["hidden"], cfg["lr"], cfg["gamma_c"], seed=seed + 7)
        elif cfg["coordinator"] == "rf":
            self.coord = cfg["rf_model"]
        else:
            self.coord = HeuristicCoordinator(1 if cfg["coordinator"] == "or" else 2)
        allowed = ["none", "recalibrate", "labels"] + (["gan"] if cfg["gan"] and gan is not None else [])
        self.learner = LearnerAgent(allowed, seed=seed + 9) if cfg["learner"] else None
        self.rng = np.random.default_rng(seed + 3)

    # ------------------------------------------------------------ features
    def _norm(self, sensor, x):
        mean, std = self.norm[sensor]
        z = (x - mean) / std
        return z if sensor != "morph" or self.cfg["use_mu"] else z[:, :1]

    def _sensor_features(self, raw):
        f = {}
        for s in self.sensors:
            z = self._norm(s, raw[s])
            if s == "novelty":
                rel = (z[:, 0] - self.nov_m) / np.maximum(self.nov_d, 0.1)
                self.nov_m = 0.95 * self.nov_m + 0.05 * z[:, 0]
                self.nov_d = 0.95 * self.nov_d + 0.05 * np.abs(z[:, 0] - self.nov_m)
                z = np.column_stack([z[:, 0], np.clip(rel, -10, 10)])
            f[s] = np.clip(z, -10, 10).astype(np.float32)
        return f

    def _det_obs(self, s, feat):
        K = self.cfg["K"]
        return np.column_stack([feat, np.full(K, self.prec[s]), self.alert_ema[s]]).astype(np.float32)

    def _coord_obs(self, alerts, conf):
        K, B = self.cfg["K"], self.cfg["B"]
        A = np.zeros((K, 3), np.float32)
        Cf = np.zeros((K, 3), np.float32)
        for k, s in enumerate(SENSORS):
            if s in alerts:
                A[:, k], Cf[:, k] = alerts[s], conf[s]
        return np.column_stack([A, Cf, self.risk, self.esc_ema, np.full(K, self.fatigue / 3),
                                np.full(K, B / K)]).astype(np.float32)

    # ------------------------------------------------------------ learner
    def _learner_state(self):
        st = self.shift_stats
        m = np.array(st["morph0"]) if st["morph0"] else np.zeros(1)
        n = np.array(st["nov0"]) if st["nov0"] else np.zeros(1)
        esc = max(st["esc"], 1)
        return np.array([abs(m.mean()), abs(np.log(m.std() + 1e-3)), n.mean(), st["tp"] / esc,
                         st["alerts"] / max(st["beats"], 1), self.fatigue / 3], np.float32)

    def _apply_learner(self, action):
        name = LEARNER_ACTIONS[action]
        if name == "recalibrate" and self.shift_raw["morph"]:
            for s in SENSORS:
                x = np.concatenate(self.shift_raw[s])
                self.norm[s] = (x.mean(0), x.std(0) + 1e-6)
        elif name == "labels" and self.cfg["detectors"] == "learned":
            for d in self.det.values():
                d.supervised_boost(40)
        elif name == "gan" and self.gan is not None and self.cfg["detectors"] == "learned":
            g = self.rng.integers(0, len(self.gan["morph"]), 256)
            raw = {"morph": self.gan["morph"][g], "novelty": self.gan["novelty"][g]}
            for s in ["morph", "novelty"]:
                if s not in self.det:
                    continue
                z = self._norm(s, raw[s])
                if s == "novelty":
                    z = np.column_stack([z[:, 0], np.clip(z[:, 0] - self.nov_m.mean(), -10, 10)])
                obs = np.column_stack([np.clip(z, -10, 10), np.full(256, self.prec[s]),
                                       np.full(256, self.alert_ema[s].mean())]).astype(np.float32)
                ones, zeros = np.ones(256, np.int64), np.zeros(256, np.int64)
                self.det[s].buf.add(obs, ones, np.full(256, 1.0, np.float32))
                self.det[s].buf.add(obs, zeros, np.full(256, -0.5, np.float32))
        self.actions_log.append(name)

    # ------------------------------------------------------------ episode
    def run_episode(self, env, train=True, eps=0.0, learner_eps=0.0, record=False, adversary=None):
        cfg = self.cfg
        K, B = cfg["K"], cfg["B"]
        adversary = adversary if adversary is not None else cfg["adversary"]
        raw = env.reset()
        self.norm = {k: (v[0].copy(), v[1].copy()) for k, v in self.train_stats.items()}
        self.prec = {s: 0.5 for s in self.sensors}
        self.alert_ema = {s: np.full(K, 0.1, np.float32) for s in self.sensors}
        self.risk = np.zeros(K, np.float32)
        self.esc_ema = np.zeros(K, np.float32)
        self.fatigue, self.fp_ema = 1.0, 0.0
        z0 = self._norm("novelty", raw["novelty"])[:, 0]
        self.nov_m, self.nov_d = z0.copy(), np.ones(K, np.float32)
        self.actions_log = []
        self._new_shift()
        prev_l_state, prev_l_action = None, None
        prev_coord = None

        M = {"reward": 0.0, "beats": 0, "abn": 0, "tp": 0, "fp": 0, "fn": 0, "hours": 0.0,
             "cls_n": {c: 0 for c in CLASSES}, "cls_esc": {c: 0 for c in CLASSES},
             "det_alert": {s: {c: 0 for c in CLASSES} for s in self.sensors},
             "pattern_n": np.zeros(8), "pattern_esc": np.zeros(8), "fatigue": [],
             "free": {s: np.zeros(4) for s in self.sensors}}
        rec = [] if record else None
        done = False
        while not done:
            y, cls = raw["label"], raw["cls"]
            w = np.array([CLASS_WEIGHT[c] for c in cls], np.float32)
            feats = self._sensor_features(raw)
            alerts, conf, det_obs = {}, {}, {}
            for s in self.sensors:
                if cfg["detectors"] == "learned":
                    det_obs[s] = self._det_obs(s, feats[s])
                    alerts[s], conf[s] = self.det[s].act(det_obs[s], eps)
                else:
                    alerts[s], conf[s] = self.det[s].act_raw(raw)
                if adversary is not None and s == adversary.get("sensor", "novelty"):
                    if adversary["kind"] == "spam":
                        alerts[s] = (self.rng.random(K) < adversary.get("rate", 0.3)).astype(np.int64)
                        conf[s] = np.where(alerts[s] == 1, 1.0, -1.0)
                    elif adversary["kind"] == "liar":
                        alerts[s], conf[s] = 1 - alerts[s], -conf[s]
                    elif adversary["kind"] == "dead":
                        alerts[s], conf[s] = np.zeros(K, np.int64), np.full(K, -1.0)
            if cfg["coordinator"] == "learned":
                c_obs = self._coord_obs(alerts, conf)
                esc, adv = self.coord.act(c_obs, B, eps)
            elif cfg["coordinator"] == "rf":
                esc, adv = self.coord.act_raw(raw, B)
            else:
                A = np.column_stack([alerts[s] for s in self.sensors])
                Cf = np.column_stack([conf[s] for s in self.sensors])
                esc, adv = self.coord.act_rule(A, Cf, B)

            # ---- nurse review and rewards
            tp = (esc == 1) & (y == 1)
            fp = (esc == 1) & (y == 0)
            fn = (esc == 0) & (y == 1)
            r_ward = tp * w - fp * cfg["c_fp"] * self.fatigue - fn * cfg["c_fn"] * w
            self.fp_ema = 0.98 * self.fp_ema + 0.02 * fp.sum()
            self.fatigue = 1.0 + cfg["kappa"] * self.fp_ema
            for s in self.sensors:
                a = alerts[s]
                if cfg["detectors"] == "learned":
                    r_ind = a * (y * w - (1 - y) * 0.25) - (1 - a) * y * 0.5 * w
                    r_det = r_ward - cfg["alpha"] * a if cfg["reward"] == "team" else r_ind
                    if train:
                        self.det[s].remember(det_obs[s], a, r_det.astype(np.float32))
                    r_cf = (1 - a) * (y * w - (1 - y) * 0.25) - a * y * 0.5 * w
                    self.det[s].label_buf.add(det_obs[s], a, r_ind.astype(np.float32))
                    self.det[s].label_buf.add(det_obs[s], 1 - a, r_cf.astype(np.float32))
                confirmed = (esc == 1) & (a == 1)
                if confirmed.any():
                    self.prec[s] = 0.99 * self.prec[s] + 0.01 * float(y[confirmed].mean())
                self.alert_ema[s] = 0.95 * self.alert_ema[s] + 0.05 * a
            self.risk = 0.95 * self.risk + 0.05 * tp
            self.esc_ema = 0.95 * self.esc_ema + 0.05 * esc

            # ---- coordinator transition (stored when the next observation is known)
            if cfg["coordinator"] == "learned":
                if train and prev_coord is not None:
                    self.coord.remember(prev_coord[0], prev_coord[1], prev_coord[2], c_obs)
                prev_coord = (c_obs, esc, r_ward.astype(np.float32))

            # ---- metrics
            M["reward"] += float(r_ward.sum())
            M["beats"] += K
            M["abn"] += int(y.sum())
            M["tp"] += int(tp.sum())
            M["fp"] += int(fp.sum())
            M["fn"] += int(fn.sum())
            M["hours"] += float(raw["rr"].sum()) / 3600
            for c in CLASSES:
                mc = cls == c
                if mc.any():
                    M["cls_n"][c] += int(mc.sum())
                    M["cls_esc"][c] += int(esc[mc].sum())
                    for s in self.sensors:
                        M["det_alert"][s][c] += int(alerts[s][mc].sum())
            pat = sum(alerts[s] * (2 ** k) for k, s in enumerate(SENSORS) if s in alerts)
            np.add.at(M["pattern_n"], pat, 1)
            np.add.at(M["pattern_esc"], pat, esc)
            ab = y == 1
            for s in self.sensors:
                others = [o for o in self.sensors if o != s]
                if others and ab.any():
                    other_on = np.any(np.column_stack([alerts[o] for o in others]), 1)
                    for k, mk in enumerate([ab & other_on, ab & ~other_on]):
                        M["free"][s][2 * k] += alerts[s][mk].sum()
                        M["free"][s][2 * k + 1] += mk.sum()
            M["fatigue"].append(self.fatigue)
            if record:
                rec.append({"t": env.t, "label": y.copy(), "cls": cls.copy(), "esc": esc.copy(),
                            "alerts": {s: alerts[s].copy() for s in self.sensors}, "fatigue": self.fatigue,
                            "adv": np.asarray(adv, float).copy(), "learner": self.actions_log[-1] if self.actions_log
                            else "none", "shift": env.shift is not None and env.t >= env.shift["start"]})

            # ---- shift statistics and learner
            st = self.shift_stats
            st["beats"] += K
            st["alerts"] += int(np.any(np.column_stack([alerts[s] for s in self.sensors]), 1).sum())
            st["esc"] += int(esc.sum())
            st["tp"] += int(tp.sum())
            st["reward"] += float(r_ward.sum())
            st["morph0"].extend(self._norm("morph", raw["morph"])[:, 0].tolist())
            st["nov0"].extend(self._norm("novelty", raw["novelty"])[:, 0].tolist())
            for s in SENSORS:
                self.shift_raw[s].append(raw[s])

            if train:
                for s in self.sensors:
                    if cfg["detectors"] == "learned":
                        self.det[s].learn()
                if cfg["coordinator"] == "learned":
                    self.coord.learn()

            raw, done = env.step()
            if self.learner is not None and (env.t % cfg["shift"] == 0 or done):
                state = self._learner_state()
                if prev_l_state is not None:
                    r_l = st["reward"] / max(st["beats"], 1) - ACTION_COST[LEARNER_ACTIONS[prev_l_action]]
                    if train:
                        self.learner.remember(prev_l_state, prev_l_action, r_l, state)
                        self.learner.learn()
                if not done:
                    action = self.learner.act(state, learner_eps)
                    self._apply_learner(action)
                    prev_l_state, prev_l_action = state, action
                self._new_shift()
            elif self.learner is None and env.t % cfg["shift"] == 0:
                self._new_shift()
        return self._summary(M), rec

    def _new_shift(self):
        self.shift_stats = {"beats": 0, "alerts": 0, "esc": 0, "tp": 0, "reward": 0.0, "morph0": [], "nov0": []}
        self.shift_raw = {s: [] for s in SENSORS}

    def _summary(self, M):
        esc = M["tp"] + M["fp"]
        out = {"reward per patient-hour": M["reward"] / max(M["hours"], 1e-9),
               "reward per beat": M["reward"] / M["beats"],
               "sensitivity": M["tp"] / max(M["abn"], 1), "PPV": M["tp"] / max(esc, 1),
               "false escalations / patient-hour": M["fp"] / max(M["hours"], 1e-9),
               "escalations / patient-hour": esc / max(M["hours"], 1e-9),
               "mean fatigue": float(np.mean(M["fatigue"])), "beats": M["beats"], "abnormal": M["abn"]}
        for c in CLASSES:
            out[f"escalated {c} (%)"] = 100 * M["cls_esc"][c] / M["cls_n"][c] if M["cls_n"][c] else np.nan
            for s in self.sensors:
                out[f"{s} alerts {c} (%)"] = 100 * M["det_alert"][s][c] / M["cls_n"][c] if M["cls_n"][c] else np.nan
        for k in range(8):
            out[f"pattern{k} n"] = M["pattern_n"][k]
            out[f"pattern{k} escalated (%)"] = 100 * M["pattern_esc"][k] / M["pattern_n"][k] if M["pattern_n"][k] \
                else np.nan
        for s in self.sensors:
            f = M["free"][s]
            out[f"{s} alert rate on abnormal | others alert (%)"] = 100 * f[0] / f[1] if f[1] else np.nan
            out[f"{s} alert rate on abnormal | others silent (%)"] = 100 * f[2] / f[3] if f[3] else np.nan
        for a in LEARNER_ACTIONS:
            out[f"learner {a}"] = self.actions_log.count(a)
        return out

    # ------------------------------------------------------------ persistence
    def save(self, path):
        d = {}
        if self.cfg["detectors"] == "learned":
            for s, a in self.det.items():
                d |= a.q.state(f"det_{s}_")
        if self.cfg["coordinator"] == "learned":
            d |= self.coord.q.state("coord_")
        if self.learner is not None:
            d |= self.learner.q.state("learner_")
        np.savez_compressed(path, **d)

    def load(self, path):
        d = np.load(path)
        if self.cfg["detectors"] == "learned":
            for s, a in self.det.items():
                a.q.load(d, f"det_{s}_")
        if self.cfg["coordinator"] == "learned":
            self.coord.q.load(d, "coord_")
            self.coord.target.copy_from(self.coord.q)
        if self.learner is not None:
            self.learner.q.load(d, "learner_")
