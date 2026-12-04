"""
Detector agents: one per sensor (morphology, rhythm, novelty).

Each detector watches every patient of the ward through ITS sensor only and,
at every beat, decides whether to raise an alert (action 1) or stay silent
(action 0). Its observation is the normalized sensor reading plus two feedback
signals produced by the other agents: its own alert rate on that patient and
the share of its alerts that the coordinator escalated and the nurse confirmed
(how much the rest of the system "trusts" it). Its Q-network is a small MLP
trained by deep Q-learning (W3) from replayed experience; detectors are
myopic (gamma = 0): an alert does not change the next heartbeat.
"""
import numpy as np

from nn import MLP, Replay


class DetectorAgent:
    def __init__(self, name, n_feat, hidden=(64, 64), lr=1e-3, seed=0):
        self.name = name
        self.n_in = n_feat + 2
        self.q = MLP(self.n_in, 2, hidden, lr, seed)
        self.buf = Replay(self.n_in, 60000, seed)
        self.label_buf = Replay(self.n_in, 30000, seed + 1)       # labelled experience (learner's "labels" action)
        self.rng = np.random.default_rng(seed + 7)
        self.losses = []

    def act(self, obs, eps=0.0):
        q = self.q.forward(obs)
        a = q.argmax(1)
        if eps > 0:
            explore = self.rng.random(len(a)) < eps
            a = np.where(explore, self.rng.integers(0, 2, len(a)), a)
        return a.astype(np.int64), np.tanh(q[:, 1] - q[:, 0])

    def remember(self, obs, a, r):
        self.buf.add(obs, a, r)

    def learn(self, batch=128, warmup=1000):
        if self.buf.n < warmup:
            return
        o, a, r, _, _ = self.buf.sample(batch)
        self.losses.append(self.q.train_step(o, a, r))

    def supervised_boost(self, steps=40, batch=128):
        """Extra updates from beats whose labels were requested (both actions' rewards are known)."""
        if self.label_buf.n < batch:
            return
        for _ in range(steps):
            o, a, r, _, _ = self.label_buf.sample(batch)
            self.q.train_step(o, a, r)
