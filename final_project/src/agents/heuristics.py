"""
Workshop 1-style baselines: hand-set rules, no learning.

HeuristicDetector  fixed threshold on its raw sensor:
  morphology  P(abnormal) of the W2 ResNet1D >= 0.784 (its Workshop 2 threshold)
  rhythm      prematurity < 0.85 (beat at least 15% earlier than the local rhythm)
  novelty     VAE anomaly score above the 99th percentile of training normal beats
HeuristicCoordinator  escalate the patients with the most alerts (ties broken
by summed confidence), at most B per step, requiring >= min_alerts alerts:
min_alerts = 1 is the "any alert" (OR) rule, 2 the majority vote.
"""
import numpy as np


class HeuristicDetector:
    def __init__(self, name, novelty_q99=None, morph_threshold=0.784, prematurity=0.85):
        self.name = name
        self.q99, self.thr, self.prem = novelty_q99, morph_threshold, prematurity

    def act_raw(self, raw):
        if self.name == "morph":
            p = 1 / (1 + np.exp(-raw["morph"][:, 0]))
            return (p >= self.thr).astype(np.int64), 2 * p - 1
        if self.name == "rhythm":
            prem = raw["rhythm"][:, 0]
            return (prem < self.prem).astype(np.int64), np.tanh(5 * (self.prem - prem))
        s = raw["novelty"][:, 0]
        return (s > self.q99).astype(np.int64), np.tanh(s - self.q99)


class HeuristicCoordinator:
    def __init__(self, min_alerts=1):
        self.min_alerts = min_alerts

    def act_rule(self, alerts, conf, budget):
        n = alerts.sum(1)
        score = n + 0.1 * conf.sum(1)
        order = np.argsort(-score)[:budget]
        a = np.zeros(len(n), np.int64)
        a[order[n[order] >= self.min_alerts]] = 1
        return a, score


class RandomForestCoordinator:
    """
    Centralized classical-ML baseline (W1): a random forest trained with labels on
    the concatenated raw sensor readings of the training patients scores every
    beat; the B highest-scoring beats with P(abnormal) > threshold are escalated.
    It is supervised and centralized (no agents, no learning from interaction).
    """

    def __init__(self, hospital, n_estimators=200, threshold=0.5, seed=0, max_samples=60000):
        from sklearn.ensemble import RandomForestClassifier
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(hospital.label), min(max_samples, len(hospital.label)), replace=False)
        X = self.features({"morph": hospital.morph[idx], "rhythm": hospital.rhythm[idx],
                           "novelty": hospital.novelty[idx]})
        self.rf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5, n_jobs=-1,
                                         class_weight="balanced_subsample", random_state=seed)
        self.rf.fit(X, hospital.label[idx])
        self.threshold = threshold

    @staticmethod
    def features(raw):
        return np.column_stack([raw["morph"], raw["rhythm"], raw["novelty"]])

    def act_raw(self, raw, budget):
        p = self.rf.predict_proba(self.features(raw))[:, 1]
        order = np.argsort(-p)[:budget]
        a = np.zeros(len(p), np.int64)
        a[order[p[order] > self.threshold]] = 1
        return a, p
