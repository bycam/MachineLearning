"""
The environment: a simulated cardiac monitoring ward.

Every episode, K monitored patients are drawn from one hospital (MIT-BIH or
INCART) and their real recordings are replayed beat by beat. At each step t
every patient produces the next heartbeat; each beat is perceived through the
frozen course models (final_project/data/obs_*.npz, see build_observations.py):

  morphology sensor  W2 ResNet1D logit + W4 VAE latent mean (17 values)
  rhythm sensor      prematurity, log(RR after / RR before), log RR before/after
  novelty sensor     log of the W4 VAE anomaly score

Scenario options make the ward non-stationary or hostile:
  device shift   from a random time on, the sensors of the ward are distorted
                 (gain/offset of the CNN logit, VAE score offset, latent noise):
                 a simulated change of recorder, as between hospitals (W6);
  GAN injection  a fraction of normal beats is replaced by synthetic abnormal
                 beats from the W5 generator (edge cases with NORMAL timing,
                 class "G"), so only morphology can reveal them.
The labels are used only to compute rewards and metrics (the "nurse" who
reviews escalated beats), never shown to the agents directly.
"""
import numpy as np

CLASS_WEIGHT = {"N": 0.0, "S": 1.0, "V": 1.5, "F": 1.0, "G": 1.0}


def rhythm_raw(prem, rr_prev, rr_next):
    prem = np.where(np.isfinite(prem), prem, 1.0).clip(0.2, 3.0)
    rp = np.where(np.isfinite(rr_prev), rr_prev, 0.8).clip(0.2, 3.0)
    rn = np.where(np.isfinite(rr_next), rr_next, 0.8).clip(0.2, 3.0)
    return np.column_stack([prem, np.log(rn / rp), np.log(rp), np.log(rn)]).astype(np.float32)


class Hospital:
    """Per-beat observations of one hospital split, organized as one time-ordered stream per patient."""

    def __init__(self, path, split, name=None):
        # text columns may be stored as object arrays by build_observations.py (our own files)
        z = {k: (v.astype(str) if v.dtype == object else v) for k, v in np.load(path, allow_pickle=True).items()}
        m = z["split"] == split
        order = np.lexsort((z["sample"][m], z["record"][m], z["patient"][m]))
        sel = np.flatnonzero(m)[order]
        self.name = name or str(path)
        self.patient = z["patient"][sel]
        self.label = z["label"][sel].astype(np.int8)
        self.cls = z["cls"][sel]
        self.morph = np.column_stack([np.clip(z["logit"][sel], -12, 12), z["mu"][sel].astype(np.float32)])
        self.rhythm = rhythm_raw(z["prematurity"][sel], z["rr_prev"][sel], z["rr_next"][sel])
        self.novelty = np.log(np.maximum(z["vae_score"][sel], 1e-3))[:, None].astype(np.float32)
        rr = z["rr_prev"][sel]
        self.rr = np.where(np.isfinite(rr), rr, 0.8).clip(0.2, 3.0).astype(np.float32)
        self.age = z["age"][sel]
        self.sex = z["sex"][sel]
        self.patients = np.unique(self.patient)
        self.start = {p: int(np.searchsorted(self.patient, p, "left")) for p in self.patients}
        self.length = {p: int(np.searchsorted(self.patient, p, "right")) - self.start[p] for p in self.patients}

    def stats(self):
        """Mean / std of each sensor over this split (the normalization learned in training)."""
        return {k: (getattr(self, k).mean(0), getattr(self, k).std(0) + 1e-6) for k in ["morph", "rhythm", "novelty"]}

    def normal_quantile(self, q=0.99):
        return float(np.quantile(self.novelty[self.label == 0, 0], q))


class WardEnv:
    def __init__(self, hospital, K=8, T=600, seed=0, shift_prob=0.0, gan=None, gan_rate=0.0, fixed_patients=None):
        self.h, self.K, self.T = hospital, K, T
        self.rng = np.random.default_rng(seed)
        self.shift_prob, self.gan, self.gan_rate = shift_prob, gan, gan_rate
        self.fixed_patients = fixed_patients

    def reset(self):
        h, rng = self.h, self.rng
        if self.fixed_patients is not None:
            self.ward = np.array(self.fixed_patients[:self.K])
        else:
            self.ward = rng.choice(h.patients, self.K, replace=len(h.patients) < self.K)
        self.offset = np.array([rng.integers(0, h.length[p]) for p in self.ward])
        self.base = np.array([h.start[p] for p in self.ward])
        self.lens = np.array([h.length[p] for p in self.ward])
        self.t = 0
        self.shift = None
        if rng.random() < self.shift_prob:
            self.shift = {"start": int(rng.choice([0, self.T // 3, 2 * self.T // 3])),
                          "gain": rng.uniform(0.5, 1.3), "offset": rng.uniform(-2.0, 1.0),
                          "vae": rng.uniform(-0.6, 0.6), "mu_noise": rng.uniform(0.0, 0.6),
                          "mu_dir": rng.normal(0, 1, self.h.morph.shape[1] - 1).astype(np.float32)}
        return self.observe()

    def observe(self):
        h = self.h
        idx = self.base + (self.offset + self.t) % self.lens
        obs = {"morph": h.morph[idx].copy(), "rhythm": h.rhythm[idx].copy(), "novelty": h.novelty[idx].copy(),
               "label": h.label[idx].astype(np.int64), "cls": h.cls[idx].astype("<U1"), "rr": h.rr[idx],
               "patient": self.ward, "injected": np.zeros(self.K, bool)}
        s = self.shift
        if s is not None and self.t >= s["start"]:
            obs["morph"][:, 0] = s["gain"] * obs["morph"][:, 0] + s["offset"]
            obs["morph"][:, 1:] += s["mu_noise"] * s["mu_dir"]
            obs["novelty"][:, 0] += s["vae"]
        if self.gan is not None and self.gan_rate > 0:
            inj = (obs["label"] == 0) & (self.rng.random(self.K) < self.gan_rate)
            if inj.any():
                g = self.rng.integers(0, len(self.gan["morph"]), inj.sum())
                obs["morph"][inj] = self.gan["morph"][g]
                obs["novelty"][inj] = self.gan["novelty"][g]
                obs["label"][inj], obs["cls"][inj], obs["injected"][inj] = 1, "G", True
        return obs

    def step(self):
        self.t += 1
        return self.observe(), self.t >= self.T


def load_gan(path):
    z = np.load(path)
    return {"morph": np.column_stack([np.clip(z["logit"], -12, 12), z["mu"].astype(np.float32)]).astype(np.float32),
            "novelty": np.log(np.maximum(z["vae_score"], 1e-3))[:, None].astype(np.float32)}
