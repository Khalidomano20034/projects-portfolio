"""Direct gap model v2: residual of the camera vs the organisers' straight line, trained on simulated gaps
with the real gap-length distribution and multi-camera drop-outs. Uses cameras A-H only."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE = [f"cam_{c}" for c in "ABCDEFGH"]
PAIR = {"cam_A": "cam_E", "cam_E": "cam_A", "cam_F": "cam_A", "cam_B": "cam_G", "cam_G": "cam_B",
        "cam_D": "cam_B", "cam_C": "cam_H", "cam_H": "cam_C"}
BIGI = [0, 4, 5]
LENS = np.array([1, 3, 3, 4, 4, 5, 5, 5] + [6] * 5 + [7] * 6 + [8] * 7 + [9] * 8 + [10] * 6 + [11] * 7 +
                [13, 15, 16, 16, 18, 19])
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=80, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=3.0, verbose=-1, num_threads=-1)


def gap_rows(W, ci, li, ri, prayer, t0):
    T = len(W)
    ts = np.arange(li + 1, ri)
    n = len(ts)
    frac = (ts - li) / (ri - li)
    a, b = W[li, ci], W[ri, ci]
    line = a + frac * (b - a)
    X = {}
    with np.errstate(all="ignore"):
        L0, R0 = max(0, li - 2), min(T, ri + 3)
        own_l = W[L0:li + 1, ci]; own_r = W[ri:R0, ci]
        laS = np.log1p(np.nanmean(own_l)); lbS = np.log1p(np.nanmean(own_r))
        X["la"] = np.full(n, np.log1p(a)); X["lb"] = np.full(n, np.log1p(b))
        X["eL"] = X["la"] - laS; X["eR"] = X["lb"] - lbS
        sl = W[max(0, li - 4):li + 1, ci]
        X["slopeL"] = np.full(n, np.log1p(a) - np.log1p(np.nanmean(sl[:2])) if np.isfinite(sl[:2]).any() and len(sl) >= 3 else np.nan)
        sr = W[ri:min(T, ri + 5), ci]
        X["slopeR"] = np.full(n, np.log1p(np.nanmean(sr[-2:])) - np.log1p(b) if len(sr) >= 3 and np.isfinite(sr[-2:]).any() else np.nan)
        dev = np.full((n, 8), np.nan); rdev = np.full((n, 8), np.nan)
        lo, hi = max(0, li - 2), min(T, ri + 3)
        for j in range(8):
            if j == ci:
                continue
            col = W[:, j]
            el = col[lo:li + 1]; er = col[ri:hi]
            if not np.isfinite(el).any() or not np.isfinite(er).any():
                el = col[max(0, li - 6):li + 1]; er = col[ri:min(T, ri + 7)]
                if not np.isfinite(el).any() or not np.isfinite(er).any():
                    continue
            il = np.where(np.isfinite(el))[0]; ir = np.where(np.isfinite(er))[0]
            pl = (li + 1 - len(el)) + il.mean(); pr = ri + ir.mean()
            vl, vr = np.nanmean(el), np.nanmean(er)
            lj = vl + (ts - pl) / (pr - pl) * (vr - vl)
            win = np.stack([col[np.clip(ts + k, 0, T - 1)] for k in (-1, 0, 1)], 1)
            sm = np.nanmean(win, 1)
            dev[:, j] = np.log1p(sm) - np.log1p(lj)
            rdev[:, j] = np.log1p(col[ts]) - np.log1p(lj)
        for j, c in enumerate(BASE):
            X[f"d_{c}"] = dev[:, j]
        X["dmean"] = np.nanmean(dev, 1)
        X["rmean"] = np.nanmean(rdev, 1)
        X["dbig"] = np.nanmean(dev[:, BIGI], 1)
        pj = BASE.index(PAIR[BASE[ci]])
        X["dpair"] = dev[:, pj]; X["rpair"] = rdev[:, pj]
        dm = X["dmean"]
        X["dmean_m2"] = np.r_[np.full(2, np.nan), dm[:-2]][:n] if n > 2 else np.full(n, np.nan)
        X["dmean_p2"] = np.r_[dm[2:], np.full(2, np.nan)][-n:] if n > 2 else np.full(n, np.nan)
        X["nvis"] = np.isfinite(dev).sum(1).astype(float)
    X["L"] = np.full(n, float(n)); X["frac"] = frac; X["k"] = (ts - li).astype(float)
    X["edge"] = np.minimum(ts - li, ri - ts).astype(float)
    X["cam"] = np.full(n, float(ci))
    since, pid, until = prayer(ts + t0)
    X["since"], X["pid"], X["until"] = since, pid, until
    X = pd.DataFrame(X)
    X["lline"] = np.log1p(np.clip(line, 0, None))
    X["pos"] = ts
    return X


class GapModel2:
    def __init__(self, prayer_rel, rate=3.0, rounds=600, seeds=(0,), p_drop=0.7):
        self.pr, self.rate, self.rounds, self.seeds, self.p_drop = prayer_rel, rate, rounds, seeds, p_drop

    def fit(self, panels, meta):
        frames = []
        for s in self.seeds:
            rng = np.random.default_rng(100 + s)
            for r, p in panels.items():
                V = p.reindex(columns=BASE).values.astype(float)
                t0, day = p.index[0], meta[r]["day"]
                pr = lambda m, day=day: self.pr(m, day)
                T = len(V)
                for ci in range(8):
                    known = np.where(np.isfinite(V[:, ci]))[0]
                    if len(known) < 30:
                        continue
                    for s0 in rng.choice(known, size=int(len(known) * self.rate / 9)):
                        L = int(rng.choice(LENS)); li, ri = s0 - 1, s0 + L
                        if li < 0 or ri >= T or not np.isfinite(V[li:ri + 1, ci]).all():
                            continue
                        lo, hi = max(0, li - 8), min(T, ri + 9)
                        Wn = V[lo:hi].copy()
                        if rng.random() < self.p_drop:
                            others = [j for j in range(8) if j != ci]
                            for j in rng.choice(others, size=int(rng.integers(1, 6)), replace=False):
                                L2 = int(rng.choice(LENS)); st = int(rng.integers(s0 - L2 + 1, ri)) - lo
                                Wn[max(0, st):max(0, st + L2), j] = np.nan
                        X = gap_rows(Wn, ci, li - lo, ri - lo, pr, t0 + lo)
                        X["y"] = np.log1p(V[li + 1:ri, ci]) - X.lline.values
                        frames.append(X)
        D = pd.concat(frames, ignore_index=True)
        D = D[np.isfinite(D.y)]
        self.cols = [c for c in D.columns if c not in ("y", "lline", "pos")]
        w = np.expm1(D.lline.values) + 5.0
        self.n = len(D)
        self.models = [lgb.train(dict(PARAMS, seed=s), lgb.Dataset(D[self.cols], D.y, weight=w), self.rounds)
                       for s in self.seeds]
        return self

    def predict(self, panel, meta_r, u, gap_minutes, maxspan=40):
        V = panel.reindex(columns=BASE).values.astype(float)
        t0, ci, day = panel.index[0], BASE.index(u), meta_r["day"]
        pr = lambda m: self.pr(m, day)
        out = pd.Series(np.nan, index=np.sort(np.asarray(gap_minutes)), dtype=float)
        known = np.where(np.isfinite(V[:, ci]))[0]
        for m in out.index:
            if np.isfinite(out.at[m]):
                continue
            pos = m - t0
            left, right = known[known < pos], known[known > pos]
            if not len(left) or not len(right) or right[0] - left[-1] > maxspan:
                continue
            li, ri = left[-1], right[0]
            X = gap_rows(V, ci, li, ri, pr, t0)
            z = np.mean([mm.predict(X[self.cols]) for mm in self.models], 0)
            pred = np.expm1(X.lline.values + z)
            for tp, pv in zip(X.pos.values, pred):
                if tp + t0 in out.index:
                    out.at[tp + t0] = pv
        return out