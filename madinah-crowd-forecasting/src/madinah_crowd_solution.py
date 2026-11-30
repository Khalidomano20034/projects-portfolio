#!/usr/bin/env python3
"""
Madinah Ethical AI Competition — crowd counts around Masjid Al-Ghamama
=====================================================================
Base solution module providing prayer-time warping, data loading,
reference curves, forecast feature building, cross-camera models,
and gap utilities.
"""
import argparse
import datetime as dt
import math
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

CAMS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
BASE = CAMS[:8]  # cameras A-H appear in train and test; I-M only in test
GRID = 1440


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ prayer times
LAT, LON, TZ = 24.4686, 39.6142, 3.0  # Madinah, UTC+3


def _sun(jd):
    d = jd - 2451545.0
    g = math.radians((357.529 + 0.98560028 * d) % 360)
    q = (280.459 + 0.98564736 * d) % 360
    L = math.radians((q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)) % 360)
    e = math.radians(23.439 - 0.00000036 * d)
    ra = math.degrees(math.atan2(math.cos(e) * math.sin(L), math.cos(L))) / 15.0
    decl = math.asin(math.sin(e) * math.sin(L))
    eqt = q / 15.0 - (ra % 24)
    return decl, (eqt + 12) % 24 - 12


def _jd(date):
    y, m, d = date.year, date.month, date.day
    if m <= 2:
        y, m = y - 1, m + 12
    A = y // 100
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + 2 - A + A // 4 - 1524.5


def _hour_angle(alt_deg, decl):
    lat = math.radians(LAT)
    cos_h = (math.sin(math.radians(alt_deg)) - math.sin(lat) * math.sin(decl)) / (math.cos(lat) * math.cos(decl))
    return math.degrees(math.acos(max(-1, min(1, cos_h)))) / 15.0


def prayer_times(date):
    """Minutes after local midnight. Fajr 18.5 deg, Asr shadow factor 1, Isha = Maghrib + 90 min."""
    decl, eqt = _sun(_jd(date) - LON / 360.0 + 0.5)
    noon = 12 + TZ - LON / 15.0 - eqt
    asr_alt = math.degrees(math.atan(1.0 / (1.0 + math.tan(abs(math.radians(LAT) - decl)))))
    out = {"fajr": (noon - _hour_angle(-18.5, decl)) * 60,
           "sunrise": (noon - _hour_angle(-0.833, decl)) * 60,
           "dhuhr": noon * 60 + 1,
           "asr": (noon + _hour_angle(asr_alt, decl)) * 60,
           "maghrib": (noon + _hour_angle(-0.833, decl)) * 60 + 1}
    out["isha"] = out["maghrib"] + 90
    return out


ANCHORS = ["fajr", "sunrise", "dhuhr", "asr", "maghrib", "isha"]
CANON = prayer_times(dt.date(2026, 9, 11))


def warp(minutes, day):
    """Clock minutes of `day` -> canonical minutes in which prayers line up across days."""
    pt = prayer_times(dt.date.fromisoformat(day))
    x = np.array([pt[a] for a in ANCHORS])
    y = np.array([CANON[a] for a in ANCHORS])
    m = np.asarray(minutes, dtype=float)
    out = np.interp(m, x, y)
    out = np.where(m < x[0], m - x[0] + y[0], out)
    return np.where(m > x[-1], m - x[-1] + y[-1], out)


def prayer_rel(minutes, day):
    """(minutes since last adhan, which prayer, minutes until next adhan)."""
    pt = prayer_times(dt.date.fromisoformat(day))
    t = np.array([pt[n] for n in ["fajr", "dhuhr", "asr", "maghrib", "isha"]])
    d = np.asarray(minutes, dtype=float)[:, None] - t[None, :]
    d_pos = np.where(d >= 0, d, np.inf)
    idx = d_pos.argmin(1)
    since = d_pos[np.arange(len(idx)), idx]
    until = np.where(d < 0, -d, np.inf).min(1)
    return (np.where(np.isinf(since), np.nan, since), idx.astype(float),
            np.where(np.isinf(until), np.nan, until))


def time_feats(minutes, day, prefix=""):
    since, pid, until = prayer_rel(minutes, day)
    return {f"{prefix}tau": warp(minutes, day), f"{prefix}since": since,
            f"{prefix}pid": pid, f"{prefix}until": until}


# ============================================================================ data
def load(data_dir):
    tr = pd.read_csv(f"{data_dir}/train.csv")
    te = pd.read_csv(f"{data_dir}/test.csv")
    recs = pd.read_csv(f"{data_dir}/recordings.csv")
    meta, panels = {}, {}
    for _, r in recs.iterrows():
        h0, m0 = map(int, r["first"].split(":"))
        h1, m1 = map(int, r["last"].split(":"))
        meta[r.recording] = dict(day=r.day, weekday=r.weekday, split=r.split, t0=h0 * 60 + m0, t1=h1 * 60 + m1)
        idx = pd.RangeIndex(h0 * 60 + m0, h1 * 60 + m1 + 1, name="minute_of_day")
        panels[r.recording] = pd.DataFrame(np.nan, index=idx, columns=CAMS)
    for df in (tr, te[te.kind.isna()]):  # train values + released test values
        for rec, g in df.groupby("recording"):
            p = g.pivot_table(index="minute_of_day", columns="unit", values="people")
            panels[rec].loc[p.index, p.columns] = p.values
    return tr, te, meta, panels


# ============================================================================ typical curves
class RefCurves:
    """Prayer-aligned, smoothed log-count curve of every camera in every recording."""

    def __init__(self, panels, meta):
        self.recs = list(panels)
        self.wd = np.array([meta[r]["weekday"] for r in self.recs])
        self.days = np.array([meta[r]["day"] for r in self.recs])
        self.before = None  # when set to a day, only recordings from EARLIER days are used
        self.C = np.full((len(self.recs), len(CAMS), GRID), np.nan)
        for i, r in enumerate(self.recs):
            p = panels[r]
            tau = np.round(warp(p.index.values, meta[r]["day"])).astype(int)
            ok = (tau >= 0) & (tau < GRID)
            for j, c in enumerate(CAMS):
                v = np.log1p(p[c].values)
                if np.isfinite(v).sum() < 5:
                    continue
                g = np.full(GRID, np.nan)
                g[tau[ok]] = v[ok]
                self.C[i, j] = pd.Series(g).rolling(5, center=True, min_periods=2).mean().values
        with np.errstate(all="ignore"):
            self.G = np.nanmean(self.C - np.nanmean(self.C, axis=2, keepdims=True), axis=1)

    def _mask(self, exclude, wd, same_wd):
        m = np.array([r != exclude for r in self.recs])
        if self.before is not None:
            m &= self.days < self.before
        return m & (self.wd == wd) if same_wd else m

    def level(self, ci, wd, tau, exclude=None, same_wd=False):
        t = np.clip(np.round(tau).astype(int), 0, GRID - 1)
        m = self._mask(exclude, wd, same_wd)
        if not m.any():
            return np.full(len(t), np.nan)
        with np.errstate(all="ignore"):
            return np.nanmean(self.C[m][:, ci][:, t], axis=0)

    def delta(self, ci, wd, ta, tb, exclude=None, same_wd=False, use_global=False):
        ta = np.clip(np.round(ta).astype(int), 0, GRID - 1)
        tb = np.clip(np.round(tb).astype(int), 0, GRID - 1)
        m = self._mask(exclude, wd, same_wd)
        if not m.any():
            return np.full(len(ta), np.nan)
        M = self.G[m] if use_global else self.C[m][:, ci]
        with np.errstate(all="ignore"):
            return np.nanmean(M[:, tb] - M[:, ta], axis=0)


# ============================================================================ forecast model
HORIZONS = np.arange(1, 16)
FC_FEATS = ["h", "is_fri", "b", "m10", "m25", "last", "d5", "d10", "sd10", "stale", "nk25",
            "x_d5", "x_d10", "x_m10", "x_m25",
            "t_tau", "t_since", "t_pid", "t_until", "n_tau", "n_since", "n_until",
            "ref_cam_wd", "ref_cam", "ref_glob_wd", "ref_glob", "ref_best", "lvl_dev", "ref_gap",
            "busy60", "busy20", "x_busy60", "x_busy20", "ref_slope",
            "lvl_dev_wd", "ref_gap_wd", "ref_slope_n", "ref_max_ahead"]
FC_PARAMS = dict(objective="l2", learning_rate=0.02, num_leaves=31, min_data_in_leaf=80,
                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                 verbose=-1, num_threads=-1)


def history_stats(s):
    """Causal summaries of one camera's series at every minute (data up to and including it)."""
    roll = lambda k: s.rolling(k, min_periods=1).mean()
    r3, r6, r10, r25 = roll(3), roll(6), roll(10), roll(25)
    b = np.log1p(r3.fillna(r6).fillna(r10).fillna(r25))
    ls = np.log1p(s)
    out = pd.DataFrame(index=s.index)
    out["b"] = b
    out["m10"] = np.log1p(r10) - b
    out["m25"] = np.log1p(r25) - b
    out["last"] = ls.ffill(limit=25) - b
    out["d5"] = b - b.shift(5)
    out["d10"] = b - b.shift(10)
    out["sd10"] = ls.rolling(10, min_periods=3).std()
    known = s.notna()
    out["stale"] = s.index - pd.Series(np.where(known, s.index, np.nan), index=s.index).ffill()
    out["nk25"] = known.astype(float).rolling(25, min_periods=1).sum()
    out.loc[out.stale > 25, :] = np.nan
    return out


def fc_build(panel, meta_r, rec, ref, origins=None, need_target=True, strict=False):
    ref.before = meta_r["day"] if strict else None
    try:
        return _fc_build(panel, meta_r, rec, ref, origins, need_target)
    finally:
        ref.before = None


def _fc_build(panel, meta_r, rec, ref, origins, need_target):
    hs = {c: history_stats(panel[c]) for c in CAMS if panel[c].notna().any()}
    if not hs:
        return pd.DataFrame()
    stack = {k: pd.concat({c: hs[c][k] for c in hs}, axis=1) for k in ["d5", "d10", "m10", "m25"]}
    day, wd = meta_r["day"], meta_r["weekday"]
    tau_all = warp(panel.index.values, day)
    dev = {}
    for c in hs:
        j = CAMS.index(c)
        lv = ref.level(j, wd, tau_all, exclude=rec, same_wd=True)
        if not np.isfinite(lv).any():
            lv = ref.level(j, wd, tau_all, exclude=rec)
        dev[c] = pd.Series(np.log1p(panel[c].values) - lv, index=panel.index)
    dev = pd.DataFrame(dev)
    b60, b20 = dev.rolling(60, min_periods=10).mean(), dev.rolling(20, min_periods=5).mean()
    xb60, xb20 = b60.mean(axis=1), b20.mean(axis=1)
    frames = []
    for c, h in hs.items():
        if origins is None:
            N = panel.index.values[(h.b.notna() & (h.stale <= 10)).values]
        else:
            N = np.asarray(origins.get(c, []), dtype=int)
        if len(N) == 0:
            continue
        n = np.repeat(N, len(HORIZONS))
        hh = np.tile(HORIZONS, len(N))
        t = n + hh
        hn = h.reindex(n)
        df = pd.DataFrame({"unit": c, "now": n, "h": hh, "t": t, "is_fri": float(wd == "Fri")})
        for k in ["b", "m10", "m25", "last", "d5", "d10", "sd10", "stale", "nk25"]:
            df[k] = hn[k].values
        for k in ["d5", "d10", "m10", "m25"]:
            S = stack[k].reindex(n)
            own = S[c].values
            ok = np.isfinite(own)
            num = S.sum(axis=1, min_count=1).values - np.where(ok, own, 0)
            den = S.notna().sum(axis=1).values - ok
            with np.errstate(all="ignore"):
                df[f"x_{k}"] = np.where(den > 0, num / den, np.nan)
        for k, v in time_feats(t, day, "t_").items():
            df[k] = v
        for k, v in time_feats(n, day, "n_").items():
            df[k] = v
        ci, tn, tt = CAMS.index(c), df.n_tau.values, df.t_tau.values
        df["ref_cam_wd"] = ref.delta(ci, wd, tn, tt, exclude=rec, same_wd=True)
        df["ref_cam"] = ref.delta(ci, wd, tn, tt, exclude=rec)
        df["ref_glob_wd"] = ref.delta(ci, wd, tn, tt, exclude=rec, same_wd=True, use_global=True)
        df["ref_glob"] = ref.delta(ci, wd, tn, tt, exclude=rec, use_global=True)
        df["ref_best"] = df.ref_cam_wd.fillna(df.ref_cam).fillna(df.ref_glob_wd).fillna(df.ref_glob)
        df["lvl_dev"] = df.b.values - ref.level(ci, wd, tn, exclude=rec)
        df["ref_gap"] = ref.level(ci, wd, tt, exclude=rec) - df.b.values
        df["busy60"], df["busy20"] = b60[c].reindex(n).values, b20[c].reindex(n).values
        df["x_busy60"], df["x_busy20"] = xb60.reindex(n).values, xb20.reindex(n).values
        df["ref_slope"] = ref.delta(ci, wd, tt - 3, tt + 3, exclude=rec, same_wd=True)
        ln_wd = ref.level(ci, wd, tn, exclude=rec, same_wd=True)
        df["lvl_dev_wd"] = df.b.values - ln_wd
        df["ref_gap_wd"] = ref.level(ci, wd, tt, exclude=rec, same_wd=True) - df.b.values
        df["ref_slope_n"] = ref.delta(ci, wd, tn - 3, tn + 3, exclude=rec, same_wd=True)
        df["ref_max_ahead"] = np.max(np.vstack([ref.level(ci, wd, tn + k, exclude=rec, same_wd=True)
                                                for k in range(0, 16, 3)]), axis=0) - ln_wd
        if need_target:
            df["y"] = np.log1p(panel[c].reindex(t).values) - df.b.values
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


WD_FEATS = ["ref_cam_wd", "ref_glob_wd", "ref_gap_wd", "lvl_dev_wd", "ref_slope", "ref_slope_n", "ref_max_ahead",
            "busy60", "busy20", "x_busy60", "x_busy20"]


# ============================================================================ cross-camera model
CROSS_PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40,
                    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3.0,
                    verbose=-1, num_threads=-1)


def cross_frame(panel, meta_r, feat_cams, mu):
    lv = np.log1p(panel[feat_cams])
    sm5 = np.log1p(panel[feat_cams].rolling(5, center=True, min_periods=1).mean())
    sm15 = np.log1p(panel[feat_cams].rolling(15, center=True, min_periods=1).mean())
    a = (sm5 - mu[feat_cams]).mean(axis=1)
    X = pd.DataFrame(index=panel.index)
    X["a"] = a
    X["a15"] = (sm15 - mu[feat_cams]).mean(axis=1) - a
    X["n_vis"] = lv.notna().sum(axis=1)
    for c in feat_cams:
        X[f"r_{c}"] = lv[c] - mu[c] - a
        X[f"s_{c}"] = sm5[c] - mu[c] - a
    for k, v in time_feats(panel.index.values, meta_r["day"]).items():
        X[k] = v
    X["is_fri"] = float(meta_r["weekday"] == "Fri")
    return X


class CrossModel:
    def __init__(self, target, feat_cams, mu, rounds=600):
        self.c, self.fc, self.mu, self.rounds = target, [f for f in feat_cams if f != target], mu, rounds

    def fit(self, panels, meta):
        Xs, ys = [], []
        for r, p in panels.items():
            if p[self.c].notna().sum() < 10:
                continue
            X = cross_frame(p, meta[r], self.fc, self.mu)
            y = np.log1p(p[self.c]) - self.mu[self.c] - X.a
            ok = y.notna() & X.a.notna()
            Xs.append(X[ok])
            ys.append(y[ok])
        X, y = pd.concat(Xs), pd.concat(ys)
        self.cols = list(X.columns)
        self.model = lgb.train(dict(CROSS_PARAMS, seed=0), lgb.Dataset(X, y), self.rounds)
        return self

    def predict(self, panel, meta_r):
        X = cross_frame(panel, meta_r, self.fc, self.mu)
        return pd.Series(np.expm1(self.model.predict(X[self.cols]) + self.mu[self.c] + X.a.values), index=panel.index)


class SubsetCache:
    def __init__(self, panels, meta, mu, rounds=600):
        self.P, self.meta, self.mu, self.rounds, self.cache = panels, meta, mu, rounds, {}

    def get(self, target, feats):
        key = (target, tuple(sorted(feats)))
        if key not in self.cache:
            self.cache[key] = CrossModel(target, list(key[1]), self.mu, self.rounds).fit(self.P, self.meta)
        return self.cache[key]


def allowed_feats(target, panel, exclude=()):
    pool = BASE if target in BASE else CAMS
    return [c for c in pool if c != target and c not in exclude and panel[c].notna().any()]


def predict_by_subset(cache, target, panel, meta_r, minutes, exclude=()):
    cand = allowed_feats(target, panel, exclude)
    out = pd.Series(np.nan, index=minutes, dtype=float)
    if not cand or len(minutes) == 0:
        return out
    vis = panel.loc[minutes, cand].notna()
    keys = vis.apply(lambda r: tuple(c for c in cand if r[c]), axis=1)
    for k, idx in keys.groupby(keys).groups.items():
        if k:
            out.loc[idx] = cache.get(target, list(k)).predict(panel, meta_r).reindex(idx).values
    return out


# ============================================================================ missing gaps
def gap_runs(mins):
    mins = np.sort(np.asarray(mins))
    return np.split(mins, np.where(np.diff(mins) > 1)[0] + 1) if len(mins) else []


def _edge(series, gap, side, k=3, maxdist=10):
    w = series.loc[gap[0] - maxdist: gap[0] - 1].dropna().iloc[-k:] if side < 0 else \
        series.loc[gap[-1] + 1: gap[-1] + maxdist].dropna().iloc[:k]
    return (float(w.mean()), float(w.index.values.mean())) if len(w) else (np.nan, np.nan)


def fill_gap(series_obs, est, g):
    ls, le = np.log1p(series_obs), np.log1p(est)
    res = ls - le
    vl, tl = _edge(ls, g, -1)
    vr, tr = _edge(ls, g, +1)
    rl, _ = _edge(res, g, -1)
    rr, _ = _edge(res, g, +1)
    rows = []
    for m in g:
        if np.isfinite(vl) and np.isfinite(vr):
            a = (m - tl) / (tr - tl)
            lin = vl + a * (vr - vl)
            rint = rl + a * (rr - rl) if np.isfinite(rl) and np.isfinite(rr) else np.nanmean([rl, rr])
        else:
            lin = vl if np.isfinite(vl) else vr
            rint = rl if np.isfinite(rl) else rr
        x = le.get(m, np.nan) + (rint if np.isfinite(rint) else 0.0)
        rows.append((m, np.expm1(lin), np.expm1(x)))
    return pd.DataFrame(rows, columns=["minute_of_day", "lin", "xres"]).set_index("minute_of_day")


def predict_gaps(cache, target, panel, meta_r, gap_minutes, exclude=()):
    frames = []
    cand = allowed_feats(target, panel, exclude)
    for g in gap_runs(gap_minutes):
        lo, hi = g[0] - 10, g[-1] + 10
        ing = panel.loc[g[0]:g[-1], cand].notna().mean()
        edges = pd.concat([panel.loc[lo:g[0] - 1, cand], panel.loc[g[-1] + 1:hi, cand]]).notna().mean()
        feats = [c for c in cand if ing[c] >= 0.6 and edges[c] >= 0.5] or [c for c in cand if ing[c] > 0]
        est = cache.get(target, feats).predict(panel, meta_r).loc[lo:hi] if feats else \
            pd.Series(np.nan, index=panel.loc[lo:hi].index)
        frames.append(fill_gap(panel.loc[lo:hi, target], est, g))
    return pd.concat(frames) if frames else pd.DataFrame(columns=["lin", "xres"])


# ============================================================================ pipeline base
DEFAULT = dict(fc_rounds=1200, fc_seeds=(0, 1), fc_obj="l1", cross_rounds=600,
               miss_w=0.7, miss_line=True, miss_mix=(0.55, 0.45, 0.0), hid_nb_w=0.0, hid_typ_w=0.2, hf_w=0.6, hidden_smooth=9,
               strict_ref=True, fc_weight="sqrt", im_shrink=0.0, same_day_w=4.0, xgb_seeds=(0, 1, 2), cat_seeds=(), gate_a=0.5, gate_beta=1.0, lvl_seeds=(), lvl_w=0.5, drop_wd=False)


class Pipeline:
    def __init__(self, panels, meta, cfg=None):
        self.P, self.meta = panels, meta
        self.cfg = dict(DEFAULT, **(cfg or {}))
        self.ref = RefCurves(panels, meta)
        self.mu = pd.concat([np.log1p(p) for p in panels.values()]).mean()
        self.cache = SubsetCache(panels, meta, self.mu, rounds=self.cfg["cross_rounds"])
        self.feats = [f for f in FC_FEATS if not (self.cfg["drop_wd"] and f in WD_FEATS)]
        self.models = None
        self.gap_model = None