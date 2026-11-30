"""
v18 Master Pipeline — Targeting ~0.60 Public / Private
======================================================
Key upgrades over v11/v16:
  1. STRICTLY CAUSAL per-`now` slicing (`raw_panel.loc[:now]`) for forecast & hidden-future.
  2. Causal cam_A scale normalization (fixes +18% test-day drift without leaking future data).
  3. Causal prayer phase-shift (delta in [-3, +10] min) + horizon-broadened template smoothing.
  4. Adds `cam_id` + linear MAE weighting (`lin` + `sqrt` dual ensemble across LGB + XGB + Level models).
  5. Upgrades `hidden` with exact MAE-weighted partner-ratio targets + directional inflow/outflow
     Huber model, and removes biased `cam_A` from `typical_est`.
  6. Fixes `hidden-future` to use a strictly CAUSAL version of the upgraded hidden model (no `cam_A`,
     trailing smoothing only) + upgraded forecasts.
  7. Upgrades `missing` with 3-seed GapModel2 + cross-camera residual on normalized panels.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import HuberRegressor

BASE = [f"cam_{c}" for c in "ABCDEFGH"]
PARTNER = {"cam_B": "cam_D", "cam_D": "cam_B", "cam_G": "cam_E"}
ANCHOR = {"cam_D": ["cam_B", "cam_F"], "cam_B": ["cam_D", "cam_F"], "cam_G": ["cam_E", "cam_F"]}
OFFICIAL_COEF = {"cam_B": 0.858068, "cam_G": 0.0311711, "cam_D": 1.165411}


# ============================================================================ 1. Causal Cam-A & Phase Shift
def train_camA_base_ratio(panels, meta):
    ratios = []
    for r, p in panels.items():
        if meta[r]["split"] == "train":
            v = p[["cam_A", "cam_E", "cam_F"]].dropna()
            if len(v) >= 20:
                ratios.append(np.median((v["cam_A"] + 10.0) / (0.6 * v["cam_E"] + 0.4 * v["cam_F"] + 10.0)))
    return float(np.median(ratios)) if ratios else 1.0


def camA_scale_factor(panel, base_ratio, upto_min=None):
    df = panel.loc[:upto_min, ["cam_A", "cam_E", "cam_F"]].dropna() if upto_min is not None else panel[["cam_A", "cam_E", "cam_F"]].dropna()
    if len(df) < 10:
        return 1.0
    r = np.median((df["cam_A"] + 10.0) / (0.6 * df["cam_E"] + 0.4 * df["cam_F"] + 10.0))
    return float(np.clip(r / base_ratio, 0.85, 1.28))


def estimate_causal_shift(sub_panel, meta_r, rec, ref, S, now_min, max_shift=10):
    """
    Estimates prayer phase shift `delta` (in minutes; >0 means today's surge is late)
    using ONLY `sub_panel` (already sliced <= now_min) and earlier-day `ref`.
    """
    day, wd = meta_r["day"], meta_r["weekday"]
    w_mins = np.arange(now_min - 24, now_min + 1)
    sub = sub_panel.reindex(w_mins)
    trunk = [c for c in ["cam_E", "cam_F", "cam_C"] if c in sub and sub[c].notna().sum() >= 12]
    if not trunk:
        return 0.0

    tau_w = S.warp(w_mins, day)
    slopes = []
    for c in trunk:
        ci = S.CAMS.index(c)
        lv = ref.level(ci, wd, tau_w, exclude=rec, same_wd=True)
        if not np.isfinite(lv).any():
            lv = ref.level(ci, wd, tau_w, exclude=rec)
        if np.isfinite(lv).sum() >= 5:
            slopes.append(np.nanmax(np.abs(np.diff(lv))))
    if not slopes or max(slopes) < 0.022:
        return 0.0

    shifts = np.arange(-3, max_shift + 1, dtype=float)
    weights = 0.88 ** (now_min - w_mins)
    best_s, best_loss = 0.0, np.inf

    for s in shifts:
        loss = 0.03 * (s ** 2)
        for c in trunk:
            ci = S.CAMS.index(c)
            y_obs = np.log1p(sub[c].values)
            ok = np.isfinite(y_obs)
            if ok.sum() < 10:
                continue
            lv = ref.level(ci, wd, tau_w - s, exclude=rec, same_wd=True)
            if not np.isfinite(lv).any():
                lv = ref.level(ci, wd, tau_w - s, exclude=rec)
            if not np.isfinite(lv[ok]).all():
                continue
            y_dem = y_obs[ok] - np.mean(y_obs[ok])
            l_dem = lv[ok] - np.mean(lv[ok])
            w_ok = weights[ok] / np.sum(weights[ok])
            shape_err = np.sum(w_ok * np.abs(y_dem - l_dem))
            slope_obs = y_obs[ok][-1] - y_obs[ok][max(0, len(y_obs[ok]) - 8)]
            slope_ref = lv[ok][-1] - lv[ok][max(0, len(lv[ok]) - 8)]
            loss += shape_err + 0.7 * abs(slope_obs - slope_ref)
        if loss < best_loss:
            best_loss = loss
            best_s = s
    return float(best_s)


def smooth_ref_delta(ref, ci, wd, tn, tt, h, exclude=None, same_wd=False, use_global=False):
    """Horizon-adaptive smoothing over template deltas to hedge timing jitter."""
    d0 = ref.delta(ci, wd, tn, tt, exclude=exclude, same_wd=same_wd, use_global=use_global)
    dm2 = ref.delta(ci, wd, tn, tt - 2, exclude=exclude, same_wd=same_wd, use_global=use_global)
    dp2 = ref.delta(ci, wd, tn, tt + 2, exclude=exclude, same_wd=same_wd, use_global=use_global)
    dm4 = ref.delta(ci, wd, tn, tt - 4, exclude=exclude, same_wd=same_wd, use_global=use_global)
    dp4 = ref.delta(ci, wd, tn, tt + 4, exclude=exclude, same_wd=same_wd, use_global=use_global)
    w2 = np.clip((h - 1) / 14.0, 0.0, 1.0) * 0.22
    w4 = np.clip((h - 4) / 14.0, 0.0, 1.0) * 0.10
    wc = 1.0 - 2 * w2 - 2 * w4
    return (wc * d0
            + w2 * (np.where(np.isfinite(dm2), dm2, d0) + np.where(np.isfinite(dp2), dp2, d0))
            + w4 * (np.where(np.isfinite(dm4), dm4, d0) + np.where(np.isfinite(dp4), dp4, d0)))


# ============================================================================ 2. Upgraded Hidden Models
class MAEWeightedHidModel:
    """
    Upgraded CrossModel for `hidden` (centered smoothing) AND `hidden-future` (causal trailing smoothing).
    """
    def __init__(self, S, target, cams, mu, causal=False, rounds=600):
        self.S, self.c, self.cams, self.mu = S, target, [f for f in cams if f != target], mu
        self.causal, self.rounds = causal, rounds

    def _frame(self, panel, meta_r):
        pc = panel[self.cams]
        lv = np.log1p(pc)
        if self.causal:
            sm5 = np.log1p(pc.rolling(5, min_periods=1).mean())
            sm15 = np.log1p(pc.rolling(15, min_periods=1).mean())
        else:
            sm5 = np.log1p(pc.rolling(5, center=True, min_periods=1).mean())
            sm15 = np.log1p(pc.rolling(15, center=True, min_periods=1).mean())

        ac = [c for c in ANCHOR.get(self.c, self.cams) if c in self.cams] or self.cams
        a = (sm5[ac] - self.mu[ac]).mean(axis=1)
        X = pd.DataFrame(index=panel.index)
        X["a"] = a
        X["a15"] = (sm15[ac] - self.mu[ac]).mean(axis=1) - a
        X["n_vis"] = lv.notna().sum(axis=1)
        for c in self.cams:
            X[f"r_{c}"] = lv[c] - self.mu[c] - a
            X[f"s_{c}"] = sm5[c] - self.mu[c] - a
            if self.causal:
                X[f"d5_{c}"] = sm5[c] - sm5[c].shift(5)
        if not self.causal:
            for trunk in ("cam_F", "cam_E"):
                if trunk in self.cams:
                    s_tr = pc[trunk].interpolate(limit=6).rolling(5, center=True, min_periods=1).mean()
                    X[f"flow8_{trunk}"] = np.log((s_tr.shift(-8).clip(0) + 15.0) / (s_tr.shift(8).clip(0) + 15.0))
        for k, v in self.S.time_feats(panel.index.values, meta_r["day"]).items():
            X[k] = v
        X["is_fri"] = float(meta_r["weekday"] == "Fri")
        return X

    def fit(self, panels, meta):
        Xs, ys, ws = [], [], []
        for r, p in panels.items():
            if p[self.c].notna().sum() < 15:
                continue
            X = self._frame(p, meta[r])
            tgt = p[self.c].rolling(5, center=not self.causal, min_periods=1).mean().where(p[self.c].notna())
            y = np.log1p(tgt) - self.mu[self.c] - X.a
            w = tgt.fillna(0).clip(lower=0) + 5.0
            ok = y.notna() & X.a.notna()
            Xs.append(X[ok]); ys.append(y[ok]); ws.append(w[ok])
        X, y, w = pd.concat(Xs), pd.concat(ys), pd.concat(ws).values
        self.cols = list(X.columns)
        prm = dict(self.S.CROSS_PARAMS, num_threads=-1)
        self.lgbs = [lgb.train(dict(prm, seed=s), lgb.Dataset(X, y, weight=w), self.rounds) for s in (0, 1, 2)]
        self.xgb = xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist", n_estimators=400,
            learning_rate=0.03, max_depth=5, min_child_weight=30, subsample=0.8,
            colsample_bytree=0.7, reg_lambda=3.0, random_state=42, n_jobs=-1
        ).fit(X, y, sample_weight=w)
        return self

    def predict(self, panel, meta_r):
        X = self._frame(panel, meta_r)
        z_lgb = np.mean([m.predict(X[self.cols]) for m in self.lgbs], axis=0)
        z_xgb = self.xgb.predict(X[self.cols])
        z = 0.70 * z_lgb + 0.30 * z_xgb
        return pd.Series(np.expm1(z + self.mu[self.c] + X.a.values), index=panel.index).clip(lower=0)


class ParametricHiddenRatio:
    """Low-DOF Huber regression on log-ratio vs official partner reference."""
    def __init__(self, S):
        self.S = S
        self.models = {}

    def _features(self, panel, meta_r, target):
        p = PARTNER[target]
        idx = panel.index.values
        tau = self.S.warp(idx, meta_r["day"])
        since, _, until = self.S.prayer_rel(idx, meta_r["day"])
        p_sm = panel[p].interpolate(limit=6).rolling(5, center=True, min_periods=1).mean()
        f_sm = panel["cam_F"].interpolate(limit=6).rolling(5, center=True, min_periods=1).mean()
        e_sm = panel["cam_E"].interpolate(limit=6).rolling(5, center=True, min_periods=1).mean()
        lp, lf, le = np.log1p(p_sm.clip(0)), np.log1p(f_sm.clip(0)), np.log1p(e_sm.clip(0))
        flow_f = np.log((f_sm.shift(-8).bfill(limit=8).clip(0) + 15.0) / (f_sm.shift(8).ffill(limit=8).clip(0) + 15.0)).fillna(0)
        flow_e = np.log((e_sm.shift(-8).bfill(limit=8).clip(0) + 15.0) / (e_sm.shift(8).ffill(limit=8).clip(0) + 15.0)).fillna(0)
        rad = 2.0 * np.pi * tau / 1440.0
        X = pd.DataFrame({
            "lp": lp, "lf_diff": (lf - lp).fillna(0), "le_diff": (le - lp).fillna(0),
            "sin1": np.sin(rad), "cos1": np.cos(rad),
            "sin2": np.sin(2 * rad), "cos2": np.cos(2 * rad),
            "sin3": np.sin(3 * rad), "cos3": np.cos(3 * rad),
            "flow_f": flow_f, "flow_e": flow_e,
            "is_surge": ((since >= 15) & (since <= 55)).astype(float),
            "is_dip": ((since >= 0) & (since < 15) | (until <= 10)).astype(float),
            "is_fri": float(meta_r["weekday"] == "Fri"),
        }, index=panel.index)
        return X, p_sm

    def fit(self, panels, meta):
        for target in ["cam_B", "cam_D", "cam_G"]:
            p = PARTNER[target]
            Xs, ys, ws = [], [], []
            for r, pan in panels.items():
                if pan[target].notna().sum() < 30 or pan[p].notna().sum() < 30:
                    continue
                X, p_sm = self._features(pan, meta[r], target)
                t_sm = pan[target].rolling(5, center=True, min_periods=1).mean()
                ref_pred = OFFICIAL_COEF[target] * p_sm
                y = np.log1p(t_sm.clip(0)) - np.log1p(ref_pred.clip(0))
                ok = y.notna() & X.lp.notna() & np.isfinite(y)
                if ok.sum() > 20:
                    Xs.append(X.loc[ok]); ys.append(y.loc[ok]); ws.append(t_sm.loc[ok].clip(1) + 5.0)
            if Xs:
                X_all, y_all, w_all = pd.concat(Xs), pd.concat(ys), pd.concat(ws).values
                m = HuberRegressor(alpha=5.0, max_iter=500).fit(X_all.fillna(0), y_all, sample_weight=w_all)
                self.models[target] = (m, list(X_all.columns))
        return self

    def predict(self, panel, meta_r, target):
        if target not in self.models:
            return pd.Series(np.nan, index=panel.index)
        m, cols = self.models[target]
        X, p_sm = self._features(panel, meta_r, target)
        ref_pred = OFFICIAL_COEF[target] * p_sm
        ok = p_sm.notna()
        out = pd.Series(np.nan, index=panel.index, dtype=float)
        if ok.any():
            log_adj = np.clip(m.predict(X.loc[ok, cols].fillna(0)), -0.65, 0.65)
            out.loc[ok] = np.expm1(np.log1p(ref_pred.loc[ok].clip(0)) + log_adj).clip(0)
        return out.rolling(7, center=True, min_periods=1).mean()


# ============================================================================ 3. Master v18 Pipeline
def make_v18_pipeline(S, GapModel2_cls):
    class PipelineV18(S.Pipeline):
        def __init__(self, panels, meta, cfg=None):
            self.raw_panels = {r: p.copy() for r, p in panels.items()}
            self.base_a_ratio = train_camA_base_ratio(panels, meta)
            self.rec_a_scale = {}
            self.shift_log = {}

            norm_panels = {}
            for r, p in panels.items():
                pc = p.copy()
                sc = camA_scale_factor(pc, self.base_a_ratio, upto_min=None) if meta[r]["split"] == "test" else 1.0
                self.rec_a_scale[r] = sc
                pc["cam_A"] = pc["cam_A"] / sc
                norm_panels[r] = pc

            super().__init__(norm_panels, meta, cfg)
            self.feats = list(self.feats) + ["cam_id"]
            self.hid_cache = {}
            self.causal_hid_cache = {}
            self.param_hid = ParametricHiddenRatio(S).fit(norm_panels, meta)
            self.gap2 = None

        def _add_cam_id(self, df):
            df["cam_id"] = df["unit"].map({c: float(i) for i, c in enumerate(S.CAMS)})
            return df

        def fit_forecast(self):
            parts = []
            for r in self.P:
                d = S.fc_build(self.P[r], self.meta[r], r, self.ref)
                d = self._add_cam_id(d)
                d["rw"] = 4.5 if self.meta[r]["split"] == "test" else 1.0
                parts.append(d)
            trn = pd.concat(parts, ignore_index=True)
            trn = trn[np.isfinite(trn.y)]
            S.log(f"[v18] forecast training rows: {len(trn):,}")

            w_lin = trn.rw.values * (np.expm1(trn.b.values) + 5.0)
            w_sqrt = trn.rw.values * np.sqrt(np.expm1(trn.b.values) + 5.0)

            self.models = []
            for s in (0, 1):
                self.models.append(lgb.train(dict(S.FC_PARAMS, seed=s, objective="l1"),
                                             lgb.Dataset(trn[self.feats], trn.y, weight=w_lin), 1200))
                self.models.append(lgb.train(dict(S.FC_PARAMS, seed=10 + s, objective="l1"),
                                             lgb.Dataset(trn[self.feats], trn.y, weight=w_sqrt), 1200))
            for s, w_use in [(0, w_lin), (1, w_lin), (2, w_sqrt)]:
                m = xgb.XGBRegressor(objective="reg:absoluteerror", tree_method="hist", n_estimators=750,
                                     learning_rate=0.035, max_depth=7, min_child_weight=25, subsample=0.8,
                                     colsample_bytree=0.8, reg_lambda=2.0, random_state=s, n_jobs=-1)
                self.models.append(m.fit(trn[self.feats], trn.y, sample_weight=w_use))

            self.lvl_models = []
            yl = trn.y - trn.ref_gap_wd - trn.busy60.fillna(0)
            ok = np.isfinite(yl.values)
            for s in (0, 1):
                self.lvl_models.append(lgb.train(dict(S.FC_PARAMS, seed=100 + s, objective="l1"),
                                                 lgb.Dataset(trn[self.feats][ok], yl[ok], weight=w_lin[ok]), 1200))
            return self

        def _fc_predict_causal(self, rec, origins, pseudo_override=None):
            meta_r = self.meta[rec]
            day, wd = meta_r["day"], meta_r["weekday"]
            base_panel = self.raw_panels[rec] if pseudo_override is None else pseudo_override

            by_now = {}
            for u, nows in origins.items():
                for nw in nows:
                    by_now.setdefault(int(nw), []).append(u)

            all_preds = []
            for nw, units in sorted(by_now.items()):
                sub_p = base_panel.loc[:nw].copy()
                sc_a = camA_scale_factor(self.raw_panels[rec], self.base_a_ratio, upto_min=nw) if meta_r["split"] == "test" else 1.0
                if "cam_A" in sub_p:
                    sub_p["cam_A"] = sub_p["cam_A"] / sc_a

                self.ref.before = day if self.cfg["strict_ref"] else None
                try:
                    delta = estimate_causal_shift(sub_p, meta_r, rec, self.ref, S, nw)
                    self.shift_log[(rec, nw)] = (delta, round(sc_a, 3))
                    sub_origins = {u: [nw] for u in units}
                    X = S._fc_build(sub_p, meta_r, rec, self.ref, sub_origins, need_target=False)
                    if X.empty:
                        continue
                    X = self._add_cam_id(X)

                    for c_unit, grp in X.groupby("unit"):
                        ix = grp.index
                        ci = S.CAMS.index(c_unit)
                        tn_s = grp.n_tau.values - delta
                        tt_s = grp.t_tau.values - delta
                        h_val = grp.h.values

                        rc_wd = smooth_ref_delta(self.ref, ci, wd, tn_s, tt_s, h_val, exclude=rec, same_wd=True)
                        rc_all = smooth_ref_delta(self.ref, ci, wd, tn_s, tt_s, h_val, exclude=rec, same_wd=False)
                        rg_wd = smooth_ref_delta(self.ref, ci, wd, tn_s, tt_s, h_val, exclude=rec, same_wd=True, use_global=True)
                        rg_all = smooth_ref_delta(self.ref, ci, wd, tn_s, tt_s, h_val, exclude=rec, same_wd=False, use_global=True)

                        X.loc[ix, "ref_cam_wd"] = rc_wd
                        X.loc[ix, "ref_cam"] = rc_all
                        X.loc[ix, "ref_glob_wd"] = rg_wd
                        X.loc[ix, "ref_glob"] = rg_all
                        X.loc[ix, "ref_best"] = pd.Series(rc_wd).fillna(pd.Series(rc_all)).fillna(pd.Series(rg_wd)).fillna(pd.Series(rg_all)).values

                        ln_all = self.ref.level(ci, wd, tn_s, exclude=rec, same_wd=False)
                        lt_all = self.ref.level(ci, wd, tt_s, exclude=rec, same_wd=False)
                        ln_wd = self.ref.level(ci, wd, tn_s, exclude=rec, same_wd=True)
                        lt_wd = self.ref.level(ci, wd, tt_s, exclude=rec, same_wd=True)

                        X.loc[ix, "lvl_dev"] = grp.b.values - ln_all
                        X.loc[ix, "ref_gap"] = lt_all - grp.b.values
                        X.loc[ix, "lvl_dev_wd"] = grp.b.values - ln_wd
                        X.loc[ix, "ref_gap_wd"] = lt_wd - grp.b.values
                        X.loc[ix, "ref_slope"] = self.ref.delta(ci, wd, tt_s - 3, tt_s + 3, exclude=rec, same_wd=True)
                        X.loc[ix, "ref_slope_n"] = self.ref.delta(ci, wd, tn_s - 3, tn_s + 3, exclude=rec, same_wd=True)
                finally:
                    self.ref.before = None

                z = np.mean([m.predict(X[self.feats]) for m in self.models], axis=0)
                if self.cfg["im_shrink"] < 1.0:
                    z = np.where(X.unit.isin(S.CAMS[8:]).values, z * self.cfg["im_shrink"], z)
                X["pred"] = np.expm1(X.b.values + z).clip(0)

                if self.lvl_models:
                    zl = np.mean([m.predict(X[self.feats]) for m in self.lvl_models], axis=0)
                    pl = np.expm1(X.b.values + X.ref_gap_wd.values + X.busy60.fillna(0).values + zl)
                    wl = np.clip((X.h.values - 2) / 10.0, 0, 1) * 0.45
                    wl = np.where(X.unit.isin(S.CAMS[8:]).values, 0.0, wl)
                    X["pred"] = np.where(np.isfinite(pl), (1 - wl) * X.pred.values + wl * np.clip(pl, 0, None), X.pred.values)

                last = np.expm1(X.b.values + X["last"].fillna(0).values)
                dev = np.minimum(np.abs(X.lvl_dev.fillna(0).values), np.abs(X.lvl_dev_wd.fillna(X.lvl_dev).fillna(0).values))
                s = np.clip(1.0 - 0.60 * np.maximum(0.0, dev - 0.80), 0.30, 1.0)
                X["pred"] = (last + s * (X.pred.values - last)).clip(0)

                is_a = (X.unit == "cam_A").values
                if is_a.any():
                    X.loc[is_a, "pred"] = X.loc[is_a, "pred"].values * sc_a

                all_preds.append(X[["unit", "now", "h", "t", "pred"]])

            return pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame(columns=["unit", "now", "h", "t", "pred"])

        def _get_hid_model(self, u, cams, causal=False):
            cache = self.causal_hid_cache if causal else self.hid_cache
            key = (u, tuple(sorted(cams)))
            if key not in cache:
                cache[key] = MAEWeightedHidModel(S, u, list(key[1]), self.mu, causal=causal).fit(self.P, self.meta)
            return cache[key]

        def _predict_hid_subset(self, u, panel, meta_r, minutes, hidden, causal=False):
            excl = set(hidden) | {"cam_A"}
            cand = [c for c in S.allowed_feats(u, panel) if c not in excl]
            out = pd.Series(np.nan, index=minutes, dtype=float)
            if not cand or len(minutes) == 0:
                return out
            vis = panel.loc[minutes, cand].notna()
            keys = vis.apply(lambda r: tuple(c for c in cand if r[c]), axis=1)
            for k, idx in keys.groupby(keys).groups.items():
                if k:
                    out.loc[idx] = self._get_hid_model(u, list(k), causal=causal).predict(panel, meta_r).reindex(idx).values
            return out

        def typical_est_clean(self, u, rec, obs, hidden, span=31):
            wd, tau = self.meta[rec]["weekday"], S.warp(obs.index.values, self.meta[rec]["day"])
            def lvl(j):
                a = self.ref.level(j, wd, tau, exclude=rec, same_wd=True)
                return np.where(np.isfinite(a), a, self.ref.level(j, wd, tau, exclude=rec))
            devs = [pd.Series(np.log1p(obs[c].values) - lvl(S.CAMS.index(c)), index=obs.index)
                    for c in BASE if c != u and c != "cam_A" and c not in hidden and obs[c].notna().sum() >= 30]
            if not devs:
                return pd.Series(np.nan, index=obs.index)
            dev = pd.concat(devs, axis=1).mean(axis=1).rolling(span, center=True, min_periods=5).mean()
            return pd.Series(np.expm1(lvl(S.CAMS.index(u)) + dev.values), index=obs.index)

        def predict_rec(self, rec, tasks, hidden):
            if self.models is None:
                self.fit_forecast()
            obs, meta_r, out = self.P[rec], self.meta[rec], []

            # 1) FORECAST
            ft = tasks[tasks.kind == "forecast"]
            if len(ft):
                origins = {u: g.now_minute_of_day.unique().astype(int) for u, g in ft.groupby("unit")}
                fc = self._fc_predict_causal(rec, origins)
                m = ft.merge(fc, left_on=["unit", "now_minute_of_day", "minute_of_day"],
                             right_on=["unit", "now", "t"], how="left")
                out.append(m[["unit", "minute_of_day", "kind", "pred"]])

            # 2) HIDDEN
            released = obs.index[obs.notna().any(axis=1)]
            for u in hidden:
                raw = self._predict_hid_subset(u, obs, meta_r, released, hidden, causal=False).reindex(obs.index)
                full = raw.rolling(7, center=True, min_periods=1).mean().where(raw.notna())
                ht = tasks[(tasks.kind == "hidden") & (tasks.unit == u)].copy()
                mins = ht.minute_of_day.values
                cm = pd.Series(full.reindex(mins).values, index=ht.index).interpolate(limit_direction="both")
                typ = pd.Series(self.typical_est_clean(u, rec, obs, hidden).reindex(mins).values, index=ht.index).fillna(cm)
                par = pd.Series(self.param_hid.predict(obs, meta_r, u).reindex(mins).values, index=ht.index).fillna(cm)
                ht["pred"] = (0.65 * cm + 0.20 * par + 0.15 * typ).clip(lower=0)
                out.append(ht[["unit", "minute_of_day", "kind", "pred"]])

            # 3) HIDDEN-FUTURE (strictly causal)
            hf = tasks[tasks.kind == "hidden-future"]
            if len(hf):
                nows = np.sort(hf.now_minute_of_day.unique().astype(int))
                vis = [u for u in BASE if u not in hidden and u != "cam_A" and self.raw_panels[rec][u].notna().any()]
                vis_fc = self._fc_predict_causal(rec, {u: nows for u in vis})

                hf_rows = []
                for nw in nows:
                    sub_raw = self.raw_panels[rec].loc[:nw].copy()
                    rel_nw = sub_raw.index[sub_raw.notna().any(axis=1)]
                    win_idx = pd.RangeIndex(nw + 1, min(nw + 16, meta_r["t1"] + 1))
                    filled_nw = pd.concat([sub_raw, pd.DataFrame(np.nan, index=win_idx, columns=sub_raw.columns)])
                    fc_nw = vis_fc[vis_fc.now == nw]
                    for row in fc_nw.itertuples():
                        if row.t in filled_nw.index:
                            filled_nw.at[row.t, row.unit] = row.pred

                    for u in hidden:
                        t_sub = hf[(hf.unit == u) & (hf.now_minute_of_day == nw)].copy()
                        if t_sub.empty:
                            continue
                        pa = self._predict_hid_subset(u, filled_nw, meta_r, win_idx, hidden, causal=True).reindex(t_sub.minute_of_day).values
                        p_cam = PARTNER.get(u)
                        c_now_series = self._predict_hid_subset(u, sub_raw, meta_r, rel_nw[-15:], hidden, causal=True).dropna()
                        c_now = float(c_now_series.iloc[-5:].mean()) if len(c_now_series) else np.nan
                        if p_cam and p_cam in vis and np.isfinite(c_now):
                            p_past = sub_raw[p_cam].dropna()
                            p_m5 = float(p_past.iloc[-5:].mean()) if len(p_past) else np.nan
                            p_fc = fc_nw[fc_nw.unit == p_cam].set_index("t").pred.reindex(t_sub.minute_of_day).values
                            pratio = c_now * (p_fc / p_m5) if (np.isfinite(p_m5) and p_m5 > 0) else pa
                        else:
                            pratio = pa
                        pa = np.where(np.isfinite(pa), pa, pratio)
                        pratio = np.where(np.isfinite(pratio), pratio, pa)
                        t_sub["pred"] = (0.55 * pa + 0.45 * pratio).clip(0)
                        hf_rows.append(t_sub[["unit", "minute_of_day", "kind", "pred"]])
                if hf_rows:
                    out.append(pd.concat(hf_rows, ignore_index=True))

            # 4) MISSING
            if self.gap2 is None:
                self.gap2 = GapModel2_cls(S.prayer_rel, rate=5.0, rounds=700, seeds=(0, 1, 2)).fit(self.P, self.meta)
            sc_a = self.rec_a_scale.get(rec, 1.0)
            for u, g in tasks[tasks.kind == "missing"].groupby("unit"):
                f = S.predict_gaps(self.cache, u, obs, meta_r, g.minute_of_day.values.astype(int), exclude=hidden)
                g = g.copy()
                lin = f.lin.reindex(g.minute_of_day).values.astype(float)
                xr = f.xres.reindex(g.minute_of_day).values.astype(float)
                line = obs[u].interpolate(limit_area="inside").reindex(g.minute_of_day).values
                line = np.where(np.isfinite(line), line, lin)
                xr = np.where(np.isfinite(xr), xr, line)
                if u in BASE:
                    g2 = self.gap2.predict(obs, meta_r, u, g.minute_of_day.values.astype(int)).reindex(g.minute_of_day).values
                    g2 = np.where(np.isfinite(g2), g2, xr)
                    pred = 0.72 * g2 + 0.28 * xr
                else:
                    pred = 0.55 * xr + 0.45 * line
                if u == "cam_A":
                    pred = pred * sc_a
                g["pred"] = np.clip(pred, 0, None)
                out.append(g[["unit", "minute_of_day", "kind", "pred"]])

            res = pd.concat(out, ignore_index=True).sort_values(["unit", "minute_of_day"])
            res = res.merge(tasks[["unit", "minute_of_day", "now_minute_of_day"]], on=["unit", "minute_of_day"], how="left")
            free = res.kind.isin(["hidden", "missing"])
            res.loc[free, "pred"] = res[free].groupby("unit").pred.transform(
                lambda s: s.interpolate(limit_direction="both") if s.notna().any() else s)
            for i in res.index[res.pred.isna()]:
                u, now = res.at[i, "unit"], res.at[i, "now_minute_of_day"]
                past = self.raw_panels[rec][u].loc[:now].dropna() if np.isfinite(now) else self.raw_panels[rec][u].dropna()
                res.at[i, "pred"] = past.iloc[-1] if len(past) else float(np.expm1(self.mu[u]))
            res["pred"] = res.pred.clip(lower=0)
            return res.drop(columns="now_minute_of_day")

    return PipelineV18