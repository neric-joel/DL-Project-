"""Extra gap/word features: a third model's opinion, local context windows, and out-of-fold token deletion propensity."""
import numpy as np, pandas as pd
from asrshift import verifier, score
from common import w8, T

THIRD = {"small": "turbo-lora-mixed", "mixed": "small"}   # own model -> third opinion
MODEL = {"small": "small", "mixed": "turbo-lora-mixed"}
_cache = {}

def committed(m):
    if m not in _cache:
        u = score.load(m)
        _cache[m] = (dict(zip(u.unit_id, [str(h or "") for h in u.hypothesis])), verifier._probs(m))  # same as unit_tables (NaN -> "nan")
    return _cache[m]

def hyp_of(model, uid):
    hyp, probs = committed(model)
    toks, _ = verifier.hyp_tokens(str(hyp.get(uid, "")).split())
    return toks

def add_extra(W, G, src):
    own = MODEL[src]
    hyp3, p3 = committed(THIRD[src])
    gw, gg, gtok = [], [], []
    Wg = dict(tuple(W.groupby("unit_id", sort=False)))
    for uid, Gu in G.groupby("unit_id", sort=False):
        toks = hyp_of(own, uid)
        m = len(toks)
        assert len(Gu) == m + 1, (uid, len(Gu), m)
        if uid in hyp3:
            other, op = verifier._other_tokens(hyp3[uid], p3.get(uid))
            so = verifier._second_opinion(toks, other, w8, op)
            ag = so["agree"]; ex = so["extra"]; exw = so["extra_w"]; exc = so["extra_crit"]
        else:
            ag = np.full(m, np.nan); ex = exw = exc = np.full(m + 1, np.nan)
        Wu = Wg.get(uid)
        if Wu is not None:
            assert len(Wu) == m
            gw.append(pd.DataFrame({"x3_agree": ag, "x3_agree_win": pd.Series(ag).rolling(5, center=True, min_periods=1).mean().to_numpy(),
                                    "all3_agree": np.where(np.isnan(ag), np.nan, ag * Wu["agree"].to_numpy())}, index=Wu.index))
        cats = verifier.categories(toks, w8)
        left = ["<s>"] + toks; right = toks + ["</s>"]
        lc = ["<s>"] + cats; rc = cats + ["</s>"]
        gg.append(pd.DataFrame({"x3_extra": ex, "x3_extra_w": exw, "x3_crit": exc,
                                "x3_dis_near": np.concatenate([[0], 1 - ag]) + np.concatenate([1 - ag, [0]]) if m else np.zeros(1),
                                "ltok": left, "rtok": right, "lcat": lc, "rcat": rc}, index=Gu.index))
    W = pd.concat([W, pd.concat(gw).loc[W.index]], axis=1)
    X = pd.concat(gg).loc[G.index]
    G = pd.concat([G, X], axis=1)
    G["both_extra"] = ((G["extra"].fillna(0) > 0) & (G["x3_extra"].fillna(0) > 0)).astype(float)
    G["any_extra_w"] = G[["extra_w", "x3_extra_w"]].max(axis=1)
    # local context around the gap: lowest probability and second-model agreement within 2 tokens
    G["p_min_win"] = G.groupby("unit_id")[["left_p", "right_p"]].transform(lambda s: s.rolling(4, center=True, min_periods=1).min()).min(axis=1)
    G["dis_win"] = G.groupby("unit_id")["dis_near"].transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
    return W, G

def target_encode(Gtr, Gte_list, folds, keys=("ltok", "rtok", "lcat", "rcat"), alpha=50):
    """Out-of-fold mean deletion weight for each key (training rows), full-train encoding for test rows."""
    prior = Gtr["b"].mean()
    out_tr = pd.DataFrame(index=Gtr.index)
    outs = [pd.DataFrame(index=g.index) for g in Gte_list]
    for k in keys:
        col = f"te_{k}"
        enc = np.full(len(Gtr), prior)
        for f in np.unique(folds):
            tr = folds != f
            st = Gtr[tr].groupby(k)["b"].agg(["sum", "count"])
            sm = (st["sum"] + alpha * prior) / (st["count"] + alpha)
            enc[~tr] = Gtr.loc[~tr, k].map(sm).fillna(prior).to_numpy()
        out_tr[col] = enc
        st = Gtr.groupby(k)["b"].agg(["sum", "count"]); sm = (st["sum"] + alpha * prior) / (st["count"] + alpha)
        for o, g in zip(outs, Gte_list):
            o[col] = g[k].map(sm).fillna(prior).to_numpy()
    return out_tr, outs
