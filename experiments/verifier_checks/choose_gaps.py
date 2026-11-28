import pickle, sys, time
from sklearn.metrics import mean_poisson_deviance
from common import *
d = pickle.load(open("feat_tables.pkl", "rb")); G, W, folds = d["G"], d["W"], d["folds"]
base_w, base_g = verifier.variant_features("full")
X3 = ["x3_extra", "x3_extra_w", "x3_crit", "x3_dis_near", "both_extra", "any_extra_w"]
CTX = ["p_min_win", "dis_win"]
TE = ["te_ltok", "te_rtok", "te_lcat", "te_rcat"]
SETS = {"base": base_g, "+x3": base_g + X3, "+ctx": base_g + CTX, "+te": base_g + TE,
        "+x3+ctx": base_g + X3 + CTX, "+x3+te": base_g + X3 + TE, "all": base_g + X3 + CTX + TE}
y = G["b"].to_numpy(); yb = y > 0; ycr = G["cr"].to_numpy() > 0
wts = np.where(yb, np.maximum(y, 0.2), 1)
pm = G["kind"].to_numpy() > 0
res = {}
for name, fs in SETS.items():
    oof = np.zeros(len(G))
    for f in range(5):
        tr = folds != f
        m = verifier._regressor(cfg, head="gaps").fit(G.loc[tr, fs], y[tr])
        oof[~tr] = m.predict(G.loc[~tr, fs])
    top = oof >= np.quantile(oof[pm], 0.9)
    res[name] = dict(dev=mean_poisson_deviance(y, np.maximum(oof, 1e-6)), AUPRC=average_precision_score(yb, oof),
                     wAP=average_precision_score(yb, oof, sample_weight=wts),
                     pm_wAP=average_precision_score(yb[pm], oof[pm], sample_weight=wts[pm]),
                     pm_crit_top10=ycr[pm & top].sum() / max(ycr[pm].sum(), 1),
                     pm_wcaught_top10=y[pm & top].sum() / y[pm].sum())
    print(f"{name:10s}" + "  ".join(f"{k} {v:.4f}" for k, v in res[name].items()), flush=True)
pickle.dump(res, open("select_res.pkl", "wb"))
