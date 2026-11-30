import pickle
from sklearn.metrics import mean_poisson_deviance
from common import *
d = pickle.load(open("feat_tables.pkl", "rb")); W, folds_g = d["W"], d["folds"]
from sklearn.model_selection import GroupKFold
folds = np.zeros(len(W), int)
for f, (_, te) in enumerate(GroupKFold(5).split(W, groups=W["group"].astype(str))): folds[te] = f
base_w, _ = verifier.variant_features("full")
y = W["b"].to_numpy(); yb = y > 0; ycr = W["cr"].to_numpy() > 0; pm = W["kind"].to_numpy() > 0
for name, fs in {"base": base_w, "+x3": base_w + ["x3_agree", "x3_agree_win", "all3_agree"]}.items():
    oof = np.zeros(len(W))
    for f in range(5):
        tr = folds != f
        oof[~tr] = verifier._regressor(cfg, head="words").fit(W.loc[tr, fs], y[tr]).predict(W.loc[~tr, fs])
    top = oof >= np.quantile(oof[pm], 0.9)
    print(f"{name:6s} dev {mean_poisson_deviance(y, np.maximum(oof,1e-6)):.4f}  AUPRC {average_precision_score(yb, oof):.4f}  "
          f"pm_crit_top10 {ycr[pm & top].sum()/ycr[pm].sum():.4f}  pm_wcaught_top10 {y[pm & top].sum()/y[pm].sum():.4f}", flush=True)
