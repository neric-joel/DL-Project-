"""CV again, but scored only on rows like the test set (own model = fine-tuned turbo, third opinion = whisper-small),
with a variant where the third opinion is blanked on whisper-small rows so train and test match."""
import pickle
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GroupKFold
from common import *
d = pickle.load(open("feat_tables.pkl", "rb")); W, G, gfold = d["W"], d["G"], d["folds"]
wfold = np.zeros(len(W), int)
for f, (_, te) in enumerate(GroupKFold(5).split(W, groups=W["group"].astype(str))): wfold[te] = f
bw, bg = verifier.variant_features("full")
X3W = ["x3_agree", "x3_agree_win", "all3_agree"]
X3G = ["x3_extra", "x3_extra_w", "x3_crit", "x3_dis_near", "both_extra", "any_extra_w"]
TE = ["te_ltok", "te_rtok", "te_lcat", "te_rcat"]
def blank(X, cols):
    X = X.copy(); s = X["src"] == "small"
    X.loc[s, cols] = np.nan
    if "both_extra" in cols: X.loc[s, "both_extra"] = np.nan
    if "any_extra_w" in cols: X.loc[s, "any_extra_w"] = X.loc[s, "extra_w"]
    return X
def cv(X, fs, folds, head):
    y = X["b"].to_numpy(); oof = np.zeros(len(X))
    for f in range(5):
        tr = folds != f
        oof[~tr] = verifier._regressor(cfg, head=head).fit(X.loc[tr, fs], y[tr]).predict(X.loc[~tr, fs])
    mx = (X["src"] == "mixed").to_numpy() & (X["kind"].to_numpy() > 0)   # fine-tuned model, PriMock rows
    yb, ycr = y > 0, X["cr"].to_numpy() > 0
    top = oof >= np.quantile(oof[mx], 0.9)
    return dict(dev=mean_poisson_deviance(y[mx], np.maximum(oof[mx], 1e-6)), AUPRC=average_precision_score(yb[mx], oof[mx]),
                crit_top10=ycr[mx & top].sum() / ycr[mx].sum(), w_top10=y[mx & top].sum() / y[mx].sum())
print("WORDS (scored on fine-tuned PriMock rows)")
for name, X, fs in (("base", W, bw), ("+x3", W, bw + X3W), ("+x3 blanked on small rows", blank(W, X3W), bw + X3W)):
    print(f"  {name:28s}" + "  ".join(f"{k} {v:.4f}" for k, v in cv(X, fs, wfold, "words").items()), flush=True)
print("GAPS (scored on fine-tuned PriMock rows)")
for name, X, fs in (("base", G, bg), ("+te", G, bg + TE), ("+x3+te", G, bg + X3G + TE),
                    ("+x3+te blanked on small rows", blank(G, X3G), bg + X3G + TE)):
    print(f"  {name:28s}" + "  ".join(f"{k} {v:.4f}" for k, v in cv(X, fs, gfold, "gaps").items()), flush=True)
