import pickle, json
from common import *
d = pickle.load(open("feat_tables.pkl", "rb"))
W, G = d["W"], d["G"]
base_w, base_g = verifier.variant_features("full")
NEW_W = base_w + ["x3_agree", "x3_agree_win", "all3_agree"]
NEW_G = base_g + ["x3_extra", "x3_extra_w", "x3_crit", "x3_dis_near", "both_extra", "any_extra_w", "te_ltok", "te_rtok", "te_lcat", "te_rcat"]
fit = lambda fs, X, head: verifier._regressor(cfg, head=head).fit(X[fs], X["b"])
M = {"committed": (fit(base_w, W, "words"), fit(base_g, G, "gaps"), base_w, base_g),
     "new": (fit(NEW_W, W, "words"), fit(NEW_G, G, "gaps"), NEW_W, NEW_G)}
rng = np.random.default_rng(598)
out = {}
for key, (Wt, Gt, Ut) in (("window", (d["Wt"], d["Gt"], d["Ut"])), ("turn", (d["Wu"], d["Gu"], d["Uu"]))):
    L, det = {}, {}
    for name, (mw, mg, fw, fg) in M.items():
        sw, sg = mw.predict(Wt[fw]), mg.predict(Gt[fg])
        L[name], parts = left(Wt, Gt, Ut, sw, sg)
        top = sw >= np.quantile(sw, 0.9)
        cr = Wt["cr"].to_numpy() > 0
        det[name] = {**detection(Wt, Gt, sw, sg), "crit_recall_top10_words": cr[top].sum() / cr.sum()}
        # gap-only view: share of weighted / critical deletions in the top 10% of gaps
        tg = sg >= np.quantile(sg, 0.9)
        det[name]["del_weight_caught_top10_gaps"] = Gt["b"].to_numpy()[tg].sum() / Gt["b"].sum()
        det[name]["del_crit_caught_top10_gaps"] = Gt["cr"].to_numpy()[tg].sum() / max(Gt["cr"].sum(), 1)
    n = L["new"]["verifier"].shape[1]
    draws = [rng.integers(0, n, n) for _ in range(2000)]
    print(f"\n=== {key}: {n} test consultations")
    for name in M: print(f"  {name:10s}" + "  ".join(f"{k} {v:.3f}" for k, v in det[name].items()))
    res = {"detection": det}
    for k, kn in ((0, "weighted"), (1, "critical")):
        a, b = L["committed"]["verifier"][k], L["new"]["verifier"][k]
        diff = b - a
        lo, hi = np.quantile([diff[i].mean(0) for i in draws], [0.025, 0.975], axis=0)
        print(f"  {kn} errors left per consultation at {BUD} s")
        print(f"    committed {a.mean(0).round(2)}\n    new       {b.mean(0).round(2)}\n    perfect   {L['new']['perfect'][k].mean(0).round(2)}")
        print("    new-committed " + "  ".join(f"{e:+.2f} [{l:+.2f},{h:+.2f}]" for e, l, h in zip(diff.mean(0), lo, hi)))
        res[kn] = {"committed": a.mean(0).tolist(), "new": b.mean(0).tolist(), "perfect": L["new"]["perfect"][k].mean(0).tolist(),
                   "diff": diff.mean(0).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
    out[key] = res
json.dump(out, open("final_eval.json", "w"), indent=1, default=float)
