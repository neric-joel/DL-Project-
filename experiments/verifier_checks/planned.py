import pickle
from common import *
d = pickle.load(open("feat_tables.pkl", "rb"))
old, final = verifier.load("small"), verifier.load("turbo-lora-mixed")
rng = np.random.default_rng(598)
for key, (Wt, Gt, Ut) in (("window", (d["Wt"], d["Gt"], d["Ut"])), ("turn", (d["Wu"], d["Gu"], d["Uu"]))):
    L, det = {}, {}
    for name, v in (("planned (old verifier)", old), ("final (pooled verifier)", final)):
        sw, sg = v.predict(Wt, Gt, "full")
        L[name], _ = left(Wt, Gt, Ut, sw, sg)
        top = sw >= np.quantile(sw, 0.9); cr = Wt["cr"].to_numpy() > 0
        det[name] = cr[top].sum() / cr.sum()
    n = 47; draws = [rng.integers(0, n, n) for _ in range(2000)]
    print(f"== {key}")
    for name in L: print(f"  {name:26s} crit words top10 {det[name]:.3f}  critical left {L[name]['verifier'][1].mean(0).round(2)}  weighted left {L[name]['verifier'][0].mean(0).round(1)}")
    diff = L["final (pooled verifier)"]["verifier"][1] - L["planned (old verifier)"]["verifier"][1]
    lo, hi = np.quantile([diff[i].mean(0) for i in draws], [0.025, 0.975], axis=0)
    print("  final-planned critical " + "  ".join(f"{e:+.2f}[{l:+.2f},{h:+.2f}]" for e, l, h in zip(diff.mean(0), lo, hi)))
