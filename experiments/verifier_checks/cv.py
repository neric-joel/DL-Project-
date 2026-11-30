import sys, time, pickle
from sklearn.model_selection import GroupKFold
from common import *
import feats
t0 = time.time()
(Ws, Gs, Us), (Wm, Gm, Um) = T["train_small"], T["train_mixed"]
Ws, Gs = feats.add_extra(Ws, Gs, "small"); Wm, Gm = feats.add_extra(Wm, Gm, "mixed")
Wt, Gt, Ut = T["pm_window_test"]; Wt, Gt = feats.add_extra(Wt, Gt, "mixed")
Wu, Gu, Uu = T["pm_turn_test"]; Wu, Gu = feats.add_extra(Wu, Gu, "mixed")
We, Ge, Ue = T["eka_test"]; We, Ge = feats.add_extra(We, Ge, "mixed")
G = pd.concat([Gs.assign(src="small"), Gm.assign(src="mixed")], ignore_index=True)
W = pd.concat([Ws.assign(src="small"), Wm.assign(src="mixed")], ignore_index=True)
groups = G["group"].astype(str).to_numpy()
folds = np.zeros(len(G), int)
for f, (_, te) in enumerate(GroupKFold(5).split(G, groups=groups)): folds[te] = f
te_tr, (te_t, te_u, te_e) = feats.target_encode(G, [Gt, Gu, Ge], folds)
G = pd.concat([G, te_tr], axis=1); Gt = pd.concat([Gt, te_t], axis=1); Gu = pd.concat([Gu, te_u], axis=1); Ge = pd.concat([Ge, te_e], axis=1)
pickle.dump(dict(W=W, G=G, folds=folds, Wt=Wt, Gt=Gt, Ut=Ut, Wu=Wu, Gu=Gu, Uu=Uu, We=We, Ge=Ge, Ue=Ue), open("feat_tables.pkl", "wb"))
print("features built", round(time.time() - t0), "s", flush=True)
