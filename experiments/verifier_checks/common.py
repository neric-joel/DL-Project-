import pickle, json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from asrshift import verifier
from asrshift.config import load_config
cfg = load_config(); w8 = verifier.Weights.from_config(cfg)
PAD = float(cfg["verifier"]["clip_pad_s"]); BUD = [0, 15, 30, 60, 120]
T = pickle.load(open("tables.pkl", "rb"))

def train_tables():
    (Ws, Gs, Us), (Wm, Gm, Um) = T["train_small"], T["train_mixed"]
    Ws, Gs = Ws.assign(src="small"), Gs.assign(src="small")
    Wm, Gm = Wm.assign(src="mixed"), Gm.assign(src="mixed")
    return pd.concat([Ws, Wm], ignore_index=True), pd.concat([Gs, Gm], ignore_index=True)

def left(W, G, U, sw, sg, bud=BUD):
    p = verifier.curve_parts(W.assign(pred=sw), G.assign(pred=sg), U, PAD, bud)
    return {m: np.stack([p["total"][:, k][:, None] - p[m][:, :, k] for k in (0, 1)]) for m in ("verifier", "whisper_conf", "perfect")}, p

def detection(W, G, sw, sg):
    yw, yg = W.b.to_numpy() > 0, G.b.to_numpy() > 0
    return dict(words_AUPRC=average_precision_score(yw, sw), gaps_AUROC=roc_auc_score(yg, sg),
                gaps_AUPRC=average_precision_score(yg, sg),
                gaps_wAP=average_precision_score(yg, sg, sample_weight=G.b.clip(lower=0.2).where(yg, 1).to_numpy()))
