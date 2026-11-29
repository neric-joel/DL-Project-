"""Build word/gap tables for training (small + mixed train splits) and mixed test sets; cache to pickle."""
import pickle, time
import pandas as pd
from asrshift import verifier
from asrshift.config import load_config
cfg = load_config(); w8 = verifier.Weights.from_config(cfg)
t = time.time()
out = {}
out["train_small"] = verifier.unit_tables("small", "large-v3-turbo", w8, ("train",))
out["train_mixed"] = verifier.unit_tables("turbo-lora-mixed", "large-v3-turbo", w8, ("train",))
for s in ("pm_window_test", "pm_turn_test", "eka_test"):
    out[s] = verifier.unit_tables("turbo-lora-mixed", "large-v3-turbo", w8, (s,))
for k, (W, G, U) in out.items():
    print(k, W.unit_id.nunique(), len(W), len(G), round(time.time() - t), flush=True)
pickle.dump(out, open("tables.pkl", "wb"))  # run from this folder: PYTHONPATH=../../src:. python build.py
