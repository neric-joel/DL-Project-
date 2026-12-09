"""95% consultation-bootstrap intervals quoted in the final report.

usage (repo root, repo venv): python experiments/paper/intervals.py      (about 3 minutes, CPU)
writes results/tables/turbo-lora-mixed/paper_intervals.json

1. Word error rate on the test sets for Whisper small, off-the-shelf large-v3-turbo and the final model
   (turbo-lora-mixed). Resampling unit: PriMock57 consultation, or Eka speaker group.
2. Errors left per consultation after 30 s and 60 s of simulated listening: the starting system (Whisper small
   + its verifier) against the final system (fine-tuned turbo + pooled verifier), paired by consultation.
   Windows use the verifier queue, turns the hybrid policy, as in the report's figures.
"""
from __future__ import annotations

import json

import numpy as np

from asrshift import score, verifier
from asrshift.config import load_config
from asrshift.paths import RESULTS_DIR

SEED, B = 598, 2000
cfg = load_config()
w8 = verifier.Weights.from_config(cfg)
PAD = float(cfg["verifier"]["clip_pad_s"])
BUDGETS = [30, 60]


def wer_intervals() -> dict:
    out = {}
    for model in ("small", "large-v3-turbo", "turbo-lora-mixed"):
        u = score.load(model)
        u = u[u.split == "test"]
        for s in ("pm_window_test", "pm_turn_test", "eka_test"):
            g = u[u.apply(verifier._set, axis=1) == s]
            key = "group_id" if s == "eka_test" else "consultation"
            agg = g.groupby(key)[["errors", "n_ref"]].sum().to_numpy(float)
            rng = np.random.default_rng(SEED)
            boots = [agg[i, 0].sum() / agg[i, 1].sum() for i in (rng.integers(0, len(agg), len(agg)) for _ in range(B))]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            est = agg[:, 0].sum() / agg[:, 1].sum()
            out.setdefault(model, {})[s] = {"wer": round(100 * est, 2), "lo": round(100 * lo, 2), "hi": round(100 * hi, 2),
                                            "groups": len(agg)}
            print(f"WER {model:18s} {s:15s} {100 * est:5.2f} [{100 * lo:5.2f}, {100 * hi:5.2f}]", flush=True)
    return out


def errors_left_interval() -> dict:
    out = {}
    for s, method in (("pm_window_test", "verifier"), ("pm_turn_test", "hybrid")):
        left = {}
        for model in ("small", "turbo-lora-mixed"):
            W, G, U = verifier.unit_tables(model, "large-v3-turbo", w8, (s,))
            v = verifier.load(model)
            sw, sg = v.predict(W, G, v.committed_variant)
            p = verifier.curve_parts(W.assign(pred=sw), G.assign(pred=sg), U, PAD, BUDGETS)
            left[model] = (p["consultations"], p["total"][:, None, :] - p[method])   # (consultations, budgets, [weighted, critical])
        assert left["small"][0] == left["turbo-lora-mixed"][0], "consultations differ"
        a, b = left["small"][1], left["turbo-lora-mixed"][1]
        d = b - a
        rng = np.random.default_rng(SEED)
        boots = np.stack([d[rng.integers(0, len(d), len(d))].mean(0) for _ in range(B)])
        lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
        for j, sec in enumerate(BUDGETS):
            for k, err in enumerate(("weighted", "critical")):
                r = {"start": a[:, j, k].mean(), "final": b[:, j, k].mean(), "diff": d[:, j, k].mean(), "lo": lo[j, k], "hi": hi[j, k]}
                out.setdefault(s, {})[f"{err}_at_{sec}s"] = {k2: round(float(v2), 3) for k2, v2 in r.items()}
                print(f"left {s:15s} {err:8s} {sec:3d}s start {r['start']:6.2f} final {r['final']:6.2f} "
                      f"diff {r['diff']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]", flush=True)
    return out


def main():
    res = {"wer": wer_intervals(), "errors_left": errors_left_interval(),
           "meta": {"bootstrap": B, "seed": SEED, "level": 0.95,
                    "start": "whisper-small + its verifier", "final": "turbo-lora-mixed + pooled verifier"}}
    path = RESULTS_DIR / "tables" / "turbo-lora-mixed" / "paper_intervals.json"
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
