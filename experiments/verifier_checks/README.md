# Two checks on the verifier (exploratory, after Amendment 7)

Put this folder at `experiments/verifier_checks/` in the repo, activate the repo venv (plus `pip install pyarrow`), and run from inside it:

    PYTHONPATH=../../src:. python build.py        # word/gap tables from the committed results (about 2 min, CPU)
    PYTHONPATH=../../src:. python cv.py           # extra features, out-of-fold token encodings
    PYTHONPATH=../../src:. python planned.py      # check 1: planned system vs final system
    PYTHONPATH=../../src:. python choose_gaps.py       # check 2: feature choice by grouped CV on training data only
    PYTHONPATH=../../src:. python choose_words.py
    PYTHONPATH=../../src:. python final_eval.py   # check 2: one evaluation on the 47 test consultations
    PYTHONPATH=../../src:. python choose_testlike.py      # check 2: CV scored on test-like rows (done after the test look)

`build.py` reproduces the committed numbers exactly (3.98 critical errors left per consultation at 30 s
on windows), so everything below is on the same footing as the repo.

## Check 1: how much did picking the final version after seeing test results help?

Planned system = fine-tuned turbo + the original verifier (trained on Whisper small only).
Final system = fine-tuned turbo + the pooled verifier (picked after comparing on test).

| 30-second windows, 47 test consultations | Planned | Final |
|---|---:|---:|
| Critical wrong words caught in the riskiest 10% of words | 81% | 86% |
| Critical errors left per consultation after 30 s | 4.04 | 3.98 |
| Critical errors left after 60 s | 3.55 | 3.43 |

On windows the gap at 30 s is 0.06 errors (95% CI −0.26 to +0.11), so the headline "5.1 to 4.0" holds
almost unchanged without the after-the-fact choice. The "86%" is the number most helped by it: the
planned system gets 81%. On turns the final verifier is clearly better (3.47 to 3.02 at 30 s).

## Check 2: can we catch more skipped words?

Two new kinds of gap features, chosen by grouped 5-fold CV on training data only:

- **A third opinion.** Whisper small's transcript of the same audio: does it have words in this gap,
  and do all three models agree on the neighbouring words?
- **Where words usually go missing.** How often a deletion follows or precedes each token and token type
  in the training transcripts, computed out of fold so no row sees its own label.

Training CV liked both a lot. On the test consultations (run once) the gain is small:

| 30-second windows, 47 test consultations | Final (committed) | With new features |
|---|---:|---:|
| Gap AUROC (finding places with skipped words) | 0.831 | 0.846 |
| Weighted skipped words in the riskiest 10% of gaps | 56% | 59% |
| Critical skipped words in the riskiest 10% of gaps | 56% | 59% |
| Critical errors left after 30 s | 3.98 | 3.83 (CI −0.45 to +0.15) |
| Critical wrong words caught in the riskiest 10% of words | 86% | 82% |

So skipped words get found a bit more often, but errors left do not change significantly, and the
word-level headline drops. Likely reason: in training, the third opinion for Whisper-small rows came
from the strong fine-tuned model, while on test it comes from weak Whisper small, so the model learned
to trust it too much. Scoring CV only on test-like rows (`choose_testlike.py`) shows the same small gap gain.
That check was run after the test look, so it is not used to pick anything.

**Recommendation:** keep the committed system. Report this as a tried idea: text-only signals move
skipped-word detection a little but are not enough; timing from real word timestamps (which the
committed tables do not have) is the next thing to try.
