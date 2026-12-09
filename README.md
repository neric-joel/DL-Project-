# When ASR Confidence Does Not Travel

Speech recognition (Whisper) is used to draft doctors' notes, and a person checks only the transcripts
the system is unsure about. We asked whether that "unsure" signal still works when you move from short
medical clips to real doctor-patient conversations, and then built a system that cuts how much a person
has to listen.

Course project for CSE 598 *Operationalizing Deep Learning: A Sociotechnical Perspective*, Arizona State
University, Fall 2026.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neric-joel/DL-Project-/blob/main/notebooks/reproduce_colab.ipynb)

## The setup

- **Model:** Whisper small, unchanged, on 11,195 recordings.
- **Tuned on:** Eka, short dictated medical clips (about 5 words each).
- **Tested on:** PriMock57, 57 doctor-patient consultations, cut into 30-second pieces (about 67 words
  and 5 speaker turns each).
- **Review rule:** score how risky each transcript is from Whisper's own confidence, send the riskiest to
  a person, accept the rest.

## What we found

1. **Whisper sounds more sure on conversations, but is not more right.** About half of the transcripts
   need a correction in both datasets, yet Whisper's confidence is higher on the conversations.
2. **A threshold tuned on clips breaks on conversations.** A setting that sends 10% of clips to a person
   sends only 0.3% of conversation pieces, and half of the pieces it accepts contain errors.
3. **The cause is long, overlapping speech, not single words.** Word by word, Whisper is, if anything,
   more right than it thinks. The trouble comes from long pieces where people talk over each other.
4. **Retuning on a few conversations fixes the numbers, at a cost.** After retuning on 10 consultations
   the promises hold again, but 96% of conversation pieces then go to a person.
5. **Serious words slip through.** A missed "not" or a wrong dose is not what a rule based on overall
   error rate looks for: an average consultation still has about 8 such errors that nobody checks.
6. **A bigger Whisper (large-v3-turbo) makes fewer mistakes**, but its thresholds still do not carry over.

Exact numbers and tests: [results/SUMMARY.md](results/SUMMARY.md) (Whisper small) and
[results/SUMMARY_large-v3-turbo.md](results/SUMMARY_large-v3-turbo.md).

**Advice for a team deploying a medical scribe:** do not reuse a review threshold from dictation on
conversations, watch for drift, retune on a few labelled consultations from your own clinic, and check
numbers, doses and negations separately.

## What we built next (exploratory)

These came after the main study ([protocol, amendment 7](docs/PROTOCOL.md)) and are **exploratory**.
Nothing was trained on the test recordings, but the final system was selected after comparing versions
on the test results, so treat its numbers as slightly optimistic. A later check measured by how much:
the version planned before that comparison catches 81% instead of 86% of serious wrong words, and
leaves 4.04 instead of 3.98 serious mistakes after 30 s
([experiments/verifier_checks](experiments/verifier_checks/README.md)).

- **A mistake spotter (the verifier).** Instead of whole transcripts, it flags single words that are
  probably wrong and places where words were probably dropped, so a person listens to short clips.
  Serious words (numbers, doses, "not") count most.
- **A fine-tuned Whisper.** Whisper large-v3-turbo fine-tuned with LoRA on 8 training consultations
  *and* the Eka training clips. Fine-tuning on conversations alone made it worse on Eka; adding both
  fixed that.

**Words wrong per 100, step by step** (47 test consultations, 30-second pieces): Whisper small **11.6**
→ Whisper large-v3-turbo off the shelf **9.9** → our fine-tuned turbo **7.5**.

| 47 test consultations, 30-second pieces | Whisper small (where we started) | Whisper turbo, off the shelf | Our system |
|---|---:|---:|---:|
| Words wrong, per 100 | 11.6 | 9.9 | **7.5** |
| Words skipped, per 100 | 6.5 | 6.2 | **4.0** |
| Words wrong per 100 on Eka clips | 13.7 | 10.1 | **8.3** |
| Serious mistakes in the written words caught by checking the riskiest 10% of words¹ | 77% | – | **86%** |
| Serious mistakes left after a person listens for 30 s, per consultation² | 5.1 | – | **4.0** |

¹ Covers wrong words that are in the transcript. Words that were dropped are found by a separate
part of the verifier and measured separately.
² Estimated, not timed with real reviewers: each flagged word costs its audio clip plus 0.6 s either
side, and the starting point is Whisper small with the first version of the verifier.

Details, and the ideas that did not work: [experiments/lora_pilot/README.md](experiments/lora_pilot/README.md).

## The app: Second Listen

```bash
pip install -r requirements-app.txt
uvicorn app.server:app --port 8765        # then open http://127.0.0.1:8765
```

- **Watch:** a consultation plays with Whisper small (transcribed **live** on your computer) and our
  system (**pre-generated** on a GPU, replayed in time with the audio) side by side, with the words to
  double-check marked.
- **Review:** go through the flagged words one by one, hear each clip, confirm or fix it, and see your
  score.
- **Our results** (`/results.html`): the overall numbers in plain words and charts.

Playing audio needs the datasets (`asrshift download` and `asrshift prepare`, the first two stages of
step 5; no GPU needed); everything else works from `results/`.

## Reproduce

Steps 1 to 4 need no GPU and no dataset download. They recompute the Whisper small study and the
headline numbers of the exploratory system from what is committed in `results/`: the per-unit and
per-word results, the trained verifiers and the listening curves. We checked them on fresh clones with
Python 3.12 on Windows 11 and on Linux (ASU's Sol cluster), CPU only; the times below are from those runs.

**1. Set up** (about 1 minute). Needs **Python 3.12 or newer**: the pinned numpy and scipy require it.

```bash
git clone https://github.com/neric-joel/DL-Project-.git
cd DL-Project-
python3.12 -m venv .venv                  # Windows: py -3.12 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt           # the exact versions behind the reported numbers
pip install --no-deps -e .
```

**2. The key result** (about 4 minutes): the numbers behind the table in "What we built next".

```bash
python experiments/lora_pilot/analysis/overview.py    # rewrites results/tables/turbo-lora-mixed/overview.json
python scripts/key_results.py                         # prints the numbers from that file
```

Expected output of `key_results.py`:

```
                                                       small   turbo    ours
WER %, PriMock57 windows (47 test consultations)       11.60    9.94    7.53
Words skipped per 100, PriMock57 windows                6.53    6.24    3.99
WER %, Eka test                                        13.66   10.10    8.30
Critical error rate %, Eka test                         12.9     9.3     4.9

Critical wrong words in the transcript caught by flagging the riskiest 10% of words (windows):
  small + its verifier 77.4%, ours 86.0% (ours ranked by the model's own word probability instead: 46.6%)
Critical errors left per consultation after 30 s of listening (windows, estimated):
  small + its verifier 5.1, ours 4.0
```

WER is words wrong per 100 reference words. "Critical" means numbers, doses and negations.

**2b. The report's confidence intervals and figures** (about 3 minutes)

```bash
python experiments/paper/intervals.py   # writes results/tables/turbo-lora-mixed/paper_intervals.json
python experiments/paper/figures.py     # writes results/figures/paper/ (Figures 1 and 2 of the report)
```

Expected output of `intervals.py` (95% intervals, 2,000 resamples of consultations, seed 598), among other lines:

```
WER small              pm_window_test  11.60 [10.66, 12.61]
WER large-v3-turbo     pm_window_test   9.94 [ 9.03, 10.94]
WER turbo-lora-mixed   pm_window_test   7.53 [ 6.94,  8.16]
left pm_window_test  critical  30s start   5.15 final   3.98 diff  -1.17 [-1.81, -0.57]
```

The last line is the report's headline: critical errors left after 30 s fall from 5.1 to 4.0 per
consultation, and the interval for the change excludes zero.

**3. The original study (H1 to H4): its tables, figures and `results/SUMMARY.md`** (about 3 minutes)

```bash
asrshift evaluate
asrshift figures
asrshift report
```

Expected: the last line is `wrote` followed by the path of `results/SUMMARY.md`, and the rebuilt files
match the committed ones. Check with:

```bash
git -c core.safecrlf=false diff --stat results/
```

Every table (`results/tables/small/**/*.csv`) and `results/SUMMARY.md` should be unchanged. On Windows,
where the committed files were made, the command lists only `results/tables/small/err/unit_scores.csv.gz`,
whose gzip header carries a timestamp. On Linux (we checked on ASU's Sol cluster) it also lists the
figures, which render with different fonts, and `results/metrics/small.json`,
`results/models/policies_small.json` and the `.gz`, whose fitted values differ only in the last digits
(relative differences below 10⁻¹²). The large-v3-turbo comparison (finding 6) is rebuilt the same way with
`asrshift --config configs/large-v3-turbo.yaml evaluate`, then `figures` and `report`.

**4. Tests** (under a minute)

```bash
pytest                                    # expected: 93 passed, 2 skipped
pip install -r requirements-app.txt       # adds the app's tests
pytest                                    # expected: 107 passed, 1 skipped
```

The remaining skipped test needs `asrshift download` and `asrshift prepare`.

**5. Everything from raw audio** (optional; about 1 hour on a GPU, plus a 2.1 GB download)

```bash
pip install -r requirements-gpu.txt       # NVIDIA GPU on Windows or Linux; not needed on Colab
asrshift all                              # download, prepare, infer, score, evaluate, figures, report
```

This overwrites the committed files in `results/`; `git checkout -- results/` restores them. Float16
decoding is not bit-identical across GPU models. On a T4, 4% of the 11,195 transcripts came out
differently from our RTX 3050 run; the estimates moved by at most 0.03 and every hypothesis decision
stayed the same. Fine-tuning (Kaggle T4) and the scripts behind the exploratory numbers are in
[experiments/lora_pilot/README.md](experiments/lora_pilot/README.md).

**6. Train the final model on Kaggle** (optional; about 30 minutes on a free Kaggle T4)

The Kaggle notebook [dl-project-turbo-lora-mixed](https://www.kaggle.com/code/harshinibv/dl-project-turbo-lora-mixed)
fine-tunes whisper-large-v3-turbo with the mixed LoRA adapter (PriMock57 training consultations plus Eka
calibration, seed 598). It then decodes Eka validation and test and the PriMock57 recalibration and test
consultations, as turns and as windows. To rerun it, click Copy & Edit, check under Settings that the
accelerator is a T4 GPU and that internet is on (Kaggle asks for a verified phone number before it allows
either), then click Save Version and choose Save & Run All. The notebook clones the
`feature/second-listen-app` branch of this repository, so that branch has to stay. Its output,
`out/mixed/units.jsonl`, holds the fine-tuned model's transcripts;
[experiments/lora_pilot/README.md](experiments/lora_pilot/README.md) shows how they become the committed
files that step 2 reads. GPU training is not guaranteed to repeat
bit for bit, so a rerun's transcripts can differ slightly from the committed ones.

[Google Colab](notebooks/reproduce_colab.ipynb) runs step 5 and a quicker step 3 (500 bootstrap
replicates instead of 2,000, so intervals and p-values differ slightly). Docker runs step 3 and the tests
with `docker compose run --rm reproduce`.

## What is where

```
src/asrshift/            the pipeline: download, prepare, transcribe, score, evaluate, verifier
app/                     the Second Listen app
experiments/lora_pilot/  fine-tuning (exploratory)
experiments/verifier_checks/  two later checks on the verifier (exploratory)
experiments/paper/       confidence intervals and figures for the final report
results/                 all results, tables and figures
docs/PROTOCOL.md         every analysis choice, written before the results, plus amendments
docs/DATA.md             datasets and splits
configs/default.yaml     every setting behind a reported number
```

## Limitations

- PriMock57 consultations are role-played, not real patients.
- Pieces are cut at human-marked speaker boundaries, which real systems would do less cleanly, so real
  error rates are probably a bit higher.
- The same 7 clinicians appear in the tuning and test consultations.
- A scoring fix ("Oh" read as the number 0) came after the first results; both versions are reported
  (protocol, amendment 6).

## Team

| Member | Role |
|---|---|
| Neric Joel A | Coordination; Eka preparation, splits and entity scoring |
| Amrish Sasikumar | Whisper inference and confidence signals |
| Nirmalraju Kangeyan | PriMock57 preparation; WER scoring; medical-term matching |
| Harshini Balamurugan Vadivazhagi | Calibration models and the review policies; verifier, fine-tuning and the Second Listen app |
| Ulagarchana Ulaga Narasimhan | Evaluation metrics, reliability diagrams, review budgets; figures and repository |

## Data and licences

Code: MIT ([LICENSE](LICENSE)). The datasets are not included and keep their own licences: Eka Medical
ASR Evaluation Dataset (MIT, © Eka Care) and PriMock57 (CC BY 4.0, Papadopoulos Korfiatis et al., 2022).
Whisper (Radford et al., 2023) runs through [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
