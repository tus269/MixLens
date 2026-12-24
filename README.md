# MixLens

MixLens studies when to send a Vietnamese comment from a small sentiment classifier (PhoBERT or XLM-R) to a large language model (Qwen3.6-27B). It asks whether the amount of Vietnamese–English code-mixing in a comment helps a router beyond the small model's own confidence.

**Main result.** In a pre-registered test on 1,200 comments, we detected no gain from adding code-mixing features to confidence: none of the six differences in macro-F1 was positive, and the upper 95% confidence limits, conditional on the trained models, were at most 0.003. When only the mixing features differ, a post-hoc comparison on the same test set shows no detectable gain either, but leaves room for one of up to about 0.007. Repeating it with a language identifier that saw no development or test comment does not change this. On development data, letting CMI change the weight of confidence brings no gain either.

**A stronger LLM.** On development data only, DeepSeek V4 Pro is more accurate than both small models on heavily mixed comments. Mixing features still bring no detectable gain (upper limits of at most 0.006), also when the router learns a target that depends on this LLM.

**Follow-up on Hinglish.** A similar post-hoc comparison on 2,981 SentiMix test tweets, about half of them heavily mixed, found no useful gain (upper limits of at most 0.002) by a rule fixed before the LLM was called. In that corpus, mixed tweets are not harder for the small model.

## Contents

| Folder | Contents |
|---|---|
| `src/mixlid/` | Token-level Vietnamese–English language identification and code-mixing features (CMI, I-index, switch points) |
| `src/mixlens/` | Data pipeline, routers, metrics and cost model |
| `scripts/` | Command-line steps: data preparation, training, LLM calls, routing, statistics |
| `scripts/exploratory/` | Exploratory analyses |
| `configs/` | Data sources, splits, prices and LLM prompts (as used in the experiments: in Vietnamese, and in English for Hinglish) |
| `annotation/` | Annotation guidelines and human labels, by comment ID and without text |
| `data/` | Manifest and split assignment, without text |
| `results/` | Metrics, statistics and figures |
| `docs/preregistered-plan.md` | English translation of the registered plan (hypotheses, tests, decision rules) |
| `docs/sentimix-rule.md` | English translation of the rule for the SentiMix error-detection check, fixed before training |
| `docs/stronger-llm-rule.md` | English translation of the rule for the run with a stronger LLM, fixed before its first answer |
| `docs/sentimix-routing-rule.md` | English translation of the rule for the Hinglish routing follow-up, fixed before the LLM was called |
| `paper/mixlens-extended.pdf` | Extended version of the paper, with all deviations and exploratory runs |
| `notebooks/` | Kaggle notebooks for GPU training |
| `knowledge/_meta/log.md` | Research log: deviations from the plan and the hash of the locked test set, which the scripts read |
| `tests/` | Test suite |

## Installation

Python 3.11 or later:

```bash
pip install -e .
pip install pytest
```

## Usage

```python
from mixlid import features, tag

text = "ship nhanh, hàng ok lắm"
print([(t.text, t.lang) for t in tag(text)])  # language label of each token
print(features(text).cmi)                     # Code-Mixing Index
```

Running the tests:

```bash
python -m pytest
```

The character n-gram model that `mixlid` uses for unknown words is not included. Train it with `scripts/train_charngram.py` and set `MIXLID_CHARNGRAM` to the resulting file. Tests that need local data or models are skipped when those are missing.

## Data

The comments come from UIT-VSFC, UIT-ViSFD, UIT-ViHSD and VietMix. Their texts are not included, because the licences do not allow redistribution. Obtain each dataset from its authors, place it in `data/raw/` as described in `configs/sources.yaml`, and run `scripts/prepare_data.py`. Two exploratory experiments also use SentiMix (SemEval-2020 Task 9, CC BY 4.0); `configs/llm_prompt_hinglish.txt` quotes 15 of its training tweets.

LLM calls need an OpenRouter key in the environment variable `OPENROUTER_API_KEY`.

## Licence

- Code in `src/`, `scripts/` and `tests/`: MIT, see [LICENSE](LICENSE).
- The English word list in `mixlid` follows the SCOWL licence, see [src/mixlid/resources/LICENSES.md](src/mixlid/resources/LICENSES.md).
- The MIT licence does not cover the paper, the labels or the data. The licence of each sample is in the columns `license`, `redistributable` and `commercial_ok` of `data/manifest.csv`.
