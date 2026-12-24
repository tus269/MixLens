> **English translation, made on 2026-12-23 after the results were known.** The registered document is in Vietnamese (`input/ideas/vi-en-codemix-cmi-plan.md` in the working repository, the path used in the research log). It was committed on 2026-12-03 as `c36fb7475242` and has not been changed since; the SHA-256 of the file is `5a05a4c63f64e1b63ae05e10ad915cd88a1f2b1e59acc7af498361e23f2e6500`. The working repository is not published, and the plan was not filed in a public registry, so readers cannot check this date independently. Where the translation and the original differ, the original counts. Deviations and later clarifications are in [`knowledge/_meta/log.md`](../knowledge/_meta/log.md). Some paths below are planned names that differ from the final ones, or belong to files that are not in this repository.

---
title: "MixLens: routing between a small model and an LLM by degree of code-mixing — research plan"
type: plan
created: 2026-12-02
updated: 2026-12-02
status: pre-registered
preregistered: 2026-12-02
methodology: mixed
author: mixed
design: "[[vi-en-codemix-cmi-design]]"
deadline: 2027-02-01 (ICCCI 2027)
---

# MixLens: research plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `research-superpowers:executing-research-plan` to run this plan task by task. The code parts (`mixlid`, pipeline, evaluation scripts) go through an SRS + `writing-plans` before they are handed to the Agent (Task 2). Tasks use checkbox (`- [ ]`) syntax.

**Research Question:** When classifying the sentiment of Vietnamese comments mixed with English, does adding code-mixing features (CMI, I-index, number of switch points, share of `en` tokens, share of `unk` tokens) to the small model's confidence help a router choose between the small model and the LLM better than a router that uses confidence only?

**Methodology:** mixed. H1, H2, H3 and H5 are **confirmatory and pre-registered**. H4 and all side experiments (cross-domain evaluation, escalation attack, change of word segmenter, a router learned from text beyond its role as a baseline) are **exploratory**.

**Output target:** ICCCI 2027 conference paper (Springer LNCS/LNAI, 12–15 pages in the LNCS template; official page limit not yet checked) + arXiv preprint.
**Language:** en (paper), vi (internal documents).

---

## Pre-registered hypotheses (immutable once you confirm)

**Shared definitions:**
- **Small models:** M1 = PhoBERT-base v1, M2 = XLM-R-base, 3 seeds each (13, 42, 2027).
- **Test set:** locked in Task 5, run only **once** for the final results.
- **LLM call budgets:** B ∈ {10%, 20%, 30%} of test samples (confirmatory). The 50% level is for reporting only.
- **Router thresholds:** chosen on dev so that the share sent to the LLM on dev equals B. The actual share sent on test is reported.
- **Router label:** default (b) "small model wrong **and** LLM right". Switch to (a) "small model wrong" only if (b) has < 150 positive samples on dev. The decision is logged in Task 6, **before** the test set is opened.
- **R-conf:** the strongest baseline in the confidence group {max-softmax, temperature-calibrated max-softmax, margin, entropy}, chosen by APGR on dev.
- **R-full:** logistic regression on the features of R-conf plus the `mixlid` features: CMI, I-index, number of switch points, share of `en` tokens, share of `unk` tokens, share of syllables without diacritics, log(length). R-mix uses exactly this `mixlid` feature set but without confidence. The main router **is logistic regression**; gradient boosting is exploratory only.

| # | Hypothesis | Test | Refuted when |
|---|---|---|---|
| **H1** | The probability that the small model classifies correctly falls as CMI rises (H1a). The slope of PhoBERT is more negative than that of XLM-R (H1b) | Logistic regression `correct ~ CMI × model + log(length)` on test, 3 seeds pooled, 95% CI by cluster bootstrap over samples (1,000 resamples) | H1a: the CI of the CMI coefficient contains 0 or is positive. H1b: the CI of the CMI × model interaction contains 0 or has the opposite sign |
| **H2** | R-full gives higher macro-F1 than R-conf at the same budget | 2 models × 3 budgets = 6 tests. Paired bootstrap with 1,000 resamples on ΔF1 + McNemar, Holm correction over the 6 tests | **H2 is supported** if at least 1 of the 6 tests has ΔF1 > 0 with p_Holm < 0.05. **Refuted** if all 6 have p_Holm ≥ 0.05 or ΔF1 ≤ 0. APGR is reported alongside |
| **H3** | With ≤ 30% of samples sent to the LLM, the best router reaches ≥ 95% of the macro-F1 of LLM-only, at a cost of ≤ 35% of LLM-only | Cost model of Task 7 | No configuration that sends ≤ 30% to the LLM meets both thresholds |
| **H5** | κ between the LLM and the human is lower in the CMI > 20 group than in the random sample | Bootstrap CI for the difference in κ (random group − high-CMI group) | The CI of the difference contains 0 or is negative |
| H4 *(exploratory)* | Replacing `en` tokens with Vietnamese (N3) narrows the gap of the small model in the high-CMI group | Descriptive report, no formal test | — |

**Stop criterion (data collection):**
- Collection and labelling stop on **16 December 2026**, whatever the number.
- Target: test ≥ 1,200 samples, of which ≥ 300 have CMI > 20; dev ≥ 1,500 samples.
- If test has < 300 samples with CMI > 20: merge the two highest CMI groups, record it in the Deviations Log, and do **not** extend the collection period.

**Method (summary):**
1. `mixlid` labels the language of each token and computes the code-mixing features.
2. Fine-tune the small models, run the LLM on dev and test.
3. Train the router on dev, evaluate on test against the fixed baselines.
4. Metrics: PGR, APGR, CPT(50/80), macro-F1 by budget.

---

## Data Sources

| Source | Status | `commercial_ok` | Used for |
|---|---|---|---|
| UIT-VSFC | *acquire pending* | ✗ | train/dev/test (education domain) |
| UIT-ViSFD | *acquire pending* | ✗ | train/dev/test (e-commerce domain) |
| VLSP 2018 ABSA (restaurants/hotels), only with derived sentence-level labels | *acquire pending*, requires registration with VLSP | ✗ | third domain, optional |
| VietMix test (~1,000 sentences) | *acquire pending* (gated) | ✗ | only to compare CMI distributions |
| Self-collected data | *not yet available*, source to be fixed in Task 3 | ✓ (if the terms allow) | extra high-CMI test data, training data for the product |
| Own labels: `annotation/lid_gold.jsonl`, `annotation/sentiment_gold.jsonl` | *not yet available* | ✓ | gold sets |
| taniakoh/code-switch-xnli-test | *acquire pending* | ✓ (CC BY 4.0) | exploratory |

Literature: `reports/Nghiên cứu trộn mã Việt Anh.md`, `reports/Trộn mã Việt Anh bổ sung VLSP.md`, `reports/Định tuyến LLM theo trộn mã.md`.

---

## Tasks

### Task 1: Set up the project and contact supervisors (Week 1, by 5 December)
**Files:** `README.md`, `.gitignore`, `knowledge/_meta/log.md`, `data/manifest.csv`, `docs/supervisor-pitch.md`

- [ ] `git init`, create the folder structure: `src/mixlid/`, `scripts/`, `data/{raw,interim,processed}/`, `annotation/`, `experiments/`, `results/`, `paper/`, `knowledge/_meta/`
- [ ] Add `data/raw/` to `.gitignore`. Do not commit data with NC licences
- [ ] Create `data/manifest.csv` with the columns `sample_id, source, license, redistributable, commercial_ok, split, domain`
- [ ] Write `docs/supervisor-pitch.md`: 2-sentence pitch, H1–H3, schedule until 1 February 2027, links to the 3 reports
- [ ] Send the pitch to 1–2 lecturers (**you send it yourself**)
- [ ] Create `knowledge/_meta/log.md` with the first line: "2026-12-0X plan pre-registered"

### Task 2: SRS + code plan for `mixlid` and the pipeline (Week 1, by 6 December)
**Files:** `docs/srs.md`, `docs/superpowers/plans/2026-12-06-mixlid.md`

- [ ] Write the SRS: `mixlid` (`tag(text) -> list[TokenTag]`, `features(text) -> MixFeatures`), data pipeline, training and evaluation scripts
- [ ] Run `writing-plans` to split it into TDD tasks for the Agent
- [ ] State clearly which parts you write yourself: syllable automaton (`src/mixlid/syllable_fsa.py`), CMI / I-index / number of switch points (`src/mixlid/metrics.py`)

### Task 3: Data pilot and guideline (Week 1, by 9 December)
**Files:** `annotation/guidelines.md`, `results/pilot/cmi_distribution.csv`, `results/pilot/pilot_report.md`

- [ ] Download UIT-VSFC and UIT-ViSFD into `data/raw/`, record them in the manifest
- [ ] Write the LID guideline: loanword rules, a list of 30+ ambiguous words, the labels `univ` and `unk`
- [ ] Write the 3-class sentiment guideline with 15 examples, 5 of them code-mixed
- [ ] Run `mixlid` v0 (heuristic) on all the data, output `cmi_distribution.csv`
- [ ] Check the assumption: ≥ 15% of samples have CMI > 0? Record the result in `pilot_report.md`
- [ ] Fix the source of the self-collected data (only sources whose terms of use allow it) and how PII is anonymised
- [ ] Fix the LLM: compare 2 candidates on 100 dev samples by F1 and cost. Record the choice and the token prices in the log **before** Task 5
- [ ] Check the CMI and I-index formulas against the original PDFs (Gambäck & Das 2016; Guzmán et al. 2017)

### Task 4: `mixlid` v1 + LID gold set (Week 2, by 16 December)
**Files:** `src/mixlid/*.py`, `tests/test_mixlid_*.py`, `annotation/lid_gold.jsonl`, `results/lid/eval.json`

- [ ] You write the Vietnamese syllable automaton yourself, with unit tests for syllables with and without diacritics and for edge cases ("gi", "qu", "ngh")
- [ ] You write CMI, I-index and number of switch points yourself, with unit tests based on hand-computed examples
- [ ] The Agent writes the English dictionary lookup, the character n-gram classifier and the `tag()` / `features()` API, following the plan of Task 2
- [ ] Label 500 samples at token level in `lid_gold.jsonl`, giving priority to samples with CMI > 0
- [ ] A second person relabels 100 samples; compute κ for LID
- [ ] Evaluate the token-level F1 of `mixlid` against `lingua` and MixLID, save `eval.json`

### Task 5: Collect data, label it and lock the splits (Weeks 2–3, by 20 December)
**Files:** `data/processed/{train,dev,test}.jsonl`, `annotation/sentiment_gold.jsonl`, `results/labels/kappa.json`, `data/manifest.csv`

- [ ] Collect the self-collected data (stop on 16 December), anonymise PII, record it in the manifest
- [ ] Remove near-duplicates (MinHash, Jaccard ≥ 0.8) **before** splitting
- [ ] Stratified split (domain × CMI group): test ≥ 1,200, dev ≥ 1,500, the rest as train
- [ ] The test set uses original human labels. Self-collected samples in test are **labelled by you**
- [ ] The LLM labels the self-collected data that goes into train
- [ ] Label 300 check samples: 200 random + 100 with CMI > 20. A second person labels 50 samples
- [ ] Compute LLM–human κ by group (H5), save `kappa.json`
- [ ] **Lock test:** record the SHA-256 hash of `test.jsonl` in the log, commit `research(protocol): lock test split`

### Task 6: Small models and LLM on dev/test (Week 3, by 27 December)
**Files:** `scripts/train_small.py`, `experiments/small_models/protocol.md`, `results/preds/{model}_{seed}_{split}.jsonl`, `results/preds/llm_{split}.jsonl`

- [ ] Write `protocol.md` (fixed hyperparameters: lr 2e-5, 5 epochs, max_len 256, early stopping on dev), commit before running
- [ ] Fine-tune PhoBERT-base v1 (word segmentation with RDRSegmenter) and XLM-R-base, 3 seeds each, on Kaggle/Colab
- [ ] Export predictions with probabilities for dev and test, save them in `results/preds/`
- [ ] Run the chosen LLM on dev and test with a fixed prompt, recording the number of tokens of each call
- [ ] Record in the log the choice of router label (b) or (a) by the rule above
- [ ] Check before trusting the results: is the F1 on dev reasonable compared with the original papers, are there NaNs, is the distribution of predicted labels unusually skewed

### Task 7: Router, baselines and cost model (Week 4, by 30 December)
**Files:** `scripts/build_router_data.py`, `scripts/train_router.py`, `scripts/evaluate_routing.py`, `src/mixlens/cost.py`, `experiments/routing/protocol.md`, `results/routing/*.json`, `results/figures/deferral_curves.pdf`

- [ ] Commit `protocol.md` before running: list of baselines B0–B8, budgets, metrics, how thresholds are chosen on dev
- [ ] Build the router data on dev with 5-fold cross-fitting, so that router labels do not come from the small model's training data
- [ ] Implement the baselines:
  - B0: small model only. B1: LLM only. B2: random.
  - B3: max-softmax, margin, entropy. B4: temperature-calibrated max-softmax.
  - B5: agreement among 3 seeds + MC dropout (20 passes).
  - B6: router learned from text (XLM-R-base classifier on dev).
  - B7: R-mix. B8: by length. Plus the oracle.
- [ ] Implement R-full (logistic regression, standardised features)
- [ ] Implement `cost.py`: cost = n_small × c_cpu + Σ tokens × price. Prices are in `configs/prices.yaml`
- [ ] Run the evaluation **once** on test: PGR, APGR, CPT(50/80), macro-F1 at 10/20/30/50%
- [ ] Draw the routing curves for each model

### Task 8: Statistical tests of H1, H2, H3, H5 (Week 4, by 2 January)
**Files:** `scripts/stats.py`, `results/stats/h{1,2,3,5}.json`, `results/stats/summary.md`

- [ ] H1: logistic regression + cluster bootstrap, output coefficients and CIs
- [ ] H2: paired bootstrap + McNemar for the 6 tests, Holm correction
- [ ] H3: find configurations with ≤ 30% sent to the LLM that meet both thresholds
- [ ] H5: CI for the difference in κ
- [ ] Record the conclusion for each hypothesis: confirmed / refuted / inconclusive

### Task 9: Exploratory experiments (Week 5, by 8 January)
**Files:** `experiments/exploratory/*/analysis.md`, `results/exploratory/*.json`

- [ ] Ablation: remove each code-mixing feature from R-full
- [ ] Cross-domain evaluation: train the router on ViSFD, test on VSFC, and the reverse
- [ ] Escalation attack: insert 1/2/3 neutral English words into low-CMI samples, measure the share sent to the LLM
- [ ] H4: conditions N3 (replace English tokens) and N1/N2 (VietNormalizer, nom-vn) in the high-CMI group
- [ ] Change the word segmenter: RDRSegmenter against underthesea for PhoBERT
- [ ] Label every result in this item "EXPLORATORY"

### Task 10: Complete the literature (in parallel, Weeks 3–5, by 8 January)
**Files:** `paper/refs.bib`, `knowledge/_meta/lit-verification.md`

- [ ] Read Wu et al. 2026, Jitkrittum et al. 2023, Gupta et al. 2024 and MLTEA in full. Record the routing rule of each paper
- [ ] Verify every citation marked [K], [S] or [V-s] before adding it to `refs.bib`
- [ ] Go through the CALCS proceedings 2021–2025 and rerun the 5 Semantic Scholar queries that failed with error 429
- [ ] If a paper overlaps with H2: record it in the Deviations Log and tell the supervisor at once

### Task 11: Write the paper (Weeks 6–7, by 22 January)
**Files:** `paper/main.tex` (Springer LNCS template), `paper/figures/`

- [ ] Introduction (~900 words): the cost problem, code-mixing as a form of distribution shift, a safe novelty statement
- [ ] Related work (~900 words): routing/cascades, code-mixing, Vietnamese social media NLP
- [ ] Method (~1,200 words): `mixlid`, features, router, cost model
- [ ] Experimental setup (~800 words): data, splits, baselines, metrics, statistics
- [ ] Results (~1,200 words): H1 → H2 → H3 → H5, with the routing-curve figure
- [ ] Analysis + Limitations (~800 words): exploratory results, escalation-attack risk, licences, data size
- [ ] Send to the supervisor for comments before 22 January

### Task 12: Revise and submit (Week 8, by 31 January)
**Files:** `paper/main.pdf`, `paper/submission-checklist.md`

- [ ] Revise following the supervisor's comments
- [ ] Final check: page count, anonymity (if ICCCI requires it), every number matches `results/`, the novelty statement matches Task 10
- [ ] Submit to the ICCCI system before **1 February 2027** (**you submit it yourself**)
- [ ] Git tag `submission-iccci2027`

### After submission (outside the pre-registered scope)
- MixLens demo (FastAPI + ONNX INT8), a router optimisation loop with `autoresearch` on dev, an arXiv preprint if the supervisor agrees.

---

## Verification

The project (paper stage) is complete when:
- [ ] `pytest` is green for `src/mixlid/`, with tests for the syllable automaton and the CMI formula
- [ ] `lid_gold.jsonl` has 500 samples, and LID κ on 100 samples is reported
- [ ] `test.jsonl` has ≥ 1,200 samples and its hash matches the log. If it has < 300 samples with CMI > 20, a deviation is recorded
- [ ] `results/stats/summary.md` states whether H1, H2, H3 and H5 are confirmed / refuted / inconclusive
- [ ] Every exploratory result is labelled EXPLORATORY
- [ ] Every number in `paper/main.tex` can be traced to a file in `results/`
- [ ] Every citation in `refs.bib` is verified ([V])
- [ ] The paper is submitted before 1 February 2027, or a decision to move to ACIIDS 2028 is recorded in the log

## Deviations Log

Every change to scope, method or data after pre-registration is recorded in `knowledge/_meta/log.md`, with the date, the reason and the slug `vi-en-codemix-cmi`. The hypotheses in this file are never edited silently.
