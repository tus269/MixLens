> **English translation, made on 2026-12-24 after the result was known.** The original is in Vietnamese (`input/ideas/sentimix-routing-design.md` in the working repository, the path used in the research log). It was committed on 2026-12-24, before any LLM call, training run or access to the test files, as `1a74271aa9e3`; the SHA-256 of the file is `dca263e0b60bf38527e35b29b0296cc598dd8a633dbc46eeaff2e6051f51c57a`. The working repository is not published, so readers cannot check this independently. Where the two differ, the original counts. The results are in [`sentimix_routing_dev.json`](../results/exploratory/sentimix_routing_dev.json) and [`sentimix_routing_test.json`](../results/exploratory/sentimix_routing_test.json) and in the research log.

# Rule P: routing on SentiMix Hinglish

**Status: approved by the user on 2026-12-24**, before any LLM call, training or opening of the test set. Sections 3 to 7 are not changed from this point on.

## 1. Why, and what is already known
The current paper is doubted on three points: a single annotator, few heavily mixed comments, and an LLM weaker than the small models. SentiMix Hinglish has labels from several annotators, about half of its texts have CMI > 20, and it has one source (Twitter).

The paper must state:
- The experiment was devised **after the H2 result was known** and after reviewers' comments. It does not change H2.
- Rule L (2026-12-23) already showed on dev that code-mixing does not help to detect XLM-R's errors, and decided to stop and to measure the LLM only if there was a signal. Rule P **drops that decision to stop**. Reason: detecting errors differs from routing, because routing also depends on where the LLM is right.
- Dev was used under rule L. **Test has not been opened**, so the conclusion rests on test only.

## 2. Question
> When the router already knows confidence and text length, do code-mixing features raise macro-F1 after routing?

## 3. Data and models
- **Data:** train and dev as cleaned under rule L (13,761 / 2,984 texts). Test (about 3,000 texts) is cleaned with the same code; texts that also occur in train or dev and repeated texts are dropped. The number dropped is reported.
- **Small model:** XLM-R base, settings of the paper, seeds 13 / 42 / 2027. Retrained once because the old checkpoints were not kept; dev and test predictions come from the same new checkpoint. PhoBERT is not used (Vietnamese only).
- **LLM:** Qwen3.6-27B, same endpoint and settings as in the paper, one text per call.
- **Prompt:** in English, states the three labels as in SentiMix, with 15 examples drawn at random from train (5 per label, seed 2027). The user approves the wording before any call. No edits after the dev result is seen.
- **Code-mixing features:** CMI, I-index, number of switch points and share of English words, computed from the language labels that come with the corpus. `mixlid` is not used because it covers Vietnamese and English only. The other two features of the paper (share of `unk`, share of words without diacritics) do not apply.

## 4. Routers
Logistic regression as in the paper (standardised, C = 1, 5 folds on dev). Target: the small model is wrong and the LLM is right; if any seed has fewer than 150 positives, the fallback target of the paper is used.

| Router | Features |
|---|---|
| A | p_max, margin, entropy, log length |
| **B** | **A + the four code-mixing features** |

A and B differ only in code-mixing. The routers are fitted on dev and scored once on test.

## 5. Main test
- Difference in macro-F1 **B − A**, mean of three seeds, when **exactly** 10 / 20 / 30% of the test texts are sent. Exact budgets make both routers send the same number; otherwise, with a stronger LLM, the router that sends more would gain unfairly.
- Bootstrap over texts with 1,000 resamples (seed 2027), one-sided p, Holm over the 3 comparisons, 95% confidence intervals.

| Result on test | Conclusion |
|---|---|
| Some difference > 0 with p_Holm < 0.05 | **Code-mixing helps** on Hinglish |
| Row above not met, and all three upper bounds < 0.0075 | **No useful gain** |
| Otherwise | **Unclear** |

The threshold 0.0075 is less than half of the gain from routing by confidence on Vietnamese (0.017 to 0.018 at the 20% budget).

**Power**, from simulation with the real XLM-R and a simulated LLM (30 to 180 runs per level, so only an estimate):
- No true effect: false alarms in about 5%.
- True effect of about +0.01: mostly detected (72 to 88% with only half of the test texts).
- Effects below +0.004: easily missed.

## 6. Conditions before the test labels are opened
1. Dev macro-F1 of every XLM-R seed ≥ 0.55.
2. Unreadable LLM answers < 1%.
3. On dev, routing by confidence beats the small model at one budget or more (95% lower bound > 0). If not, the LLM does not help and the comparison is meaningless: stop and report dev only.

**B − A on dev is not a condition.** Test is opened whichever way dev points, so that results are not selected. The test labels are read by the code only once, after the analysis code is committed.

## 7. Descriptive only
R-full minus R-conf as in H2; results for CMI ≤ 20 and > 20; number of labels that the LLM corrects and spoils; macro-F1 of the LLM and of XLM-R; the main comparison without texts that are at least 80% English. Every cell is reported.

## 8. Reporting commitment
Any result goes into the paper. If "helps", the conclusion, the abstract and possibly the title must be rewritten. No Spanglish, other LLM or other features are tried to rescue the result.

## 9. Limits
- Hindi–English is not Vietnamese–English. This does not show that the author's Vietnamese labels are right.
- Two people labelled each text and only texts with matching labels were kept; original agreement was 55%. The remaining set is easier than real data.
- The word-level language labels were assigned automatically and are noisy, which may hide a small effect.
- The data have been public since 2020, so the LLM may have seen texts and labels. This cannot be checked.
- One small model, one LLM.

## 10. Cost and steps
About 6,000 calls, estimated at 1.5 USD; **cap of 3 USD**, stop when it is reached. Kaggle is free and stays private.

1. The user approves the rule, then it is committed.
2. The code and tests are written (synthetic data) and the prompt is drafted; the user approves the prompt.
3. Kaggle: train 3 seeds, predict dev and test. Only the test texts are uploaded, **without labels**.
4. The user runs the LLM on dev; section 6 is checked.
5. With the user's permission: LLM on test, then the labels are opened and scored once.
6. Write the log and revise the paper.
