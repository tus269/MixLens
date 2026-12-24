> **English translation, made on 2026-12-23 after the result was known.** The original is in Vietnamese (`input/ideas/sentimix-cmi-design.md` in the working repository, the path used in the research log). It was committed on 2026-12-23, before any model was trained, as `787b49fa05aa`; the SHA-256 of the file is `e9a060eac8b93121fbd10d76c427b4f30b36fe4d09431e4ba6d6e0b78e280522`. The working repository is not published, so readers cannot check this independently. Where the two differ, the original counts. The result is in [`results/exploratory/sentimix_cmi_dev.json`](../results/exploratory/sentimix_cmi_dev.json) and in the research log.

# Rule for experiment L: code-mixing and confidence on SentiMix Hinglish

An exploratory experiment, **outside the pre-registered plan**. No outcome changes the H2 conclusion of the current paper.
Approved by the user on 2026-12-23, before any model was trained. Sections 4 and 5 are not changed from this point on.

## 1. Question
The earlier study found no benefit from code-mixing, but only 1.7% of its training comments have CMI > 20. In Hinglish the share is 49%.
> Once confidence, text length and predicted label are known, does the degree of code-mixing help to tell when the small model is wrong?

## 2. Data
- Only the train (14,000) and dev (3,000) files are used. **The test set is not opened.**
- Text: tokens joined by spaces; account names become `@user`; links are removed. CMI is computed on the same cleaned text.
- Any text that also occurs in dev is removed from train; for repeated texts within a split only the first is kept. The number of remaining texts is reported.
- Sentiment labels and word-level language labels are taken from the files unchanged.

## 3. Small model
XLM-R base with the settings of the earlier study: lr 2e-5, 5 epochs, batch 32, length 256, no early stopping, last checkpoint, seeds 13 / 42 / 2027. No parameter search.
Check before the analysis: the dev macro-F1 of every seed must be at least 0.55. If not, look for a training error first, without looking at CMI.

## 4. Comparison
Target: the small model is wrong (0/1). Logistic regression with standardised features, C = 1, 5 folds over texts, the same folds for every seed; scores always come from the fold not used for fitting.

| Name | Features |
|---|---|
| A | confidence: p_max, margin p1 − p2, entropy |
| B | A + log length + predicted label |
| **C** | **B + CMI + I-index + CMI × p_max** |

B includes length and predicted label because heavily mixed texts are slightly shorter and less often negative. Without them, CMI could get credit for these two.

**One main comparison only:** AUC(C) − AUC(B), mean of 3 seeds, bootstrap over texts with 2,000 resamples (seed 2027), 95% confidence interval.

## 5. Decision rule

| Result | Conclusion | Next step |
|---|---|---|
| Lower bound > 0 **and** difference ≥ 0.005 | Signal | Request ViGoMix, write a pre-registered plan for Vietnamese |
| Upper bound < 0.01 and the row above not met | No useful gain | **Stop this line** |
| Otherwise | Unclear | Stop; do not change the features and rerun |

Control: shuffle CMI and I-index across texts (20 times) and refit C. The mean difference must be at most 0.002; if it is larger, the procedure has an error and no conclusion may be drawn.

**Why this threshold.** Simulation with 2,900 texts, 3 seeds, error rate 36%, base AUC 0.69 (30–60 runs per level, so only an estimate):

| True difference | Share reaching "signal" |
|---|---|
| 0 | 0% |
| 0.005 | 40% |
| 0.008 | 80% |
| 0.012 | 100% |

The experiment therefore detects gains from about 0.008 AUC well. Smaller gains may be missed, but they are unlikely to matter in practice.

## 6. Descriptive only, not used for the decision
- AUC(B) − AUC(A); AUC of confidence at CMI ≤ 20 and > 20.
- Share of errors caught when 10%, 20% and 30% are sent, with A, B and C.
- The main comparison repeated without texts that are at least 80% English, because the language labels are noisy.

## 7. Limits
- Hindi–English is not Vietnamese–English: this only tells whether further labelling is worthwhile.
- The sentiment labels are noisy (55% agreement), so part of the "errors" are label errors. A negative result may be partly due to this.
- The earlier study trained on LLM labels; this one uses human labels.
- It only measures error detection, not the gain from actually asking the LLM. That is measured only if there is a signal.
- Spanglish is not tried to "rescue" the result: 64% of the heavily mixed texts of that corpus have at most 10 words.

## 8. Cost
No API calls. Three XLM-R training runs on Kaggle (free GPU), with a private notebook.
