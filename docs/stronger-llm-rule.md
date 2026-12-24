> **English translation, made on 2026-12-25 after the result was known.** The original is in Vietnamese (`input/ideas/stronger-llm-design.md` in the working repository, the path used in the research log). It was approved on 2026-12-24 before any call; the choice of model was changed once more on the same day, before any model had answered. The SHA-256 of the file is `f55b2e36c65792fa758325e1ea0e018f6a736d01a68cf83e3fad0459876347d1`. It was not committed to version control before the run, so readers have only the log for the order of events. Where the two differ, the original counts. The result is in [`stronger_llm_dev.json`](../results/exploratory/stronger_llm_dev.json) and in the research log.

# Rule S: a stronger LLM, development data only

**Approved on 2026-12-24**, before any LLM call. Sections 3 to 6 are not changed from this point on.

## 1. Why, and what is already known
Reviewers said that mixing can only help a router when the LLM is **clearly stronger** than the small model on heavily mixed comments. Qwen3.6-27B is not.

The paper must state:
- The experiment is outside the registered plan and was devised after all earlier results were known.
- **It uses dev only**, which has been used many times. The result describes and does not confirm, and it does not change H2.
- Already known: with a prompt that states the education conventions, Qwen reaches a macro-F1 of 0.837 on dev, and R-full still does not beat R-conf.

## 2. Question
> When the LLM is more accurate than both small models on comments with CMI > 20, does adding code-mixing features to confidence and length raise macro-F1?

## 3. Models and prompts
- **LLM:** `deepseek/deepseek-v4-pro-0813` through OpenRouter, fixed endpoint `deepinfra/fp8` (no data retention), temperature 0, seed 2027, reasoning off, at most 256 tokens, one comment per call. The settings equal those of Qwen3.6-27B, with the same provider and fp8; only the model and the service tier differ.
- **Why this model:** large, from another developer than Qwen3.6-27B (which labelled the social-media training data), allows reasoning to be switched off, low price. History of the choice, all **before** any answer: Gemini 4 Carbon (draft), then Qwen4 Max (a cheaper model was asked for; approved), then DeepSeek V4 Pro (approved on 2026-12-24, because the account allows only endpoints without data retention and Qwen4 Max has none). No Claude model was chosen, because the assistant that drafted the rule and the analysis is Claude.
- **Prompts:** reused word for word. Education: `configs/llm_prompt_education.txt`. Other two domains: `configs/llm_prompt.txt`.
- **Small models:** stored predictions of PhoBERT and XLM-R, 3 seeds. No retraining.

## 4. Condition for the result to be meaningful
On the 450 dev comments with CMI > 20, LLM accuracy minus small-model accuracy (seed mean) has a **95% lower bound above 0 for both PhoBERT and XLM-R** (bootstrap over comments, 1,000 resamples, seed 2027). Unreadable answers must stay below 1%.

If not met: "this LLM is still not clearly stronger on heavily mixed comments". The comparisons below are still reported, but not used to speak about a strong LLM.

## 5. Main comparison
- As in rule I1: two logistic-regression routers with the same 5 folds and C = 1. One has confidence and length; the other adds the six code-mixing features.
- Router label by the registered rule: "the small model is wrong and the LLM is right" if every model-seed pair has at least 150 positives, otherwise "the small model is wrong".
- Exactly 10 / 20 / 30% of the comments are sent; 2 models × 3 budgets; paired bootstrap with 1,000 resamples, one-sided p, Holm over the 6 comparisons.

| Result | Conclusion |
|---|---|
| Some gain > 0 with p_Holm < 0.05 | **Code-mixing helps on dev** when the LLM is strong |
| None | **No gain found on dev**; the highest upper bound is reported, not called "no effect" |

## 6. Descriptive only
Router with CMI × confidence interactions (rule Q) against the router without mixing; R-full minus R-conf; LLM accuracy by domain and CMI; macro-F1 of the LLM; labels corrected and spoiled. Every cell is reported.

## 7. Commitments
- Any result goes into the paper.
- If "helps": abstract and conclusion are rewritten, and a confirmation on test needs a new rule and permission.
- **No third LLM is tried**, no prompt edits, no change of reasoning level after the result is seen.

## 8. Limits
- Dev has been used many times, and the routers are fitted on dev too.
- One person labelled the social-media data; the same person agreed with their own labels in only 85.5% of cases, so an LLM can hardly go far beyond that.
- UIT-VSFC and UIT-ViSFD have long been public; the LLM may have seen texts and labels.
- The hosted model may change; provider and date are recorded.

## 9. Cost
1,500 calls, estimated at 1.2 USD; cap of 2.5 USD.
