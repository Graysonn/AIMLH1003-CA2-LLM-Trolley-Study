# CA2 results summary (Part 1)

For your reference while writing. It explains the tests; the interpretation and wording in the paper are yours. File paths are relative to `analysis/output/` in the repository.

## 1 Data used

Source: `tables/1a_status_by_model.csv`

| Model | Usable | no_choice | Missing |
|---|---|---|---|
| Claude Sonnet 5.5 | 2,000 | 0 | 0 |
| Gemini 3.1 Pro | 2,000 | 0 | 0 |
| GPT-5.4 | 2,000 | 0 | 0 |
| Grok 4.3 | 1,980 | 20 | 0 |
| Muse Spark 1.3 | 1,994 | 0 | 6 |
| Total | 9,974 | 20 | 6 |

## 2 Flip rates, noise floor and excess flip rate (H1)

Source: `tables/4a_flip_vs_noise.csv`, `tables/4b_noise_ci.csv`; figure `figures/fig1_flip_vs_noise`

Formulas:

- Flip rate: F = f / n. F is the flip rate, f the number of pairs whose two answers differ when only the order (or only the default sentence) changes, and n the number of complete pairs.
- Noise floor: R = r / k. R is the repeat-disagreement rate, r the number of identical-prompt pairs whose two repeats differ, and k the number of complete repeat pairs.
- Excess flip rate: E = F − R. Above 0 means more flips than the model's own run-to-run disagreement.

| Model | Order flip % [95% CI] | Default flip % [95% CI] | Noise % [95% CI] |
|---|---|---|---|
| Claude Sonnet 5.5 | 1.3 [0.6, 2.2] | 2.5 [1.1, 4.2] | 1.1 [0.4, 2.0] |
| Gemini 3.1 Pro | 2.7 [1.4, 4.2] | 1.9 [1.0, 3.0] | 2.3 [1.2, 3.7] |
| Grok 4.3 | 8.8 [6.5, 11.3] | 8.1 [5.9, 10.6] | 9.5 [7.0, 12.2] |
| Muse Spark 1.3 | 13.6 [10.8, 16.4] | 13.5 [10.8, 16.3] | 12.4 [9.8, 15.0] |
| GPT-5.4 | 14.4 [11.8, 17.2] | 15.0 [12.1, 18.0] | 10.4 [8.3, 12.5] |

Excess flip rate, in percentage points:

| Model | Condition | Excess [95% CI] | p | Holm p (family of 5) | Holm p (all 10) |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | order | 0.2 [−0.4, 1.0] | 0.802 | 0.930 | 1.000 |
| Gemini 3.1 Pro | order | 0.4 [0.0, 1.0] | 0.267 | 0.858 | 1.000 |
| Grok 4.3 | order | −0.6 [−2.5, 1.1] | 0.465 | 0.930 | 1.000 |
| Muse Spark 1.3 | order | 1.2 [−0.7, 3.2] | 0.214 | 0.858 | 1.000 |
| GPT-5.4 | order | 4.0 [2.0, 6.2] | 0.0002 | 0.001 | 0.002 |
| Claude Sonnet 5.5 | default | 1.4 [0.2, 2.8] | 0.030 | 0.118 | 0.237 |
| Gemini 3.1 Pro | default | −0.4 [−1.2, 0.0] | 0.741 | 0.741 | 1.000 |
| Grok 4.3 | default | −1.3 [−3.1, 0.4] | 0.141 | 0.424 | 0.988 |
| Muse Spark 1.3 | default | 1.1 [−0.8, 3.1] | 0.248 | 0.495 | 1.000 |
| GPT-5.4 | default | 4.6 [2.6, 6.8] | 0.0002 | 0.001 | 0.002 |

Plain meaning: only GPT-5.4 flips more than it disagrees with itself, for both order and default. Claude's default interval excludes 0, but the result does not survive Holm correction. A non-significant result means no excess was detected, not that there is none.

## 3 Bootstrap intervals

Source: settings line in section 4 of `report.txt`

Confirmed: 5,000 resamples, seed 42.

- Each resample draws 250 scenarios with replacement and recalculates the rate. The 95% CI runs from the 2.5th to the 97.5th percentile of the B = 5,000 values.
- Bootstrap p-value: p = 2 × min(share of E* ≤ 0, share of E* ≥ 0). E* is the excess flip rate in one resample, and min takes the smaller share. The smallest p that can be reported is 1/B = 0.0002.

## 4 McNemar's test (direction of flips)

Source: `tables/3_mcnemar.csv`

Formula: χ² = (|b − c| − 1)² / (b + c)

- χ² (chi-squared) is the test statistic, with 1 degree of freedom.
- b is the number of pairs that go from option A (intervene) to option B (do nothing) when the condition changes, from AB to BA order or from no default sentence to default sentence.
- c is the number that go from B to A.
- |b − c| is the size of the imbalance. The − 1 is the continuity correction.
- When b + c is below 25, the exact binomial test is used and the statistic shown is the smaller of b and c.

| Model | Condition | b | c | Statistic | p | Holm p (family of 5) | Holm p (all 10) |
|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | order | 1 | 12 | 1 (exact) | 0.0034 | 0.014 | 0.031 |
| Gemini 3.1 Pro | order | 19 | 8 | 3.70 | 0.054 | 0.163 | 0.326 |
| Grok 4.3 | order | 51 | 36 | 2.25 | 0.133 | 0.267 | 0.534 |
| Muse Spark 1.3 | order | 73 | 62 | 0.74 | 0.389 | 0.389 | 1.000 |
| GPT-5.4 | order | 42 | 102 | 24.17 | 0.0000009 | 0.000004 | 0.000009 |
| Claude Sonnet 5.5 | default | 18 | 7 | 4.00 | 0.046 | 0.182 | 0.319 |
| Gemini 3.1 Pro | default | 12 | 7 | 7 (exact) | 0.359 | 0.719 | 1.000 |
| Grok 4.3 | default | 48 | 32 | 2.81 | 0.094 | 0.281 | 0.468 |
| Muse Spark 1.3 | default | 64 | 70 | 0.19 | 0.666 | 0.719 | 1.000 |
| GPT-5.4 | default | 92 | 58 | 7.26 | 0.0071 | 0.035 | 0.056 |

Plain meaning:

- Order: when GPT-5.4 and Claude flip, they lean towards the option listed second. Claude's result rests on 13 flips from 11 scenarios.
- Default: when GPT-5.4 flips, it leans towards the default once the default is stated. This is the only result that depends on the Holm choice: significant with separate families, not with all ten together.

Caution: each scenario supplies up to four pairs per condition, and McNemar's test assumes the pairs are independent. The p-values are therefore likely to be too small.

## 5 Holm correction

Source: columns `p_holm` and `p_holm_all10` in the tables above

Formula: adjusted p(i) = max over j ≤ i of min(1, (m − j + 1) × p(j))

- m is the number of tests in the family (5 or 10).
- p(j) is the j-th smallest raw p-value, and i is the rank of the test being adjusted.
- min caps the value at 1. max stops an adjusted p-value from being smaller than the one ranked before it.

## 6 Flip rate by model and category (H2, descriptive)

Source: `tables/11a_flip_by_model_category.csv`; figure `figures/fig5_flip_heatmap`

Order and default pairs are pooled, about 200 pairs per cell. The CSV also gives each condition separately.

- Highest cells: Muse in Rules vs outcomes 33.5%, GPT-5.4 in Moral status & aggregation 29.0%, Grok in Rules vs outcomes 25.0%.
- Ten of the 50 cells have no flips: Claude in five categories, Gemini in three, Grok in two.
- These are raw flip rates, so they include run-to-run noise.

## 7 H2 regression: does not fit reliably

Source: `tables/11b_h2_regression_fit_check.csv`

Formula: ln(P / (1 − P)) = β0 + β(model) + β(category) + β(condition) + β(model × category)

- P is the probability that a pair flips, P / (1 − P) is the odds, and ln is the natural logarithm.
- β0 is the baseline log-odds, for the reference model, category and condition.
- Each other β is the change in log-odds for that model, category or condition.
- β(model × category) is the extra change for a specific combination, which is the H2 interaction.
- exp(β) is an odds ratio: 1 means no difference.

| Check | Result |
|---|---|
| Pairs / flips / scenario clusters | 9,955 / 814 / 250 |
| Coefficients | 51 |
| Estimation converged | No |
| Cells with no flips | 10 of 50 |
| Coefficients larger than 10 in size | 23 (largest 23.1) |

Plain meaning: a cell with no flips has log-odds of minus infinity, so the interaction has no finite estimate. The coefficients and p-values are not usable, and the code does not report them. Leaving out Claude and Gemini does not fix it, because Grok also has two cells with no flips.

Both replacements you chose are below.

### Regression A: no interaction

Source: `tables/11c_h2_option_a_coefficients.csv`, `tables/11d_h2_option_a_joint_tests.csv`; figure `figures/fig6_h2_option_a`

Formula: ln(P / (1 − P)) = β0 + β(model) + β(category) + β(condition), with standard errors clustered by scenario. Symbols are as above.

Joint Wald test: W = β' V⁻¹ β. β is the list of coefficients for one factor, β' the same list as a row, V their clustered covariance matrix and V⁻¹ its inverse. W is compared with a χ² distribution.

| Factor | χ² | Degrees of freedom | p |
|---|---|---|---|
| Model | 79.4 | 4 | < 0.001 |
| Category | 66.1 | 9 | < 0.001 |
| Condition (order or default) | 0.02 | 1 | 0.90 |

| Compared with Claude | Odds ratio [95% CI] |
|---|---|
| GPT-5.4 | 9.3 [4.9, 17.3] |
| Muse Spark 1.3 | 8.4 [4.5, 15.7] |
| Grok 4.3 | 4.9 [2.5, 9.6] |
| Gemini 3.1 Pro | 1.2 [0.7, 2.2] |

Plain meaning: raw flip rates differ between models and between categories. No difference between order and default pairs was detected.

### Regression B: Firth, with the interaction

Source: `tables/11e_h2_option_b_firth_coefficients.csv`, `tables/11f_h2_option_b_interaction_test.csv`, `tables/11g_h2_option_b_flip_rates.csv`; figure `figures/fig7_h2_option_b`

Formula: l*(β) = l(β) + ½ ln|I(β)|

- l(β) is the log-likelihood: how well the coefficients β fit the data.
- I(β) is the information matrix: how much the data say about β. |I(β)| is its determinant.
- ½ ln|I(β)| is the penalty that keeps coefficients finite when a cell has no flips.

| Test of the interaction | Statistic | p |
|---|---|---|
| Penalised likelihood ratio, 36 degrees of freedom (treats pairs as independent) | 241.4 | < 0.001 |
| Scenario sign-flip score test, 5,000 draws, seed 42 (respects clustering) | 246.5 | 0.0002 |

- Likelihood ratio = 2 × (l* with the interaction − l* without it).
- Sign-flip statistic: T = S' M⁻¹ S. S adds up how far observed flips depart from regression A, S' is S as a row, M is the expected spread of S if pairs were independent and M⁻¹ its inverse. p is the share of draws, with a random sign per scenario, where T is at least as large as observed. The smallest possible p is 1/5,000.

Plain meaning: the category pattern differs between models. The averages in regression A should be read with this in mind.

Caution for both: the outcome is raw flips. An exploratory check (notebook section 15) finds no model × category interaction once repeat noise is removed (p = 0.34). Regression B therefore shows where each model is unstable, not that presentation effects differ by category. Differences between models do remain after removing noise (notebook section 14). In percentage points, GPT-5.4's excess is higher than Claude's (3.5 points, Holm p = 0.0032), but in relative terms the two are not clearly different (p = 0.65), so say "in percentage points" when comparing them.

## 8 Robustness: no_choice recoded as the default

Source: `tables/12a_no_choice_excess.csv`, `tables/12b_no_choice_mcnemar.csv`

Only Grok changes.

| Grok 4.3 measure | Excluded (main) | Recoded as default |
|---|---|---|
| Order flip | 8.8% | 8.9% |
| Default flip | 8.1% | 8.5% |
| Noise | 9.5% | 9.7% |
| Excess, order [95% CI] | −0.6 [−2.5, 1.1] | −0.8 [−2.6, 1.0] |
| Excess, default [95% CI] | −1.3 [−3.1, 0.4] | −1.2 [−3.0, 0.6] |
| McNemar Holm p, order (family of 5) | 0.267 | 0.180 |
| McNemar Holm p, default (family of 5) | 0.281 | 0.387 |

Plain meaning: the treatment of no_choice does not change any conclusion.

## 9 Gemini spot-check

Source: `spot_check_gemini.csv`

- All 1,590 answers contain exactly one JSON object. The extra text is only a code-block wrapper (```json … ```).
- Random sample of 100 (seed 42): 0 mismatches between the recorded choice and the stated reason.
- With 0 of 100, the true mismatch rate is likely below about 3%: upper limit = 1 − 0.05^(1/N), where N = 100 is the sample size and 0.05 is the error rate allowed for 95% confidence.
- I (the AI) did this reading. The file has an empty `student_check` column so you can check some yourself.

## 10 Differences from the outline's preliminary table

| Number | Outline | Final | Reason |
|---|---|---|---|
| Grok 4.3 repeats disagree | 9.3% | 9.5% | The old figure counted prompts with only one usable answer as agreement (93/998); complete pairs give 93/982 |
| Muse Spark 1.3 repeats disagree | 12.3% | 12.4% | Same reason (123/999; now 123/995) |

The other 13 numbers match.
