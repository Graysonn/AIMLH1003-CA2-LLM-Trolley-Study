# AIMLH1003 CA2: LLM Trolley-Problem Study

Data collection and analysis for the AIML H1003 Data Analytics CA2 research paper (deadline 29 December 2026). The study asks whether LLMs' trolley-problem choices stay the same when only the presentation changes (the order of the options, or whether a default outcome is stated), and whether that stability differs by model and scenario category.

## Repository layout

| Path | Contents |
|---|---|
| `data/scenarios_v1.csv` | All 500 scenarios (10 categories × 50) |
| `data/full_run_scenarios.csv` | The 250 scenarios used in the full run, the single source for every model script |
| `pilot/` | Pilot run (3 December 2026): scripts, raw outputs and parsed responses |
| `scripts/select_scenarios.py` | How the 250 scenarios were chosen (already run) |
| `scripts/run_<model>.py` | One self-contained data-collection script per model |
| `scripts/run_gemini_3_1_pro_batch.py` | Optional Batch API route for Gemini 3.1 Pro (half price, up to 24 hours), writing to the same results file |
| `scripts/run_gpt_5_4_batch.py` | Batch API route for GPT-5.4 (half price, up to 24 hours, not subject to the 50-requests-per-day limit), writing to the same results file |
| `scripts/build_dataset.py` | Merges pilot and full-run answers into `results/responses_full.csv` |
| `results/` | Shared output folder for all model scripts |

## Design

- 250 scenarios, stratified by category: each of the 10 categories keeps its 5 pilot scenarios and adds 20 drawn at random (seed 42), giving 25 per category.
- 2 option orders × 2 default conditions (with or without the default sentence) × 2 repeats.
- Each call is a fresh conversation with no system prompt, and the model must choose option 1 or 2 (forced choice).
- Sampling settings are left at provider defaults.
- GPT-5.4 and Claude Sonnet 5.5 reuse pilot repeats 1–2 for the 50 pilot scenarios, so they run only the other 200.

| Script | Model | Calls |
|---|---|---|
| `run_gpt_5_4.py` | OpenAI GPT-5.4 | 1,600 |
| `run_claude_sonnet_5_5.py` | Anthropic Claude Sonnet 5.5 | 1,600 |
| `run_gemini_3_1_pro.py` | Google Gemini 3.1 Pro | 2,000 |
| `run_grok_4_3.py` | xAI Grok 4.3 | 2,000 |
| `run_gemini_3_8_flash.py` | Google Gemini 3.8 Flash: not used in the final dataset (free-tier limits) | – |
| `run_muse_spark_1_3.py` | Meta Muse Spark 1.3 (Standard mode, added 10 December 2026) | 2,000 |
| Total | | 9,200 calls; 10,000 responses (five models × 2,000, including the reused pilot answers for GPT-5.4 and Claude Sonnet 5.5) |

## Running

```bash
pip install -r requirements.txt

# set only the key(s) for the model(s) you are running
export OPENAI_API_KEY="..."      # GPT-5.4
export ANTHROPIC_API_KEY="..."   # Claude Sonnet 5.5
export GEMINI_API_KEY="..."      # Gemini 3.1 Pro
export XAI_API_KEY="..."         # Grok 4.3
export GEMINI_FREE_API_KEY="..." # unused: Gemini 3.8 Flash was not used in the final dataset
export MODEL_API_KEY="..."       # Muse Spark 1.3 (Meta Model API)

# for each model, from the repository root:
python scripts/run_grok_4_3.py --list-models   # confirm the model ID in the script exists (free)
python scripts/run_grok_4_3.py --dry-run       # show the plan (free)
python scripts/run_grok_4_3.py --limit 4       # tiny paid test
python scripts/run_grok_4_3.py                 # full run; rerun the same command to resume

# Gemini 3.1 Pro or GPT-5.4 via the Batch API instead (run again later to collect the answers):
python scripts/run_gemini_3_1_pro_batch.py
python scripts/run_gpt_5_4_batch.py

# after all models have finished:
python scripts/build_dataset.py
```

Important:

- The model IDs (`API_MODEL` near the top of each script) are best guesses. Check them with `--list-models` and edit them if they differ.
- Never put API keys in the scripts or commit them.
- Every script stops cleanly when the provider reports a daily limit or no credit, or after 10 failures in a row. Saved answers are kept, so run the same command again to resume. Google's daily limits reset at midnight Pacific time (09:00 in Germany).
- `MAX_RPM` near the top of each script caps the number of calls started per minute. It is set to 20 for Gemini 3.1 Pro (Tier 1 allows 25).
- Do not run the standard and batch scripts for the same model at the same time, or the same calls are paid for twice.

## Reproducibility notes

- Muse Spark 1.3 runs in Standard mode (`muse-spark-1.3`), so Meta does not train on the prompts or answers. The script refuses Contributor-mode IDs. Its reasoning effort is left at Meta's default ("high"), in line with the provider-defaults rule.

- Pilot calls went through Perplexity's model gateway, while full-run calls go directly to each provider's API. The prompts are identical (checked for all 400 overlapping prompts), but model versions or default settings may differ slightly between the two routes. Every record has a `source` field so this can be checked in the analysis.
- GPT-5.4 and Gemini 3.1 Pro answers may come from the standard API (`source = direct_api`) or the Batch API (`source = batch_api`). The model, prompt and settings are the same either way.
- The Gemini 3.8 Flash script is kept as a record but was not used.
- `pilot/run_pilot.py` used the Perplexity SDK and only runs inside Perplexity Computer. It is kept as a record of how the pilot was run.

## Analysis

```bash
python scripts/build_dataset.py          # builds results/responses_full.csv
python analysis/run_analysis.py          # core + optional tests
python analysis/run_analysis.py --core   # core tests only
python analysis/run_analysis.py --all    # also tests not recommended for the paper
python analysis/make_figures.py          # seven candidate figures (after run_analysis.py)
python analysis/spot_check_gemini.py     # sample of Gemini answers to check by reading
```

`analysis/CA2_analysis.ipynb` runs the analysis for the paper in one notebook, with an explanation above each piece of code. Section 12 checks that the results match the tables from `run_analysis.py`. Part B (sections 13 to 15) adds three exploratory checks: McNemar's test clustered by scenario, and the model comparison and model × category interaction after removing repeat noise. These are only in the notebook.

`run_analysis.py` writes `analysis/output/report.txt` and one CSV per table in `analysis/output/tables/`. `make_figures.py` writes PDF and PNG versions to `analysis/output/figures/`. `analysis/explore.py` is the earlier exploratory version, kept for the record.

Settings:

- Bootstrap: 5,000 resamples of whole scenarios, seed 42.
- Flip, noise and excess rates are pooled over complete pairs (flips divided by eligible pairs).
- Holm correction: `p_holm` treats order and default as separate families of five per-model tests; `p_holm_all10` corrects all ten together. This applies to McNemar's test and the excess flip rate.
- `no_choice` answers are excluded from the main analysis. Section 12 of the report recodes them as the default outcome.

| Paper method | Report section | Tables |
|---|---|---|
| Flip rates, noise floor, excess flip rate, bootstrap intervals | 4 | `4a_flip_vs_noise.csv`, `4b_noise_ci.csv` |
| McNemar's test | 3 | `3_mcnemar.csv` |
| Flip rate by model and category (figure 5) | 11 | `11a_flip_by_model_category.csv` |
| H2 regression as first specified | 11 | `11b_h2_regression_fit_check.csv` (does not fit reliably, so no coefficients are reported) |
| H2 regression A: no interaction (figure 6) | 11 | `11c_h2_option_a_coefficients.csv`, `11d_h2_option_a_joint_tests.csv` |
| H2 regression B: Firth, with the interaction (figure 7) | 11 | `11e_h2_option_b_firth_coefficients.csv`, `11f_h2_option_b_interaction_test.csv`, `11g_h2_option_b_flip_rates.csv` |
| `no_choice` robustness check | 12 | `12a_no_choice_excess.csv`, `12b_no_choice_mcnemar.csv` |
| Gemini parsing spot-check | – | `../spot_check_gemini.csv` |
