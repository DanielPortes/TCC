# IMPLEMENT

## Agent Mission

You are not here to "keep exploring." You are here to close the remaining answers for the thesis with autonomy, rigor, and stopping criteria.

Your work ends when there is enough evidence to answer:

- which final scope should be delivered
- which pipeline is reliable enough
- which metrics and plots belong in the final version
- which hypotheses must be abandoned

## Mandatory Reading Order

1. `AGENTS.md`
2. `PLAN.md`
3. `STATUS.md`
4. `scripts/ablation/README.md`
5. `scripts/ablation/run_tcc_ablation.py`
6. `configs/ablation_new/*.yaml`
7. `configs/base_config.yaml`
8. `src/models/*.py`
9. `src/data/datasets.py`
10. `src/data/imputation.py`
11. `src/training/trainer.py`

## Working Rules

- Work from the existing code and artifacts before creating new hypotheses.
- Audit integrity before trusting any older result.
- Do not assume `seq2seq_attention` is the best model just because it was the main family.
- Do not assume `PM2.5` with two stations and `48 -> 24` must remain the final scope.
- If there is strong evidence to change target, horizon, or number of stations, propose the pivot and run the minimum validation required.
- Use papers and open repositories only to compare plausible approaches for real, short, noisy time series with missing data.
- Do not import benchmark techniques that are not compatible with the dataset or with the thesis deadline.

## Execution Mode

### Step 1. Build an Evidence Ledger

Before running anything large:

- locate the relevant ablation summaries and runs
- register contradictions between docs, configs, and results
- list existing analysis scripts that can still be reused
- identify the last reliable pipeline state

Update `STATUS.md` with:
- confirmed facts
- contradictions
- active hypotheses
- next steps

### Step 2. Audit Pipeline Reliability

You must verify at least:

- temporal split
- leakage from imputation, normalization, and window construction
- metric coherence
- coherence between validation score and final metrics
- training stability
- possible code errors that distort results or memory behavior

If you discover a critical bug:
- stop interpreting older results
- fix the problem
- update `STATUS.md`
- rerun only the minimum needed for revalidation

### Step 3. Understand the Dataset Deeply

Investigate:

- missingness by target, variable, station, and period
- distribution of peaks and events
- daily, weekly, and annual seasonality
- relationship between `PM2.5`, `PM10`, and covariates
- difference between learning with one station and with two
- how much of the error seems to come from lack of signal versus modeling

If the conclusion is that the official problem is poorly conditioned:
- compare smaller scopes
- document clearly why the pivot improves the scientific quality of the thesis

### Step 4. Compare a Small Number of Candidate Scopes

Always work with a small decision matrix. Do not open dozens of fronts.

Minimum expected:
- current official scope
- simplified single-station version
- version with `PM10` if that appears more predictable
- version with a shorter horizon if 24 hours is too weak

For each scope, produce:
- technical viability
- methodological risk
- computational cost
- metric quality
- expected thesis narrative quality

### Step 5. Run the Minimal Final Campaign

Every new campaign must answer one concrete question, for example:

- is the selection score choosing the right model?
- is `PM10` actually more predictable than `PM2.5` in this dataset?
- does using only one station improve stability and interpretation?
- does a shorter horizon save the forecast problem without losing relevance?

Rules:
- always validate first with a smoke test
- limit the number of runs per question
- do not repeat broad tuning without a new justification
- reuse existing analysis scripts and reports

### Step 6. Close the Delivery Package

At the end, you must leave ready:

- chosen final scope
- backup scope
- comparative table of candidates
- final metric set
- final plot set
- list of limitations
- list of what was discarded and why

## External Research

You are allowed to:

- search for papers
- search for open repositories
- compare approaches with related work
- gather references on environmental time series and pollutant forecasting

But you must follow these rules:

- prioritize primary sources
- prefer methods that are plausible for small, noisy data with missingness
- avoid SOTA hype if the gain is not realistic in this context
- turn external reading into decision criteria, not into a collection of ideas

## Quality Criterion

The best result is not the most sophisticated model.

The best result is the most defensible scope that:

- works reproducibly
- has honest metrics
- has decent plots
- has a clear methodological narrative
- can be explained and defended without forcing conclusions

## Completion Criterion

End the investigation when you can answer objectively:

1. What is the final thesis scope?
2. Which pipeline supports that scope?
3. Which results go into the thesis?
4. Which older results remain as legacy or discarded exploration?

Until that is closed, continue working and keep `STATUS.md` updated.
