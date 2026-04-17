# PLAN

## Core Objective

Exit the "just one more attempt" loop and converge on a thesis that is defensible, relevant, and reproducible.

The goal is not to prove that the current pipeline is perfect. The goal is to determine, with enough evidence, what the best technical scope is that can still be delivered well from this repository.

## Source of Truth

- `AGENTS.md` defines the current pipeline scope and the divergences between the old report and the current code.
- The code and the generated artifacts matter more than memories of older experiments.
- The current official flow starts from `scripts/ablation/run_tcc_ablation.py`.
- The latest consolidated summary of the official ablation is `runtime/reports/ablation/tcc_ablation_20260320_152900.json`.

## Questions That Must Be Answered

1. Is the current pipeline methodologically reliable enough to support the thesis?
2. Is there any bug, leakage, metric error, split error, logging error, or evaluation error that invalidates past conclusions?
3. Is `val/selection_score` aligned with what the thesis actually needs to show?
4. Does the dataset contain enough signal to support `PM2.5` forecasting in the official `48 -> 24` setting with two stations?
5. If not, what is the smallest pivot that can still save the work with technical honesty?
6. Should the final scope remain `PM2.5`, switch to `PM10`, use a single station, shorten the horizon, or combine these changes?
7. Which tables, metrics, and plots must exist for the final delivery?

## Decision Principles

- Reducing scope is better than forcing a weak thesis with too much complexity.
- Do not assume that the most sophisticated architecture is the best option for this dataset.
- Do not interpret results before auditing pipeline integrity.
- Do not launch large campaigns before validating hypotheses with audits and small tests.
- Pivoting target, horizon, or number of stations is allowed if technically justified.
- Every decision must become traceable evidence, not intuition.

## Work Phases

### Phase 1. Audit What Already Exists

Objective:
map what has already been tested, what is reliable, what is contradictory, and what can be discarded.

Deliverables:
- an inventory of the truly relevant experiments
- a list of suspected bugs, leakage, overfitting, saturation, or misaligned metrics
- a list of reusable artifacts for the thesis defense

Expected output:
a clear decision about which older results can still be used.

### Phase 2. Deep Dataset Diagnosis

Objective:
understand the real limits of the problem before insisting on architecture.

Investigate:
- missingness by station, variable, period, and target
- size and distribution of gaps
- peak behavior
- daily and weekly seasonality and repetition
- differences between `PM2.5` and `PM10`
- differences between using two stations and using one station
- the possibility that the data has too little predictive signal for 24-hour forecasting

Expected output:
a viability table by target, station setup, and horizon.

### Phase 3. Protocol and Metric Audit

Objective:
verify whether the training and selection procedure is coherent with the thesis narrative.

Investigate:
- temporal split
- validation and test choice
- the `val/selection_score` formula
- alignment between selection score, MAE/RMSE, and peak error
- the effect of `residual_learning`, `log_target`, stride, and scheduled sampling
- the real impact of imputation and feature sets

Expected output:
a decision on whether to keep the current criterion, correct it, or complement it with another primary reading.

### Phase 4. Candidate Scope Matrix

Objective:
compare a small number of defensible paths instead of continuing endless tuning.

Minimum scopes to compare:
- A. current official scope: `PM2.5`, 2 stations, `48 -> 24`
- B. `PM2.5`, 1 station, `48 -> 24`
- C. `PM10`, 1 or 2 stations, `48 -> 24`
- D. `PM2.5`, shorter horizon if the 24-hour problem is too weak

For each scope, answer:
- is it viable?
- is it reproducible?
- does it produce defensible metrics and plots?
- does it fit the deadline?

Expected output:
selection of one final scope and one backup scope.

### Phase 5. Minimal Final Campaign

Objective:
run only what is still needed to close the answers.

Rules:
- use a smoke test before any long campaign
- avoid large grids
- every new round must answer one specific question
- stop expanding experiments once the decision is already supported

Expected output:
the final set of runs, tables, and plots for delivery.

### Phase 6. Thesis Evidence Package

Objective:
leave everything ready for writing and defense.

Minimum deliverables:
- comparative table of final candidates
- global metrics and peak metrics
- forecast plots on representative windows
- distribution and missingness plots
- formal justification of the chosen scope
- explicit list of limitations

## Success Criteria

The work is ready to move into writing when:

- the final scope has been decided
- there is an honest technical explanation for the choices made
- there is enough evidence that the final pipeline has no critical errors
- there is a clear baseline
- there are metrics and plots good enough to sustain the narrative
- there is an explicit "do not do" list to prevent more weeks of directionless trial and error

## Stopping Criteria

Stop searching for new architectures when at least one of these becomes clear:

- the main limitation is the data, not the architecture
- more complex models do not bring reliable gains
- a smaller scope delivers a better and more defensible story
- the cost of new experiments does not change the practical thesis conclusion
