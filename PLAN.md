# Thesis Completion Plan

This plan is binding.

Only work that directly advances one milestone below, or changes a listed decision, is in scope.
Everything else is exploratory drift and should be skipped.

## Locked Direction

- Final scope: `PM2.5`, `Cascata`, `48 -> 24`
- Evaluated backup scope: `PM2.5`, `Cascata`, `48 -> 12` and rejected
- Final story: repaired benchmark plus failure analysis
- Active milestone now: none; technical phase complete

## L1. Thesis Scope Lock

- Status: completed in this cycle
- Purpose: stop the repository from carrying multiple equally plausible thesis stories
- Required evidence: repaired metric contract, candidate-scope comparison table, target/station data quality check, station-level behavior from the current champion, PM2.5-specific code-coupling audit
- Decision to be made: choose one provisional final scope and one backup scope
- Acceptance criteria: `STATUS.md` contains an explicit thesis definition; `SCOPE_DECISION.md` exists; in-scope vs out-of-scope is explicit; the next milestone action is fixed
- Stop condition: stop as soon as one scope is clearly cheaper and more defensible than the others
- Next milestone trigger: a runnable locked-scope config and one exact baseline action are defined

## L2. Clean Baseline Reference

- Status: completed
- Purpose: produce one trustworthy floor for every later thesis claim
- Required evidence: locked scope config, repaired `70/15/15` split, repaired window-level metric contract, one rerunnable baseline command, saved prediction artifacts
- Decision to be made: is the baseline stable enough to become the official thesis reference
- Acceptance criteria: one baseline run exists under the locked scope; it logs `test/overall_*` from window-level predictions; `test_predictions_window_level.csv` exists; baseline metrics and required baseline plots are recorded in `STATUS.md`
- Stop condition: stop once there is exactly one trusted baseline result and no split or metric ambiguity remains
- Next milestone trigger: baseline run id, baseline metrics row, and baseline plot set exist

## L3. Compact Final Scope Decision

- Status: completed
- Purpose: decide whether the provisional `48 -> 24` scope stands or the backup scope must replace it
- Required evidence: the L2 baseline, one clean deep-model run under `PM2.5/Cascata/48 -> 24`, and one backup run only if the primary run fails to support the thesis claim
- Decision to be made: keep the provisional final scope or activate the backup scope
- Acceptance criteria: one comparison table exists with keep / backup / reject outcomes; the locked `48 -> 24` adequacy gate in `STATUS.md` is either passed or explicitly failed; if it fails, one `48 -> 12` fallback result is used to make the final keep/replace decision; no extra candidate remains alive without evidence
- Stop condition: stop as soon as one scope is clearly good enough to carry the thesis
- Next milestone trigger: a single final scope and comparison narrative are frozen in `STATUS.md`

## L4. Final Results Package

- Status: completed
- Purpose: create the exact tables, plots, and artifacts needed for thesis writing and defense
- Required evidence: final chosen scope, final baseline reference, final deep-model run, saved prediction artifacts, required plot list
- Decision to be made: confirm that the thesis can be written without reopening target, station, horizon, split, or metric choices
- Acceptance criteria: final metrics table exists; required plots exist; limitations note exists; rerun commands are explicit; `STATUS.md` records whether the deep model officially beat the baseline under the locked rule or whether the final story is a benchmark/failure-analysis thesis instead
- Stop condition: stop when the thesis can be written without further technical scope decisions
- Next milestone trigger: none; this is the handoff to writing
