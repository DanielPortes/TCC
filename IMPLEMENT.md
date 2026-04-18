# Execution Protocol

## Primary Rule

Work milestone by milestone. The goal is to eliminate uncertainty and force decisions, not to accumulate more experiments.

## Standard Work Loop

1. Read `STATUS.md` first.
2. Pick the current milestone and one concrete decision question inside it.
3. Decide whether the next step is an audit or an experiment.
4. Run only the work needed to answer that question.
5. Update `STATUS.md` immediately with facts, contradictions, decisions, and next actions.

## When To Audit

Audit before running experiments if any of the following is true:

- split logic is unclear
- metric computation is unclear
- stored summaries disagree with raw params or raw artifacts
- the code path used by an old result is uncertain
- docs make claims not obviously backed by current code

Typical audit work in this repo:

- inspect `configs/base_config.yaml` and ablation configs
- inspect `pipelines/tasks/data_tasks.py` and `src/models/base.py`
- run targeted tests under `tests/`
- compare summary CSVs against raw run params and prediction files

## When To Run Experiments

Run an experiment only when all of the following are true:

- the question cannot be answered from existing evidence
- the evaluation contract for that question is already clear
- the exact config change is small and explicit
- the result will force a keep/abandon decision

Before each nontrivial run, write this into `STATUS.md`:

- hypothesis
- exact config or command
- expected decision it will support
- stop condition

## Validation Rules

- A claim is confirmed only when backed by code plus reproducible artifact, or by a fresh run.
- A doc statement alone is never enough.
- A summary CSV alone is never enough for a strong performance claim.
- If metric behavior matters, inspect the implementation and raw prediction outputs.
- If a result depends on a historical run, verify the run params before reusing the conclusion.

## Using `STATUS.md`

`STATUS.md` is the live state file, not a diary.

Update it when:

- a fact becomes confirmed
- a contradiction is found
- a hypothesis is promoted or killed
- a direction is abandoned
- the current milestone changes

Keep the evidence ledger short and cumulative. Each entry should say what was checked, what it showed, and whether it is trusted.

## Handling Uncertainty

Use these labels:

- confirmed fact
- contradiction
- active hypothesis
- pending validation
- abandoned direction

Do not silently rewrite history. If an earlier assumption dies, leave a short trace in `STATUS.md` explaining why.

## External Papers And Repositories

Use external literature or outside repos only to answer a concrete local question, such as:

- whether a shorter horizon is more defensible for this pollutant regime
- whether a baseline definition is standard enough
- whether a peak-aware metric choice needs justification

External material does not override local evidence. It only informs decisions once the local pipeline is understood.

## Anti-Drift Rules

- Do not open broad grids just because the repo already supports them.
- Do not tune more than one branch at a time for the same question.
- Prefer one smoke run plus one decisive run over long exploratory chains.
- If a result is ambiguous, shrink scope or simplify the question before running more jobs.

## A Direction Is Dead When

- it relies on an untrusted artifact and fixing trust would cost more than replacing it
- it only looks good under a reporting shortcut that will not survive defense
- it cannot beat or meaningfully complement a simpler baseline
- it needs features unavailable or undefensible at inference time
- it adds complexity without improving thesis clarity

When a direction is dead, mark it in `STATUS.md` and move on.

