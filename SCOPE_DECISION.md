# Thesis Scope Decision

Status: final for the technical phase.

Interpretation note: the one-station candidate is now defined as `Cascata`, not `Piratininga`, because the current evidence favors `Cascata` for a cleaner peak-aware thesis story.

## Candidate Comparison

| Option | Technical viability | Methodological defensibility | Likely quality of final metrics | Likely quality of final plots | Complexity to finish | Risk to thesis delivery | Recommendation | Main reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PM2.5`, two stations, `48 -> 24` | High | Medium | Medium to high overall, but station-mixing and peak tradeoffs make the story harder | Medium; more panels, more narrative overhead | High | Medium to high | Reject as primary | Existing code supports it, but the second station adds complexity without trusted evidence that it improves the final thesis claim |
| `PM2.5`, one station (`Cascata`), `48 -> 24` | High | High | Good enough for a baseline-centered thesis, not good enough for a seq2seq-win claim | High; the repaired baseline and negative comparison both have presentable plots | Low | Low | Keep as final | This scope now has the cleanest full evidence chain: one trusted baseline winner plus one trusted deep-model loss under the same protocol |
| `PM10`, one station, `48 -> 24` | Medium to low | Medium | Unknown; raw data coverage is fine, but no repaired-contract PM10 campaign exists and code is still PM2.5-coupled | Medium to high in principle, but not ready with current code and thresholds | High | High | Reject for this cycle | Reopening PM10 would restart target-specific integration and experiments after a deliverable PM2.5 benchmark story already exists |
| `PM2.5`, one station (`Cascata`), `48 -> 12` | High | High | Worse than expected under fresh evidence | High in principle, but the actual run degraded sharply across the horizon | Medium | Medium | Reject | The fallback run was materially worse than the `48 -> 24` baseline and therefore does not rescue the thesis |

## Evidence Used For The Table

- The repaired code now reports official `test/overall_*` metrics from window-level predictions for both the deep model and the XGBoost baseline.
- The repaired code now uses the same chronological `70/15/15` split for the deep model and the baseline.
- All five stored winner runs in `runtime/reports/ablation/tcc_ablation_20260320_152900.json` have raw prediction artifacts and can be rescored under the repaired contract.
- On the current champion run `83a79fe980cb4684baa6ec036f3a326f`, `Cascata` has `MAE=3.9872`, `RMSE=5.6244`, `peak35_MAE=13.5530`, and `2,377` peak windows; `Piratininga` has `MAE=3.9239`, `RMSE=6.5525`, `peak35_MAE=29.5953`, and `1,366` peak windows.
- In the raw `2016-2020` data, `Cascata` has `881` observed `PM2.5 >= 35` events, while `Piratininga` has `440`.
- `PM10` coverage is not the main blocker. The main blocker is pipeline coupling to `PM2.5` across loss thresholds, selection thresholds, feature-set defaults, callback names, and visualization labels in `src/models/base.py`, `src/visualization/test_artifacts.py`, `configs/feature_set/*.yaml`, and related tests.
- Official locked baseline run `962ba98b65a44b269d3808eb798c7b86` on `PM2.5/Cascata/48 -> 24` achieved `overall_MAE=4.9773`, `overall_RMSE=7.2437`, and `peak35_MAE=23.5918`.
- Official locked `seq2seq_attention` run `40b5b80c898c49c7acd1fc8174cdf4b0` on the same scope achieved `overall_MAE=6.5901`, `overall_RMSE=9.5887`, and `peak35_MAE=20.8389`, improving some peak behavior but losing badly on headline error.
- Official locked fallback run `5f4d1b066d3f44c6998267f8b4a569ba` on `PM2.5/Cascata/48 -> 12` achieved `overall_MAE=9.1638`, `overall_RMSE=11.8769`, and `peak35_MAE=16.4025`, so it is rejected as fallback.

## Official Recommendation

- Final scope: `PM2.5`, `Cascata`, `48 -> 24`
- Final narrative: repaired `XGBoost` benchmark plus negative `seq2seq_attention` comparison
- Rejected directions: `PM2.5` two-station `48 -> 24`, `PM2.5` one-station `48 -> 12`, `PM10` one-station `48 -> 24`
