# IEOR 242A — Team 16 | Integrated Decision Analysis (B1 + B2)

**Contributors:** Junlin Wang (B1), James Shen (B2). This is the combined Part B handoff for the team, not the complete course project. All costs are hypothetical. Predictions are James's reproduction of Andrew's pipeline; Andrew confirmed the version but exact original notebook outputs have not been independently compared.

## Start here
- `Decision_Analysis.pptx`: six main slides followed by three optional appendix slides. Use slides 1–6 for the presentation, with the appendix available for Q&A. Adjust timing with the full team (12 minutes including prototype).
- `Decision_Analysis_Report.md`: merged report section; shorten as needed for the whole team's report. Original B1/B2 drafts retained in `source_notes/`.
- `decision_analysis.py`: shared policy simulator (B1); no model retraining.
- `sensitivity_B2.py`: James's B2 analysis; default prediction and output paths updated for the merged package. Original analytical logic preserved.
- `Decision_Analysis_B1.ipynb`: readable B1 walkthrough with existing outputs.
- `data/`: discovery-hour lookup and reproduced prediction CSV (validation/test). The shared 44-feature dataset is located at ../wildfire_model_data.csv.
- `results/`: B1 policy tables, dispatch actions, probability diagnostics, configuration and verification.
- `results_B2_final/`: B2 sensitivity tables, bootstrap, subgroup/calibration results and figures. Existing B2 narrative retained for reference.
- `reference/`: original B2 benchmark tables for alignment checks.
- `source_notes/`: original B1/B2 reports and B1 slide deck, for provenance only.

## Run on Windows CMD
Open CMD in the `decision_analysis` directory of the cloned repository. Run:

```cmd
python -m pip install -r requirements.txt
python test_simulation.py
python decision_analysis.py
python verify_alignment.py
python sensitivity_B2.py
```

No GitHub, raw FPA files, gridMET .nc files, or model retraining needed. These commands reproduce B1 then B2, using shared inputs; `verify_alignment.py` checks against the supplied B2 reference tables (valid for this version only). To open the notebook, run `python -m notebook`. Existing results are included. If predictions change, replace the shared CSV consistently, run B1/B2 again and refresh the reference tables, charts, slides and report; old verification references are not valid for changed models. Keep validation/test split unchanged; tune policy parameters on validation only.

## Prototype handoff
Import `load_data`, `attach_predictions`, `historical_risk`, `compare_policies`, `break_even` from `decision_analysis.py`. The function `compare_policies(df, weather_cutoff, cost_aug=1, cost_large=20, effectiveness=.3, capacity=4, threshold=None, missing_hour=14, tie_order='id', seed=42)` returns metrics and per-fire actions. `threshold=None` re-derives the break-even threshold. `results/config.json` contains baseline settings. `results/policy_probabilities.csv` includes model and historical-risk scores. Use the simulator for interactive scenario evaluation; do not reset statewide capacity for each region. For missing times and same-hour ties, retain the documented assumptions or expose them as sensitivity controls. The oracle is hindsight only.

## Verification and limitations
- Simulation unit checks, B1 execution, B1/B2 baseline and selected-threshold alignment checks passed.
- B2 was fully rerun with the shared predictions. All 13 B2 CSV tables numerically match the supplied B2 originals within floating-point tolerance.
- Neither B1 nor B2 independently checked the reproduced predictions against Andrew's original notebook output. The model-version confirmation is from team chat. Model probabilities have calibration limitations. All dispatch costs and treatment effects are hypothetical, not real-world causal estimates.
- ChatGPT assisted B1 and integration; Claude assisted B2, per original drafts. Team must review and update AI disclosures before submission.
