"""Verify B1 against B2's supplied reference tables and regenerate validation-selected threshold results."""
from pathlib import Path
import pandas as pd
import numpy as np
import decision_analysis as da
ROOT = Path(__file__).resolve().parent

def main():
    df, _ = da.load_data()
    train = df[df.split == 'train']
    val = df[df.split == 'validation']
    cutoff, _ = da.choose_weather_rule(train, val)
    ev = da.attach_predictions(df[df.split != 'train'], pd.read_csv(ROOT/'data/team_predictions_reproduced.csv'))
    ev['p_historical'] = da.historical_risk(train, ev)
    test = ev[ev.split == 'test']
    table, _ = da.compare_policies(test, cutoff)
    ref = pd.read_csv(ROOT/'reference/B2_baseline_reference.csv')
    pd.testing.assert_frame_equal(table, ref, check_exact=False, rtol=1e-10, atol=1e-10)
    grid = [.02, .03, .04, .05, .07, .10, .125, 1/6, .20, .25, .30, .40, .50]
    rows = []
    for threshold in grid:
        t, _ = da.compare_policies(ev[ev.split=='validation'], cutoff, threshold=threshold)
        rows.append(t.assign(threshold=threshold))
    scores = pd.concat(rows, ignore_index=True)
    selected = []
    for name in da.NAMES.values():
        best = scores[scores.policy==name].sort_values(['simulated_cost','threshold'],ascending=[True,False]).iloc[0]
        result, _ = da.compare_policies(test, cutoff, threshold=float(best.threshold))
        row = result[result.policy==name].iloc[0]
        selected.append(dict(policy=name,val_selected_threshold=best.threshold,test_cost_at_selected=row.simulated_cost,test_cost_at_break_even=table.loc[table.policy==name,'simulated_cost'].iloc[0],test_savings_pct=row.savings_pct))
    selected = pd.DataFrame(selected)
    ref2 = pd.read_csv(ROOT/'reference/B2_validation_threshold_reference.csv')
    cols = ['policy','val_selected_threshold','test_cost_at_selected','test_cost_at_break_even']
    pd.testing.assert_frame_equal(selected[cols], ref2[cols], check_exact=False, rtol=1e-10, atol=1e-10)
    selected.to_csv(ROOT/'results/validation_selected_thresholds.csv',index=False)
    print('PASS: all 14 policy metrics for six policies and all three validation-selected thresholds/costs match B2.')
    print(selected.to_string(index=False))

if __name__=='__main__': main()
