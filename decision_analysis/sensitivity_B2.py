"""Team 16 | B2 sensitivity / robustness analysis.
Reuses B1's decision_analysis.py unchanged (compare_policies, simulate, break_even, ...).
All costs are hypothetical units. Defaults use James's reproduced team predictions.
Run B1 before B2 if inputs change. Usage: python sensitivity_B2.py [--predictions FILE] [--output DIR]
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import decision_analysis as da

ROOT = Path(__file__).resolve().parent
MODELS = ['Logistic regression', 'Random forest', 'XGBoost']
POLICIES = ['Never augment', 'VPD rule', 'Historical risk'] + MODELS
COL = {'Logistic regression': '#4C78A8', 'Random forest': '#54A24B', 'XGBoost': '#E45756',
       'Historical risk': '#999999', 'VPD rule': '#B279A2', 'Never augment': '#000000'}
BASE = dict(cost_aug=1, cost_large=20, effectiveness=.30, capacity=4, missing_hour=14, tie_order='id')


def build_eval(pred_path):
    df, _ = da.load_data()
    tr = df[df.split == 'train']
    ev = df[df.split != 'train'].copy()
    pred = pd.read_csv(pred_path)
    ev = da.attach_predictions(ev, pred)
    ev['p_historical'] = da.historical_risk(tr, ev)
    ev['region'] = np.where(ev.latitude >= 38.5, 'North (lat>=38.5)',
                    np.where(ev.latitude >= 35.5, 'Central (35.5-38.5)', 'South (lat<35.5)'))
    return ev


def run_all(ev, cutoff, split, **kw):
    d = ev[ev.split == split].reset_index(drop=True)
    return da.compare_policies(d, cutoff, **{**BASE, **kw})


def tidy(metrics, **tags):
    m = metrics.copy()
    for k, v in tags.items():
        m[k] = v
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions', default=str(ROOT / 'data/team_predictions_reproduced.csv'))
    ap.add_argument('--output', default=str(ROOT / 'results_B2_final'))
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    cutoff = json.loads((ROOT / 'results/config.json').read_text())['weather_cutoff']  # B1 cutoff, kept fixed
    ev = build_eval(a.predictions)
    summary = {}

    # 0. reproduce B1 default result (sanity check)
    base_m, base_dec = run_all(ev, cutoff, 'test')
    base_m.to_csv(out / '00_baseline_reproduction_test.csv', index=False)
    print('BASELINE test\n', base_m[['policy', 'augmented', 'large_augmented', 'simulated_cost', 'savings_pct']].to_string(index=False))

    # 1. threshold sweep (validation + test); threshold selected on validation only
    grid = [.02, .03, .04, .05, .07, .10, .125, 1 / 6, .20, .25, .30, .40, .50]
    rows = []
    for split in ['validation', 'test']:
        for t in grid:
            m, _ = run_all(ev, cutoff, split, threshold=t)
            rows.append(tidy(m, split=split, threshold=t))
    th = pd.concat(rows, ignore_index=True)
    th.to_csv(out / '01_threshold_sweep.csv', index=False)
    sel = []
    for p in MODELS:
        v = th[(th.split == 'validation') & (th.policy == p)].sort_values(['simulated_cost', 'threshold'], ascending=[True, False])
        t_best = float(v.iloc[0].threshold)
        te = th[(th.split == 'test') & (th.policy == p)].set_index('threshold')
        sel.append(dict(policy=p, val_selected_threshold=t_best,
                        test_cost_at_selected=te.loc[t_best, 'simulated_cost'],
                        test_cost_at_break_even=te.loc[1 / 6, 'simulated_cost'],
                        test_best_threshold_in_hindsight=float(te.simulated_cost.idxmin()),
                        test_cost_best_in_hindsight=te.simulated_cost.min()))
    pd.DataFrame(sel).to_csv(out / '01b_threshold_selected_on_validation.csv', index=False)
    print('\nTHRESHOLD (selected on validation)\n', pd.DataFrame(sel).to_string(index=False))

    # 2. cost ratio x effectiveness (test); threshold re-derived (break-even) vs fixed 1/6
    rows = []
    for cl in [5, 10, 20, 40, 80]:
        for e in [.1, .2, .3, .4, .5]:
            for mode in ['break-even re-derived', 'fixed 1/6']:
                kw = dict(cost_large=cl, effectiveness=e)
                if mode == 'fixed 1/6':
                    kw['threshold'] = 1 / 6
                m, _ = run_all(ev, cutoff, 'test', **kw)
                rows.append(tidy(m, cost_large=cl, effectiveness=e, threshold_mode=mode,
                                 threshold_used=(1 / 6 if mode == 'fixed 1/6' else da.break_even(1, cl, e))))
    cg = pd.concat(rows, ignore_index=True)
    cg.to_csv(out / '02_cost_ratio_effectiveness_grid.csv', index=False)

    # 3. capacity
    rows = []
    for cap in [1, 2, 3, 4, 6, 8, 12, 20, 1000]:
        m, _ = run_all(ev, cutoff, 'test', capacity=cap)
        rows.append(tidy(m, capacity=cap))
    cp = pd.concat(rows, ignore_index=True)
    cp.to_csv(out / '03_capacity_sweep.csv', index=False)

    # 4. arrival order / missing-hour assumptions
    rows = []
    for s in range(20):
        m, _ = run_all(ev, cutoff, 'test', tie_order='random', seed=s)
        rows.append(tidy(m, seed=s))
    rd = pd.concat(rows, ignore_index=True)
    rd.to_csv(out / '04a_random_tie_order_runs.csv', index=False)
    rd_s = rd.groupby('policy').simulated_cost.agg(['mean', 'min', 'max', 'std']).reindex(POLICIES)
    rd_s.to_csv(out / '04a_random_tie_order_summary.csv')
    rows = []
    for h in [0, 6, 14, 20]:
        m, _ = run_all(ev, cutoff, 'test', missing_hour=h)
        rows.append(tidy(m, missing_hour=h))
    mh = pd.concat(rows, ignore_index=True)
    mh.to_csv(out / '04b_missing_hour.csv', index=False)

    # 5. day-cluster bootstrap of savings (default config, test)
    d = ev[ev.split == 'test'].reset_index(drop=True)
    day = d.DISCOVERY_DATE.dt.normalize()
    large = d.large_10ac.to_numpy()
    per_day = {}
    for p in POLICIES:
        aug = base_dec[p].to_numpy()
        per_day[p] = pd.DataFrame({'A': aug, 'LA': aug * large, 'day': day}).groupby('day').sum()
    days = per_day['Never augment'].index
    gain = BASE['cost_large'] * BASE['effectiveness']
    S = {p: (gain * per_day[p].LA - BASE['cost_aug'] * per_day[p].A).reindex(days).to_numpy() for p in POLICIES}
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(days), size=(5000, len(days)))
    boot = {p: S[p][idx].sum(axis=1) for p in POLICIES}
    rows = []
    for p in POLICIES[1:]:
        rows.append(dict(comparison=f'{p} vs Never augment', point=S[p].sum(), lo95=np.percentile(boot[p], 2.5),
                         hi95=np.percentile(boot[p], 97.5), prob_savings_positive=(boot[p] > 0).mean()))
    for x, y in [('Random forest', 'XGBoost'), ('Random forest', 'Logistic regression'), ('XGBoost', 'Logistic regression')]:
        diff = boot[x] - boot[y]
        rows.append(dict(comparison=f'{x} minus {y}', point=S[x].sum() - S[y].sum(), lo95=np.percentile(diff, 2.5),
                         hi95=np.percentile(diff, 97.5), prob_savings_positive=(diff > 0).mean()))
    bs = pd.DataFrame(rows)
    bs.to_csv(out / '05_bootstrap_savings.csv', index=False)
    print('\nBOOTSTRAP (days)\n', bs.round(3).to_string(index=False))

    # 6. subgroups: simulate statewide once, aggregate decisions inside groups
    dec = base_dec.copy()
    dec['region'] = d.region.to_numpy()
    dec['year'] = d.FIRE_YEAR.to_numpy()
    rows = []
    for gcol in ['year', 'region']:
        for g, sub in dec.groupby(gcol):
            L = int(sub.large_10ac.sum())
            for p in POLICIES:
                A = int(sub[p].sum()); LA = int((sub[p] * sub.large_10ac).sum())
                cost = BASE['cost_aug'] * A + BASE['cost_large'] * (L - BASE['effectiveness'] * LA)
                never = BASE['cost_large'] * L
                rows.append(dict(group_type=gcol, group=g, policy=p, fires=len(sub), large_fires=L, augmented=A,
                                 large_augmented=LA, cost=cost, savings=never - cost, savings_pct=100 * (never - cost) / never))
    sg = pd.DataFrame(rows)
    sg.to_csv(out / '06_subgroups.csv', index=False)

    # 7. reference policies for context (not implementable / not recommended)
    yv = d.large_10ac.to_numpy(dtype=bool)
    rows = []
    for name, elig in [('Oracle: augment only the fires that become large (not implementable)', yv),
                       ('Naive: augment the first 4 fires each day, ignoring risk', np.ones(len(d), dtype=bool))]:
        aa = da.simulate(d, elig, BASE['capacity'], BASE['missing_hour'], BASE['tie_order'])
        rows.append(dict(policy=name, **da.policy_metrics(d, aa)))
    pd.DataFrame(rows).to_csv(out / '07_reference_policies.csv', index=False)

    # 8. subgroup uncertainty (day bootstrap inside each group, decisions held fixed)
    dec['day'] = day.to_numpy()
    rng2 = np.random.default_rng(7)
    rows = []
    for gcol in ['year', 'region']:
        for g, sub in dec.groupby(gcol):
            L = int(sub.large_10ac.sum()); never = BASE['cost_large'] * L
            for p in MODELS:
                sv = (gain * (sub[p] * sub.large_10ac) - BASE['cost_aug'] * sub[p]).groupby(sub.day).sum().to_numpy()
                tot = sv[rng2.integers(0, len(sv), size=(3000, len(sv)))].sum(axis=1)
                rows.append(dict(group_type=gcol, group=g, policy=p, days=len(sv), fires=len(sub), large_fires=L,
                                 savings=sv.sum(), lo95=np.percentile(tot, 2.5), hi95=np.percentile(tot, 97.5),
                                 savings_pct=100 * sv.sum() / never, lo95_pct=100 * np.percentile(tot, 2.5) / never,
                                 hi95_pct=100 * np.percentile(tot, 97.5) / never))
    pd.DataFrame(rows).to_csv(out / '08_subgroup_bootstrap.csv', index=False)

    # 9. calibration by decile on the test set (are the probabilities too low where the decision is made?)
    rows = []
    for c, n in [('p_logistic', 'Logistic regression'), ('p_rf', 'Random forest'), ('p_xgboost', 'XGBoost')]:
        q = pd.qcut(d[c], 10, labels=False, duplicates='drop')
        t = d.groupby(q).agg(mean_predicted=(c, 'mean'), observed_rate=('large_10ac', 'mean'), fires=('large_10ac', 'size'))
        t.insert(0, 'decile', t.index + 1); t.insert(0, 'model', n); rows.append(t)
    pd.concat(rows).to_csv(out / '09_calibration_deciles.csv', index=False)

    # ---------------- figures ----------------
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    # Fig 1 threshold
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, split in zip(axes, ['validation', 'test']):
        t = th[th.split == split]
        for p in MODELS:
            q = t[t.policy == p]
            ax.plot(q.threshold, q.savings_pct, marker='o', ms=3, color=COL[p], label=p)
        ax.axhline(0, color='k', lw=.8)
        ax.axvline(1 / 6, color='gray', ls='--', lw=1)
        ax.set_xscale('log'); ax.set_xlabel('probability threshold (log scale)'); ax.set_title(f'{split}')
    axes[0].set_ylabel('savings vs never augment (%)'); axes[1].legend(frameon=False)
    fig.suptitle('Threshold sensitivity (capacity 4/day; dashed = break-even 1/6)'); fig.tight_layout()
    fig.savefig(out / 'fig1_threshold.png', dpi=170); plt.close(fig)
    # Fig 2 heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, p in zip(axes, MODELS):
        q = cg[(cg.policy == p) & (cg.threshold_mode == 'break-even re-derived')]
        pv = q.pivot(index='cost_large', columns='effectiveness', values='savings_pct').sort_index(ascending=False)
        im = ax.imshow(pv.values, cmap='RdYlGn', vmin=-3, vmax=12, aspect='auto')
        ax.set_xticks(range(len(pv.columns))); ax.set_xticklabels(pv.columns)
        ax.set_yticks(range(len(pv.index))); ax.set_yticklabels(pv.index)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                ax.text(j, i, f'{pv.values[i, j]:.1f}', ha='center', va='center', fontsize=8)
        ax.set_title(p); ax.set_xlabel('effectiveness'); ax.set_ylabel('large-fire cost')
    fig.suptitle('Savings (%) vs never augment, test set, threshold re-derived at break-even'); fig.tight_layout()
    fig.savefig(out / 'fig2_cost_effectiveness.png', dpi=170); plt.close(fig)
    # Fig 3 capacity
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for p in MODELS:
        q = cp[cp.policy == p]
        ax.plot(range(len(q)), q.savings_pct, marker='o', color=COL[p], label=p)
    ax.set_xticks(range(len(cp.capacity.unique()))); ax.set_xticklabels([str(c) if c < 1000 else 'no cap' for c in cp.capacity.unique()])
    ax.set_xlabel('augmented responses per day'); ax.set_ylabel('savings vs never augment (%)'); ax.legend(frameon=False)
    ax.set_title('Daily capacity (test, threshold 1/6)'); fig.tight_layout(); fig.savefig(out / 'fig3_capacity.png', dpi=170); plt.close(fig)
    # Fig 4 bootstrap
    b = bs[bs.comparison.str.contains('vs Never')]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, r in enumerate(b.itertuples()):
        ax.errorbar(r.point, i, xerr=[[r.point - r.lo95], [r.hi95 - r.point]], fmt='o', color='k', capsize=3)
    ax.axvline(0, color='gray', ls='--'); ax.set_yticks(range(len(b))); ax.set_yticklabels([c.replace(' vs Never augment', '') for c in b.comparison])
    ax.set_xlabel('savings vs never augment (cost units), 95% day-bootstrap CI'); fig.tight_layout()
    fig.savefig(out / 'fig4_bootstrap.png', dpi=170); plt.close(fig)
    # Fig 5 subgroups
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, g in zip(axes, ['year', 'region']):
        q = sg[(sg.group_type == g) & sg.policy.isin(MODELS)]
        groups = list(q.group.unique()); w = .26
        for k, p in enumerate(MODELS):
            qq = q[q.policy == p].set_index('group').reindex(groups)
            ax.bar(np.arange(len(groups)) + (k - 1) * w, qq.savings_pct, w, color=COL[p], label=p)
        ax.axhline(0, color='k', lw=.8); ax.set_xticks(range(len(groups))); ax.set_xticklabels([str(x) for x in groups])
        ax.set_ylabel('savings vs never augment (%)'); ax.set_title(f'by {g}')
    for ax in axes:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    axes[0].legend(frameon=False, ncol=3, loc='upper center', fontsize=8); fig.tight_layout(); fig.savefig(out / 'fig5_subgroups.png', dpi=170); plt.close(fig)

    # key numbers for the write-up
    summary['regions_definition'] = 'North lat>=38.5; Central 35.5-38.5; South <35.5 (our own simple assumption)'
    summary['random_tie_order_cost'] = rd_s.round(1).to_dict('index')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    print('\nCAPACITY savings %\n', cp[cp.policy.isin(MODELS)].pivot(index='capacity', columns='policy', values='savings_pct').round(2).to_string())
    print('\nRANDOM TIE ORDER cost\n', rd_s.round(1).to_string())
    print('\nMISSING HOUR cost\n', mh.pivot(index='missing_hour', columns='policy', values='simulated_cost').to_string())
    print('\nSUBGROUPS savings %\n', sg[sg.policy.isin(MODELS)].pivot_table(index=['group_type', 'group'], columns='policy', values='savings_pct').round(2).to_string())
    print('\nCOST GRID (break-even re-derived) savings % RF\n', cg[(cg.policy == 'Random forest') & (cg.threshold_mode == 'break-even re-derived')].pivot(index='cost_large', columns='effectiveness', values='savings_pct').round(2).to_string())
    print('\nCOST GRID fixed 1/6, RF\n', cg[(cg.policy == 'Random forest') & (cg.threshold_mode == 'fixed 1/6')].pivot(index='cost_large', columns='effectiveness', values='savings_pct').round(2).to_string())


if __name__ == '__main__':
    main()
