"""Team 16 | B1 dispatch policy simulation. All costs are hypothetical.
Reusable functions: load_data, simulate, policy_metrics, compare_policies.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
META = ['FOD_ID','DISCOVERY_DATE','FIRE_YEAR','LatLong_County','FIRE_SIZE','split','large_10ac']
MODEL_COLS = ['p_logistic','p_rf','p_xgboost']
NAMES = {'p_logistic':'Logistic regression','p_rf':'Random forest','p_xgboost':'XGBoost'}


def load_data(data_path=ROOT/'../wildfire_model_data.csv', hours_path=ROOT/'data/discovery_hours.csv', missing_hour=14):
    df = pd.read_csv(data_path, parse_dates=['DISCOVERY_DATE'])
    hours = pd.read_csv(hours_path)
    assert df.FOD_ID.is_unique and hours.FOD_ID.is_unique
    assert set(df.FOD_ID) == set(hours.FOD_ID), 'Hours IDs do not match data'
    assert (df.large_10ac == (df.FIRE_SIZE >= 10).astype(int)).all()
    assert df.split.eq(np.where(df.FIRE_YEAR<=2017,'train',np.where(df.FIRE_YEAR==2018,'validation','test'))).all()
    features = [c for c in df.columns if c not in META]
    assert len(features)==44 and not df[features].isna().any().any()
    df = df.merge(hours, on='FOD_ID', validate='one_to_one')
    assert df.hour.dropna().between(0,23).all()
    df['hour_missing'] = df.hour.isna()
    df['dispatch_hour'] = df.hour.fillna(missing_hour)
    return df, features


def break_even(cost_aug=1, cost_large=20, effectiveness=.30):
    if cost_aug < 0 or cost_large < 0 or not 0 <= effectiveness <= 1:
        raise ValueError('Invalid cost or effectiveness')
    return cost_aug / (cost_large * effectiveness) if cost_large * effectiveness > 0 else np.inf


def simulate(df, eligible, capacity=4, missing_hour=14, tie_order='id', seed=42):
    """First qualifying arrivals per day. No future information or labels used.
    eligible: boolean Series/array aligned to df rows. Missing hour imputed;
    FOD_ID breaks same-hour ties (or seeded random tie ordering for B2).
    Returns a boolean Series aligned to original row index.
    """
    if capacity < 0 or int(capacity) != capacity: raise ValueError('capacity must be nonnegative integer')
    if not 0 <= missing_hour <= 23: raise ValueError('missing_hour must be 0–23')
    assert df.index.is_unique
    eligible = np.asarray(eligible)
    assert len(eligible)==len(df) and eligible.dtype==bool
    work = df[['DISCOVERY_DATE','FOD_ID','hour']].copy()
    work['hour'] = work.hour.fillna(missing_hour)
    work['eligible'] = eligible
    if tie_order == 'random':
        # Assign random keys in ID order for reproducibility across row order.
        ids = work.sort_values('FOD_ID').index
        work['tie'] = pd.Series(np.random.default_rng(seed).random(len(ids)), index=ids)
    elif tie_order == 'id': work['tie'] = work.FOD_ID
    else: raise ValueError('Unknown tie_order')
    q = work[work.eligible].sort_values(['DISCOVERY_DATE','hour','tie','FOD_ID'])
    chosen = q.index[q.groupby('DISCOVERY_DATE',sort=False).cumcount() < capacity]
    out = pd.Series(False, index=df.index, name='augmented')
    out.loc[chosen] = True
    assert (out.groupby(df.DISCOVERY_DATE).sum() <= capacity).all()
    assert not (out.to_numpy() & ~eligible).any()
    return out


def policy_metrics(df, augmented, cost_aug=1, cost_large=20, effectiveness=.30):
    """Expected scenario cost evaluated on observed historical labels, not a causal estimate."""
    break_even(cost_aug,cost_large,effectiveness)  # validate inputs
    a = np.asarray(augmented, dtype=bool); y = df.large_10ac.to_numpy(dtype=bool)
    assert len(a)==len(y)
    A,L,LA = int(a.sum()),int(y.sum()),int((a & y).sum())
    never = cost_large*L
    cost = cost_aug*A + cost_large*(L-effectiveness*LA)
    return dict(fires=len(df),large_fires=L,augmented=A,large_augmented=LA,
                small_augmented=A-LA,large_coverage=LA/L if L else np.nan,
                simulated_cost=cost,savings=never-cost,
                savings_pct=100*(never-cost)/never if never else np.nan)


def historical_risk(train, new, smoothing=20):
    tr = train.assign(month=train.DISCOVERY_DATE.dt.month)
    stats = tr.groupby(['LatLong_County','month']).large_10ac.agg(['sum','count'])
    prior = tr.large_10ac.mean()
    risk = (stats['sum']+smoothing*prior)/(stats['count']+smoothing)
    key = pd.MultiIndex.from_arrays([new.LatLong_County,new.DISCOVERY_DATE.dt.month])
    return risk.reindex(key).fillna(prior).to_numpy()


def choose_weather_rule(train, val, capacity=4, cost_aug=1,cost_large=20,effectiveness=.30):
    """Simple dry-air rule, VPD threshold selected on validation only."""
    rows=[]
    for q in [.50,.60,.70,.80,.90,.95,.97,.99]:
        cutoff = float(train.vpd_prev.quantile(q))
        a = simulate(val, (val.vpd_prev >= cutoff).to_numpy(), capacity)
        rows.append(dict(train_quantile=q,vpd_cutoff=cutoff,**policy_metrics(val,a,cost_aug,cost_large,effectiveness)))
    table=pd.DataFrame(rows).sort_values(['simulated_cost','augmented','vpd_cutoff']).reset_index(drop=True)
    return float(table.loc[0,'vpd_cutoff']), table


def attach_predictions(df, predictions):
    """One row per validation/test FOD_ID; raw probability in [0,1], no thresholded labels."""
    assert predictions.FOD_ID.is_unique
    assert set(predictions.FOD_ID)==set(df.FOD_ID), 'Prediction IDs must match validation/test exactly'
    pcols=['FOD_ID']+MODEL_COLS
    assert set(pcols).issubset(predictions.columns)
    if 'split' in predictions:
        chk=df[['FOD_ID','split']].merge(predictions[['FOD_ID','split']],on='FOD_ID',validate='one_to_one')
        assert chk.split_x.eq(chk.split_y).all()
    assert predictions[MODEL_COLS].notna().all().all()
    assert ((predictions[MODEL_COLS]>=0)&(predictions[MODEL_COLS]<=1)).all().all()
    return df.merge(predictions[pcols],on='FOD_ID',validate='one_to_one')


def compare_policies(df, weather_cutoff, cost_aug=1,cost_large=20,effectiveness=.30,capacity=4,threshold=None,missing_hour=14,tie_order='id',seed=42):
    if threshold is None: threshold=break_even(cost_aug,cost_large,effectiveness)
    policies={'Never augment':np.zeros(len(df),dtype=bool),
              'VPD rule':(df.vpd_prev>=weather_cutoff).to_numpy(),
              'Historical risk':(df.p_historical>threshold).to_numpy()}
    policies.update({NAMES[c]:(df[c]>threshold).to_numpy() for c in MODEL_COLS if c in df})
    metrics=[]; decisions=df[['FOD_ID','DISCOVERY_DATE','FIRE_YEAR','LatLong_County','large_10ac','hour','hour_missing']].copy()
    for name, eligible in policies.items():
        a=simulate(df,eligible,capacity,missing_hour,tie_order,seed)
        metrics.append(dict(policy=name,eligible=int(eligible.sum()),capacity_denied=int(eligible.sum()-a.sum()),**policy_metrics(df,a,cost_aug,cost_large,effectiveness)))
        decisions[name]=a.astype(int)
    return pd.DataFrame(metrics),decisions


def run(prediction_path=None,output=None):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    out=Path(output or ROOT/'results');out.mkdir(parents=True,exist_ok=True)
    df,features=load_data();tr=df[df.split=='train'].copy();val=df[df.split=='validation'].copy();ev=df[df.split!='train'].copy()
    cutoff,rule=choose_weather_rule(tr,val);rule.to_csv(out/'weather_rule_validation.csv',index=False)
    prediction_path = Path(prediction_path or ROOT/'data/team_predictions_reproduced.csv')
    pred = pd.read_csv(prediction_path)
    status = 'TEAM REPRODUCTION: James Shen; Andrew confirmed model version; exact original outputs not independently verified'
    ev=attach_predictions(ev,pred);ev['p_historical']=historical_risk(tr,ev)
    ev[['FOD_ID','split','p_historical']+MODEL_COLS].to_csv(out/'policy_probabilities.csv',index=False)
    metrics=[]
    for split,d in ev.groupby('split'):
        table,decisions=compare_policies(d,cutoff)
        table.insert(0,'split',split);table.to_csv(out/f'policy_comparison_{split}.csv',index=False)
        decisions.to_csv(out/f'dispatch_decisions_{split}.csv',index=False)
        for c in ['p_historical']+MODEL_COLS:
            y=d.large_10ac;p=d[c]
            metrics.append(dict(split=split,model=c,roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),mean_probability=p.mean(),observed_rate=y.mean()))
    pd.DataFrame(metrics).to_csv(out/'probability_diagnostics.csv',index=False)
    import json
    config=dict(prediction_status=status,cost_aug=1,cost_large=20,effectiveness=.3,capacity=4,probability_threshold=break_even(),weather_cutoff=cutoff,missing_hour=14,tie_order='FOD_ID',training_rows=len(tr),validation_rows=len(val),test_rows=int((df.split=='test').sum()))
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print(status);print('VPD cutoff:',cutoff);print(pd.read_csv(out/'policy_comparison_test.csv').to_string(index=False))
    return config

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--predictions',help='Team validation/test probabilities CSV (default: included team reproduction)');parser.add_argument('--output',help='Separate output directory');args=parser.parse_args();run(args.predictions,args.output)
