import numpy as np
import pandas as pd
from decision_analysis import simulate,policy_metrics,break_even

def test():
    df=pd.DataFrame({'FOD_ID':[4,3,2,1,5],'DISCOVERY_DATE':pd.to_datetime(['2020-01-01']*4+['2020-01-02']),'hour':[15,9,9,np.nan,8],'large_10ac':[1,0,1,1,1]})
    all_ok=np.ones(5,dtype=bool)
    a=simulate(df,all_ok,capacity=2)
    assert a.tolist()==[False,True,True,False,True]
    assert policy_metrics(df,a)['simulated_cost']==71
    assert simulate(df,all_ok,capacity=0).sum()==0
    assert simulate(df,all_ok,capacity=2,missing_hour=0).tolist()==[False,False,True,True,True]
    assert np.isinf(break_even(effectiveness=0))
    assert break_even()==1/6
    print('All simulation checks passed.')
if __name__=='__main__':test()
