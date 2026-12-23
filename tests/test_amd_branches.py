import numpy as np
from zeus_amd_forward import branch_paths, forecast, selected_branches

def test_branch_states_exhaustive_and_representative():
    paths=np.array([[100.,90,101,98],[100,90,95,88],[100,110,99,103],[100,110,105,115],[100,101,99,103],[100,90,110,90]])
    result=branch_paths(paths,90,110)
    assert [result[k]['count'] for k in ('lower_reclaim','lower_no_eq','upper_reclaim','upper_no_eq','inside')]==[2,1,1,1,1]
    assert abs(sum(r['pct'] for r in result.values())-100)<1e-10
    for row in result.values():
        assert np.array_equal(row['path'],paths[row['path_index']])
    assert all(result[k]['first']<result[k]['reclaim'] for k in ('lower_reclaim','upper_reclaim'))
    shown=selected_branches(result)
    assert any(k.startswith('lower_') for _,k,_ in shown) and any(k.startswith('upper_') for _,k,_ in shown)

def test_outside_boundary_is_t0_not_future_sweep():
    rows=branch_paths(np.array([[89.,93,101],[89,85,86]]),90,110)
    assert rows['lower_reclaim']['first']==0
    assert rows['lower_reclaim']['reclaim']==2
    assert rows['lower_no_eq']['first']==0
    assert rows['lower_no_eq']['reclaim']==3

def test_forecast_deterministic_and_horizon():
    d=dict(source='Twelve Data XAU/USD',symbol='XAUUSD',data_mode='ALTERNATE',action_gate='WAIT',
      stale=False,age_minutes=1,closed_at='2026-12-23T16:00:00+00:00',price=100.,
      mu_1h=-.1,sigma_1h=2.,amd_plan=dict(asia_low=95.,asia_high=105.))
    a=forecast(d,n=300,ns=100);b=forecast(d,n=300,ns=100)
    assert a['day_steps']==4
    for k,v in a['branches'].items():
        assert v['count']==b['branches'][k]['count']
        if v['count']:
            assert len(v['path'])==5 and v['path'][0]==100.
            assert np.array_equal(v['path'],b['branches'][k]['path'])
    assert sum(v['count'] for v in a['branches'].values())==300
    assert sum(v['count'] for v in a['stress_branches'].values())==100

def test_terminal_density_matches_branch_distribution():
    from zeus_amd_forward import terminal_statistics
    d=dict(source='Twelve Data XAU/USD',symbol='XAUUSD',data_mode='ALTERNATE',action_gate='WAIT',
      stale=False,age_minutes=1,closed_at='2026-12-23T16:00:00+00:00',price=100.,
      mu_1h=-.1,sigma_1h=2.,amd_plan=dict(asia_low=95.,asia_high=105.))
    a=forecast(d,n=1000,ns=500)
    assert len(a['day_terminal'])==1000 and len(a['stress_day_terminal'])==500
    stat=terminal_statistics(a['day_terminal'],100.)
    np.testing.assert_allclose(stat['q'],a['base'][a['day_steps']])
    assert abs(stat['below']+stat['above']+stat['equal']-100)<1e-10
    assert stat['below']==100*np.mean(a['day_terminal']<100.)
