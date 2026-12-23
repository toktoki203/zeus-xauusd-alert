"""Research status updates during core sessions; no live external sends."""
from datetime import datetime,timedelta
from zeus_notify import active_session,make_plan

def stamp(s):return datetime.fromisoformat(s.replace("Z","+00:00"))
def snapshot(t,**overrides):
    d=dict(action_gate="WAIT",source="Twelve Data XAU/USD",data_mode="ALTERNATE",
       stale=False,closed_at=t.isoformat(),timestamp_vn="verified closed M15",
       price=3602.0,snapshot_image="snapshots/XAUUSD_amd_latest.png",
       amd_plan=dict(daily_open=3600.,asia_low=3580.,asia_high=3610.,asia_eq=3595.,asia_complete=True,
                     pdh=3630.,pdl=3567.,bias="NEUTRAL",amd_phase="M",plan_summary="Chờ sweep."))
    d.update(overrides)
    return {"assets":{"XAUUSD":d}}

def test_london_hourly_wait_and_no_duplicate():
    t=stamp("2026-12-23T08:00Z")
    a,r=make_plan(snapshot(t),{},t,allow_daily=False)
    assert len(a)==1 and a[0]["require_image"]
    assert "TRONG PHIÊN London" in a[0]["caption"] and "WAIT" in a[0]["caption"]
    assert "không phải OANDA" in a[0]["caption"]
    assert a[0]["image"]=="snapshots/XAUUSD_amd_latest.png"
    assert not make_plan(snapshot(t+timedelta(minutes=30)),r,t+timedelta(minutes=30))[0]
    assert len(make_plan(snapshot(t+timedelta(hours=1)),r,t+timedelta(hours=1))[0])==1

def test_ny_after_daily_cutoff():
    t=stamp("2026-12-23T13:00Z")
    a,r=make_plan(snapshot(t),{},t)
    assert len(a)==1 and a[0]["require_image"]
    assert "New York" in a[0]["caption"]
    assert "3602" not in a[0]["caption"] or "3,602.00" in a[0]["caption"]
    assert not make_plan(snapshot(t+timedelta(minutes=15)),r,t+timedelta(minutes=15))[0]

def test_stale_and_no_feed_cannot_emit_unverified_chart():
    t=stamp("2026-12-23T08:15Z")
    for overrides in [dict(stale=True),dict(source="Yahoo GC=F"),dict(closed_at=(t-timedelta(minutes=25)).isoformat()),dict(snapshot_image=None)]:
        a,_=make_plan(snapshot(t,**overrides),{},t)
        assert len(a)==1 and a[0]["image"] is None and "WAIT" in a[0]["caption"]
        assert "3,602.00" not in a[0]["caption"]

def test_session_windows_dst_and_weekend():
    for s,key in [("2026-12-23T08:00Z","EU"),("2026-07-08T07:00Z","EU"),("2026-03-18T12:00Z","US"),("2026-12-23T13:00Z","US")]:
        assert active_session(stamp(s))[0]==key
    assert active_session(stamp("2026-12-26T08:00Z")) is None
    assert active_session(stamp("2026-12-23T12:00Z")) is None

def test_preopen_and_daily_priorities_preserved():
    t=stamp("2026-12-23T07:30Z")
    a,r=make_plan(snapshot(t),{},t)
    assert len(a)==1 and "TRƯỚC PHIÊN London" in a[0]["caption"]
    t+=timedelta(minutes=30)
    b,r=make_plan(snapshot(t),r,t)
    assert len(b)==1 and "TRONG PHIÊN London" in b[0]["caption"]
    fresh_t=stamp("2026-12-23T09:00Z")
    b,r=make_plan(snapshot(fresh_t),{},fresh_t)
    assert len(b)==1 and "DAILY_AMD:2026-12-23:XAUUSD" in r

def test_boundary_cooldown_and_no_signals():
    t=stamp("2026-12-23T08:58Z")
    a,r=make_plan(snapshot(t),{},t,allow_daily=False)
    assert len(a)==1
    later=t+timedelta(minutes=4)
    assert not make_plan(snapshot(later),r,later,allow_daily=False)[0]
    later=t+timedelta(minutes=55)
    a,_=make_plan(snapshot(later,action_gate="PASS_LONG"),r,later,allow_daily=False)
    assert len(a)==1 and "PASS_LONG" not in a[0]["caption"] and "WAIT" in a[0]["caption"]
