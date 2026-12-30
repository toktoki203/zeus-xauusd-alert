"""Two-tier delivery contract; no real market requests or Telegram sends."""
from datetime import datetime,timedelta
from zeus_notify import active_session,make_plan,briefing_slot

def stamp(s):return datetime.fromisoformat(s.replace("Z","+00:00"))
def snapshot(t,**overrides):
    d=dict(action_gate="WAIT",source="Twelve Data XAU/USD",data_mode="ALTERNATE",
       stale=False,closed_at=t.isoformat(),timestamp_vn="verified closed M15",
       price=3602.0,snapshot_image="snapshots/XAUUSD_amd_latest.png",
       amd_plan=dict(daily_open=3600.,asia_low=3580.,asia_high=3610.,asia_eq=3595.,asia_complete=True,
                     pdh=3630.,pdl=3567.,bias="NEUTRAL",amd_phase="M",plan_summary="Chờ sweep."))
    d.update(overrides)
    btc=dict(d,source="Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)",data_mode="LIVE_API",snapshot_image="snapshots/BTCUSD_amd_latest.png")
    return {"assets":{"XAUUSD":d,"BTCUSD":btc}}

def test_london_no_hourly_wait():
    for dt in ("2026-12-23T08:00Z","2026-12-23T09:00Z","2026-12-23T13:45Z"):
        t=stamp(dt)
        assert make_plan(snapshot(t),{},t,allow_daily=False)[0]==[]
        # 08:00 UTC is within the 14:30 VN grace window, only one consolidated brief.
        if dt!="2026-12-23T08:00Z":
            assert make_plan(snapshot(t),{},t)[0]==[]

def test_fixed_brief_grace_reservation_and_second_slot():
    t=stamp("2026-12-23T07:30Z")
    a,r=make_plan(snapshot(t),{},t)
    assert len(a)==1 and "Đầu phiên Âu" in a[0]["caption"]
    assert "Twelve Data XAU/USD" in a[0]["caption"] and "Bitget perp" in a[0]["caption"]
    assert a[0]["image"]=="snapshots/XAUUSD_amd_latest.png"
    assert make_plan(snapshot(t+timedelta(minutes=29)),r,t+timedelta(minutes=29))[0]==[]
    assert make_plan(snapshot(t+timedelta(hours=1)),{},t+timedelta(hours=1))[0]==[]
    t2=stamp("2026-12-23T12:30Z")
    a,r=make_plan(snapshot(t2),r,t2)
    assert len(a)==1 and "Đầu phiên Mỹ" in a[0]["caption"]
    assert make_plan(snapshot(t2+timedelta(minutes=15)),r,t2+timedelta(minutes=15))[0]==[]

def test_stale_no_feed_wrong_source_no_unverified_chart():
    t=stamp("2026-12-23T07:30Z")
    for overrides in [dict(stale=True),dict(source="Yahoo GC=F"),dict(closed_at=(t-timedelta(minutes=25)).isoformat()),dict(snapshot_image=None)]:
        a,_=make_plan(snapshot(t,**overrides),{},t)
        assert len(a)==1 and a[0]["image"] is None
        assert "3,602.00" not in a[0]["caption"]

def test_session_context_windows_dst_and_weekend():
    for s,key in [("2026-12-23T08:00Z","EU"),("2026-07-08T07:00Z","EU"),("2026-03-18T12:00Z","US"),("2026-12-23T13:00Z","US")]:
        assert active_session(stamp(s))[0]==key
    assert active_session(stamp("2026-12-26T08:00Z")) is None
    assert active_session(stamp("2026-12-23T12:00Z")) is None

def test_weekend_only_one_btc_morning_brief():
    t=stamp("2026-12-26T01:00Z")
    a,r=make_plan(snapshot(t),{},t)
    assert len(a)==1 and "BTCUSDT" in a[0]["caption"]
    assert all(s not in a[0]["caption"] for s in ("XAUUSD","NASDAQ","USTEC","USOIL","EURUSD","GBPUSD","USDJPY"))
    assert a[0]["image"]=="snapshots/BTCUSD_amd_latest.png"
    later=t+timedelta(minutes=30)
    assert make_plan(snapshot(later),r,later)[0]==[]
    for dt in ("2026-12-26T07:30Z","2026-12-27T12:30Z"):
        assert make_plan(snapshot(stamp(dt)),{},stamp(dt))[0]==[]
    sun=t+timedelta(days=1)
    assert len(make_plan(snapshot(sun),r,sun)[0])==1

def test_fixed_vn_hours_regardless_of_dst():
    for day in ("2026-12-23","2026-07-08","2026-03-18"):
        for hm in ("07:30","12:30"):
            t=stamp(f"{day}T{hm}Z")
            assert briefing_slot(t) is not None
            assert briefing_slot(t-timedelta(seconds=1)) is None


def test_hourly_cli_no_network(monkeypatch,capsys):
    import zeus_hourly_report as hourly
    monkeypatch.setattr(hourly,"telegram_call",lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError("no network")))
    monkeypatch.setattr(hourly,"ict_load",lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError("no ICT polling")))
    hourly.main()
    assert "DISABLED" in capsys.readouterr().out


def test_cli_plan_then_send_one_mocked_message(tmp_path,monkeypatch):
    import json,sys
    from unittest.mock import Mock
    import zeus_notify as m
    t=stamp("2026-12-23T07:30Z")
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):return t.astimezone(tz) if tz else t.replace(tzinfo=None)
    monkeypatch.setattr(m,"datetime",Clock)
    for k,n in (("STATE_FILE","state.json"),("DELIVERY","delivery.json"),("PLAN","plan.json")):
        monkeypatch.setattr(m,k,tmp_path/n)
    monkeypatch.setattr(m,"OUT",tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN","MOCK-ONLY")
    monkeypatch.setenv("TELEGRAM_CHAT_ID","TEST-CHAT")
    monkeypatch.setenv("GITHUB_EVENT_NAME","schedule")
    snap=snapshot(t);snap["updated_at"]=t.isoformat()
    m.STATE_FILE.write_text(json.dumps(snap))
    r=Mock(status_code=200);r.json.return_value={"ok":True,"result":{"message_id":100}}
    post=Mock(return_value=r);monkeypatch.setattr(m.requests,"post",post)
    monkeypatch.setattr(sys,"argv",["zeus_notify.py","plan"]);m.main()
    assert len(json.loads(m.PLAN.read_text()))==1
    post.assert_not_called()
    monkeypatch.setattr(sys,"argv",["zeus_notify.py","send"]);m.main()
    post.assert_called_once();assert "Đầu phiên Âu" in post.call_args.kwargs["json"]["text"]
    monkeypatch.setattr(sys,"argv",["zeus_notify.py","plan"]);m.main()
    assert json.loads(m.PLAN.read_text())==[]


def test_one_autonomous_schedule_legacy_wrapper_explicit_opt_in():
    import pathlib,re
    workflow_dir=pathlib.Path(__file__).resolve().parents[1]/".github"/"workflows"
    scheduled=[]
    for f in workflow_dir.glob("*.yml"):
        text=f.read_text()
        if re.search(r"(?m)^  schedule:\s*$",text):scheduled.append(f.name)
    assert scheduled==["zeus_radar.yml"]
    radar=(workflow_dir/"zeus_radar.yml").read_text()
    assert "Deliver combined hourly status" not in radar and "zeus_hourly_report.py" not in radar
    wrapper=(workflow_dir/"main.yml").read_text()
    assert re.search(r"(?m)^      run_scan:\s*$([\s\S]*?)^permissions:",wrapper).group(1).find("default: false")>=0
    assert "if: inputs.run_scan == true" in wrapper
    manual=(workflow_dir/"zeus_amd_manual.yml").read_text()
    assert "--once --symbols XAUUSD --no-track" in manual
