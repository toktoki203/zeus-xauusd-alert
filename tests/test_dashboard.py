import json
from unittest.mock import patch
from test_zeus_math import sample, z
from zeus_context import describe


def test_context():
    f = sample()
    c = describe(f,z.diagnostics(f,"XAUUSD"))
    json.dumps(c,allow_nan=False)
    assert len(c["bins"]) == len(c["bars"]) == 24
    assert max(c["density"]) == 1
    assert -100 <= c["score"] <= 100 and 0 <= c["speed_pct"] <= 100
    assert c["days"] < 10
    b = c["bars"][-1]
    assert abs(b["body"]+b["upper"]+b["lower"]-100)<1e-7
    g = f.drop(f.index[-2])
    assert describe(g,z.diagnostics(g,"XAUUSD"))["rv"]["6"] is None


def test_terminal():
    import pytest
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    f = sample()
    with patch.object(z,"simulate",return_value=([1,2,3],[1,2,3])):
        d = z.scan_one("XAUUSD",f,f.index[-1])
    d.update(data_mode="CSV_REPLAY",action_gate="PRE_EXPANSION",closed_at="2000-01-01T00:00:00Z")
    state = {"assets":{"XAUUSD":d},"updated_at":d["closed_at"]}
    with patch.object(z,"read_state",return_value=state):
        app = AppTest.from_file(str(z.ROOT/"zeus_dashboard.py"),default_timeout=20).run()
        assert not app.exception and "WAIT" in app.info[0].value
        assert len(app.get("plotly_chart"))==2
        state["assets"]={}
        app.run()
        assert not app.exception and app.warning
