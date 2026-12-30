"""Private, read-only replay export. No credentials, broker integration or signal decisions."""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, re, zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

VN=timezone(timedelta(hours=7))
from zeus_market_policy import SYMBOLS
def canonical(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)
def cell(x):
    if x is None: return ""
    if isinstance(x,(dict,list)): return canonical(x)
    if isinstance(x,str) and x.startswith(("=","+","-","@")): return "'"+x
    return x
def output(path,fields,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n"); w.writeheader()
        for row in rows: w.writerow({k:cell(row.get(k)) for k in fields})
    tmp.replace(path)
def capture_frame(f,d,sym,root,*,captured_at,run_id,sha):
    """Persist the exact validated closed-M15 input window; no synthetic bars."""
    if sym not in SYMBOLS: raise ValueError("symbol")
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    csvname=sym+"_input.csv"; meta=root/(sym+"_input.json")
    payload=f.to_csv(index_label="timestamp",na_rep="",lineterminator="\n").encode("utf-8")
    manifest={"schema_version":1,"symbol":sym,"source":d.get("source"),"data_mode":d.get("data_mode"),
              "timestamp_kind":"close","timeframe":"M15","captured_at":captured_at,"closed_at":d.get("closed_at"),
              "run_id":str(run_id),"git_sha":sha,"rows":len(f),"file":csvname,
              "sha256":hashlib.sha256(payload).hexdigest(),"volume_basis":(d.get("provenance") or {}).get("volume_basis"),
              "source_basis":d.get("source_basis"),"quote_volume_basis":(d.get("provenance") or {}).get("quote_volume_basis"),
              "oi_basis":(d.get("provenance") or {}).get("oi_basis"),
              "oi_observed_at":f.attrs.get("oi_observed_at"),"oi_causal_entry_feature":False}
    raw=root/csvname
    for target,data in ((raw,payload),(meta,canonical(manifest).encode())):
        tmp=target.with_suffix(target.suffix+".tmp"); tmp.write_bytes(data); tmp.replace(target)
    return manifest
def vn_day(value):
    try:
        t=datetime.fromisoformat(value.replace("Z","+00:00"))
        if t.tzinfo is None: return None
        return t.astimezone(VN).date().isoformat()
    except (ValueError,TypeError,AttributeError): return None
def read_member(z,basename):
    matches=[n for n in z.namelist() if n.rsplit("/",1)[-1]==basename]
    if len(matches)!=1: raise ValueError("missing/duplicate "+basename)
    return z.read(matches[0])
def setup_fields(s,prefix):
    s=s if isinstance(s,dict) else {}
    return {prefix+k:s.get(k) for k in ("id","state","side","entry","sl","orig_sl","tp1","tp2","rr_net","cost_usd","mc_ev_eff_r","mc_fill_pct","locked_r","rem_weight","last_bar_iso")}
def collect(paths,day,out):
    decisions=[]; events=[]; inputs=[]; status=[]; seen_runs=set(); seen_events=set()
    for path in sorted(map(Path,paths)):
        run_match=re.search(r"run-(\d+)",path.name)
        if not run_match: raise ValueError("archive name must contain run-ID")
        run=run_match.group(1)
        if run in seen_runs: continue
        with zipfile.ZipFile(path) as z:
            s=json.loads(read_member(z,"zeus_radar_state.json")); observed=s.get("updated_at")
            if vn_day(observed)!=day: continue
            seen_runs.add(run)
            for sym,d in s.get("assets",{}).items():
                if sym not in SYMBOLS or not isinstance(d,dict): continue
                plan=d.get("v6_plan") or {}
                base={"run_id":run,"observed_utc":observed,"symbol":sym,"source":d.get("source"),
                      "data_mode":d.get("data_mode"),"closed_utc":d.get("closed_at"),"engine_version":s.get("engine_version"),
                      "model_version":plan.get("version"),"execution_gate":d.get("execution_gate") or d.get("action_gate"),
                      "execution_source_verified":d.get("execution_source_verified"),"model_status":plan.get("status"),
                      "reason":d.get("reason"),"price":d.get("price"),"r_k":d.get("r_k"),"z20":d.get("z20_model"),
                      "sigma_m15":d.get("sigma_m15"),"atr":d.get("atr"),"market_lock":d.get("market_lock"),
                      "v43_guard":d.get("v43_guard"),"stale":d.get("stale"),"rule_matrix":d.get("rule_matrix"),
                      "execution_basis":"MODEL_REFERENCE_NOT_BROKER_FILL"}
                row={**base,**setup_fields(plan.get("setup_candidate") or plan.get("setup"),"candidate_"),
                     **setup_fields(d.get("v6_active"),"tracked_")}
                decisions.append(row); n_input=0; input_status="MARKET_CLOSED_NOT_REQUESTED" if d.get("data_mode")=="MARKET_CLOSED" else "NOT_CAPTURED"
                try:
                    m=json.loads(read_member(z,sym+"_input.json"))
                    b=read_member(z,sym+"_input.csv")
                    if (m.get("symbol")!=sym or m.get("run_id")!=run or m.get("source")!=d.get("source")
                        or m.get("closed_at")!=d.get("closed_at") or m.get("timestamp_kind")!="close"
                        or hashlib.sha256(b).hexdigest()!=m.get("sha256")): raise ValueError("manifest mismatch")
                    raw=list(csv.DictReader(io.StringIO(b.decode("utf-8"))))
                    if len(raw)!=m.get("rows") or len({x["timestamp"] for x in raw})!=len(raw): raise ValueError("row mismatch")
                    for x in raw:
                        inputs.append({"run_id":run,"symbol":sym,"source":m["source"],"git_sha":m.get("git_sha"),
                                       "captured_at":m.get("captured_at"),"timestamp_kind":"close",
                                       "manifest_sha256":m["sha256"],"source_basis":m.get("source_basis"),
                                       "oi_observed_at":m.get("oi_observed_at"),"oi_causal_entry_feature":False,
                                       **{k:x.get(k) for k in ("timestamp","open","high","low","close","volume","quote_volume","oi_base","oi_quote")}})
                    n_input=len(raw); input_status="VERIFIED_ARTIFACT_HASH"
                except (ValueError,KeyError,TypeError,UnicodeError,json.JSONDecodeError):
                    if any(n.endswith(sym+"_input.json") or n.endswith(sym+"_input.csv") for n in z.namelist()):
                        input_status="INVALID_CAPTURE_NOT_USED"
                status.append({"run_id":run,"symbol":sym,"observed_utc":observed,"decision":base["execution_gate"],
                               "model_status":base["model_status"],"input_rows":n_input,"input_status":input_status})
                for ev in d.get("v6_events") or []:
                    if not isinstance(ev,dict) or not ev.get("event_id"): continue
                    key=(sym,ev["event_id"])
                    if key in seen_events: continue
                    seen_events.add(key)
                    events.append({"run_id":run,"observed_utc":observed,"symbol":sym,"source":d.get("source"),
                                   "event_id":ev["event_id"],"kind":ev.get("kind"),"event_json":ev,
                                   "execution_basis":"MODEL_REFERENCE_NOT_BROKER_FILL"})
    out=Path(out)
    df=["run_id","observed_utc","symbol","source","data_mode","closed_utc","engine_version","model_version","execution_gate",
        "execution_source_verified","model_status","reason","price","r_k","z20","sigma_m15","atr","market_lock","v43_guard","stale","rule_matrix","execution_basis"]
    setupcols=list(setup_fields({},"candidate_"))+list(setup_fields({},"tracked_"))
    output(out/f"QUANT_DECISIONS_{day}.csv",df+setupcols,decisions)
    output(out/f"QUANT_EVENTS_{day}.csv",["run_id","observed_utc","symbol","source","event_id","kind","event_json","execution_basis"],events)
    output(out/f"QUANT_INPUTS_{day}.csv",["run_id","symbol","source","git_sha","captured_at","timestamp_kind","manifest_sha256","source_basis","oi_observed_at","oi_causal_entry_feature","timestamp","open","high","low","close","volume","quote_volume","oi_base","oi_quote"],inputs)
    output(out/f"QUANT_DAILY_{day}.csv",["run_id","symbol","observed_utc","decision","model_status","input_rows","input_status"],status)
    return {"runs":len(seen_runs),"decisions":len(decisions),"events":len(events),"input_rows":len(inputs)}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--day",required=True);p.add_argument("--output",required=True);p.add_argument("archives",nargs="*")
    a=p.parse_args();print(canonical(collect(a.archives,a.day,a.output)))
