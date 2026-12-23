"""Manual options metadata is declared, not independent verification."""
from datetime import timezone
import math,json
from pathlib import Path
import pandas as pd

def load_surface(path,symbol,instrument,as_of):
    try:
        raw=json.loads(Path(path).read_text())
        d=raw.get(symbol)
        if not isinstance(d,dict) or not d.get("source") or d.get("instrument")!=instrument:
            return {"options_surface_status":"AWAITING_MATCHED_OPTIONS_CHAIN"}
        t=pd.Timestamp(d["as_of"])
        if t.tzinfo is None or not 0<=(pd.Timestamp(as_of)-t).total_seconds()<=86400:
            return {"options_surface_status":"STALE_OR_INVALID_OPTIONS_METADATA"}
        a,r,n,b=(float(d[k]) for k in ("sabr_alpha","sabr_rho","sabr_nu","sabr_beta"))
        if not all(math.isfinite(x) for x in (a,r,n,b)) or not(a>0 and -1<r<1 and n>=0 and 0<=b<=1):
            return {"options_surface_status":"INVALID_OPTIONS_PARAMETERS"}
        return {"options_surface_status":"DECLARED_PARAMS_NOT_INDEPENDENTLY_VERIFIED",
                "declared_options_source":str(d["source"])[:200],"declared_options_as_of":t.isoformat(),
                "declared_sabr_alpha":a,"declared_sabr_rho":r,"declared_sabr_nu":n,"declared_sabr_beta":b,
                "dupire_local_vol_pct":None}
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return {"options_surface_status":"AWAITING_MATCHED_OPTIONS_CHAIN"}
