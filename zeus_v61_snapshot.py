"""Dedicated Bybit M30 snapshot from the same M15 trade candles, no synthetic trajectory."""
from pathlib import Path
from zoneinfo import ZoneInfo
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.patches import Rectangle
import pandas as pd
from zeus_v61_reversal import m30

VN=ZoneInfo("Asia/Ho_Chi_Minh")
def render_crypto_snapshot(f,d,path):
    g=m30(f).tail(96).copy()
    if g.empty:raise ValueError("No complete M30")
    g.index=g.index.tz_convert(VN)
    er=d.get("early_reversal",{});m=er.get("M30",{});e=m.get("events",[])
    oi=d.get("open_interest") or {}
    fig,(ax,vol)=plt.subplots(2,1,figsize=(12,6.8),dpi=100,facecolor="#0f172a",
                              gridspec_kw={"height_ratios":[4,1]},sharex=True)
    fig.subplots_adjust(left=.075,right=.77,top=.79,bottom=.12,hspace=.05)
    for a in (ax,vol):
        a.set_facecolor("#0f172a");a.grid(axis="y",alpha=.12);a.tick_params(colors="#a2b2c8",labelsize=8)
        for sp in a.spines.values():sp.set_color("#334155")
    width=18/1440
    for t,r in g.iterrows():
        x=md.date2num(t);col="#29b792" if r.close>=r.open else "#e76b79"
        ax.vlines(x,r.low,r.high,color=col,linewidth=.7)
        ax.add_patch(Rectangle((x-width/2,min(r.open,r.close)),width,max(abs(r.close-r.open),1e-7),facecolor=col,edgecolor=col,linewidth=.5))
        vol.bar(x,r.volume,width=width,color=col,alpha=.8)
    ax.set_ylim(float(g.low.min())*.998,float(g.high.max())*1.002)
    ax.set_xlim(g.index[0]-pd.Timedelta(minutes=25),g.index[-1]+pd.Timedelta(minutes=40))
    # Last two historical watches, frozen when created; red only on a later confirmed bar.
    for w in [x for x in e if x.get("kind")=="PUMP_WATCH"][-2:]:
        t=pd.Timestamp(w["closed_at"]).tz_convert(VN)
        if t<g.index[0] or t>g.index[-1]:continue
        result=next((x for x in e if x.get("watch_closed_at")==w["closed_at"] and x.get("kind") in {"PUMP_FAIL","INVALID","EXPIRED","DATA_GAP"}),None)
        col="#f17680" if result and result["kind"]=="PUMP_FAIL" else "#eab75b" if not result else "#64748b"
        end=pd.Timestamp(result["closed_at"]).tz_convert(VN) if result else g.index[-1]+pd.Timedelta(minutes=30)
        ax.add_patch(Rectangle((md.date2num(t),w["bottom"]),md.date2num(end)-md.date2num(t),
                               w["top"]-w["bottom"],facecolor=col,edgecolor=col,alpha=.18,linestyle="--"))
        ax.annotate(f"PUMP? {w['rvol']:.1f}x",(t,w["top"]),xytext=(0,8),textcoords="offset points",ha="center",color="#eab75b",fontsize=8,weight="bold")
        if result:
            rt=pd.Timestamp(result["closed_at"]).tz_convert(VN)
            if rt in g.index:
                ax.annotate(result["kind"].replace("_"," "),(rt,float(g.loc[rt,"high"])),xytext=(0,16),textcoords="offset points",ha="center",color=col,fontsize=8,weight="bold")
    for event in [x for x in e if x.get("kind") in {"EXHAUSTION","ARMED_SELL_WATCH","MSS_FVG_CONFIRMED"}][-3:]:
        t=pd.Timestamp(event["closed_at"]).tz_convert(VN)
        if t in g.index:
            ax.annotate(event["kind"].replace("_"," "),(t,float(g.loc[t,"high"])),xytext=(0,8),textcoords="offset points",ha="center",color="#f1a86d",fontsize=7)
    vol.xaxis.set_major_formatter(md.DateFormatter("%d/%m %H:%M",tz=VN))
    vol.set_ylabel("Volume BTC",color="#94a3b8",fontsize=8)
    fig.text(.075,.93,"ZEUS QUANT 6.1  •  BTCUSDT PERP  •  M30",color="#f1f5f9",fontsize=18,weight="bold")
    fig.text(.075,.88,f"BYBIT · trade candles | đóng {g.index[-1]:%d/%m %H:%M} VN · research / {d.get('execution_gate','WAIT')}",color="#94a3b8",fontsize=10)
    def v(x):return f"{x:,.2f}" if isinstance(x,(int,float)) and math.isfinite(x) else "—"
    fig.text(.79,.71,"EARLY REVERSAL",color="#e2e8f0",fontsize=10,weight="bold")
    fig.text(.79,.66,"M30: "+str(m.get("status","WAIT")).replace("_"," "),color="#f1b96a",fontsize=8,wrap=True)
    fig.text(.79,.60,"M15: "+str(er.get("M15",{}).get("status","WAIT")).replace("_"," "),color="#94a3b8",fontsize=8,wrap=True)
    fig.text(.79,.49,"OI BYBIT (BTC)\n"+v(oi.get("value"))+"\nΔ "+v(oi.get("oi_elapsed_minutes"))+"m: "+v(oi.get("delta_pct"))+"%",color="#cbd5e1",fontsize=10,linespacing=1.5)
    quote=d.get("latest_quote") or {}
    if quote.get("status")=="OBSERVED":
        qt=pd.Timestamp(quote["api_time"]).tz_convert(VN)
        fig.text(.79,.30,f"LAST TRADE {v(quote.get('last_price'))}\nAPI {qt:%H:%M:%S} VN",color="#cbd5e1",fontsize=9,linespacing=1.4)
    fig.text(.79,.17,"No broker fill\nNo calibrated odds\nNo fake-volume proof",color="#94a3b8",fontsize=9,linespacing=1.5)
    fig.text(.075,.04,"Only completed M30 pairs from Bybit M15 trades · OI context only · no order execution",color="#94a3b8",fontsize=8)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=100,facecolor=fig.get_facecolor());plt.close(fig)
