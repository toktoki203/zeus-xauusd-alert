"""Source-disclosed BTC M30 candles and conditional v6.1 plan; no synthetic trajectory."""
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
from zeus_market_policy import BITGET_BTC_SOURCE, BITGET_BTC_BASIS

VN=ZoneInfo("Asia/Ho_Chi_Minh")
def plan_levels(d):
    """Use computed levels only. Watch thresholds are not orders or a forecast path."""
    plan=d.get("v6_plan") or {}
    liq=d.get("liquidity_map") or {}
    active=d.get("v6_active") or {}
    levels=[]
    def add(label,value,color):
        if isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value) and value>0:
            levels.append((label,float(value),color))
    if active.get("source_basis")==BITGET_BTC_BASIS and d.get("source")==BITGET_BTC_SOURCE and active.get("state") in ("PENDING","ACTIVE","SWING_HOLD"):
        for name,key,col in (("ENTRY","entry","#60a5fa"),("SL","sl","#f17680"),
                             ("TP1","tp1","#29b792"),("TP2","tp2","#29b792")):
            add(name,active.get(key),col)
    else:
        add("WATCH > ",plan.get("watch_buy_above"),"#29b792")
        add("WATCH < ",plan.get("watch_sell_below"),"#f17680")
    if liq.get("source_type")=="STRUCTURAL_OHLC_POOL" and liq.get("is_l2") is False:
        add("BSL proxy",liq.get("nearest_bsl_pool"),"#a78bfa")
        add("SSL proxy",liq.get("nearest_ssl_pool"),"#a78bfa")
    return levels

def render_crypto_snapshot(f,d,path):
    g=m30(f).tail(96).copy()
    if g.empty:raise ValueError("No complete M30")
    g.index=g.index.tz_convert(VN)
    er=d.get("early_reversal",{});m=er.get("M30",{});e=m.get("events",[])
    fig,(ax,vol)=plt.subplots(2,1,figsize=(12,6.8),dpi=100,facecolor="#0f172a",
                              gridspec_kw={"height_ratios":[4,1]},sharex=True)
    fig.subplots_adjust(left=.075,right=.72,top=.79,bottom=.12,hspace=.05)
    for a in (ax,vol):
        a.set_facecolor("#0f172a");a.grid(axis="y",alpha=.12);a.tick_params(colors="#a2b2c8",labelsize=8)
        for sp in a.spines.values():sp.set_color("#334155")
    width=18/1440
    for t,r in g.iterrows():
        x=md.date2num(t);col="#29b792" if r.close>=r.open else "#e76b79"
        ax.vlines(x,r.low,r.high,color=col,linewidth=.7)
        ax.add_patch(Rectangle((x-width/2,min(r.open,r.close)),width,max(abs(r.close-r.open),1e-7),facecolor=col,edgecolor=col,linewidth=.5))
        if math.isfinite(r.volume): vol.bar(x,r.volume,width=width,color=col,alpha=.8)
    levels=plan_levels(d)
    futures=g.index[-1]+pd.Timedelta(hours=6)
    prices=[v for _,v,_ in levels]
    ax.set_ylim(min([float(g.low.min())]+prices)*.998,max([float(g.high.max())]+prices)*1.002)
    ax.set_xlim(g.index[0]-pd.Timedelta(minutes=25),futures)
    ax.axvspan(g.index[-1]+pd.Timedelta(minutes=15),futures,color="#233449",alpha=.6,zorder=0)
    ax.axvline(g.index[-1],color="#64748b",linewidth=1,linestyle=":")
    for label,price,col in levels:
        ax.hlines(price,g.index[-1],futures,color=col,linewidth=1.2,linestyles="--",alpha=.9)
    ax.text(.98,.98,"CONDITIONAL PLAN",transform=ax.transAxes,ha="right",va="top",fontsize=8,color="#cbd5e1")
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
    bitget=d.get("source")==BITGET_BTC_SOURCE and d.get("data_mode")=="LIVE_API"
    vol.set_ylabel("Volume (BTC base)" if bitget else "Reported volume",color="#94a3b8",fontsize=8)
    fig.text(.075,.93,"ZEUS QUANT 6.1  •  BTCUSDT  •  M30" if bitget else "ZEUS QUANT 6.1  •  BTC research  •  M30",color="#f1f5f9",fontsize=18,weight="bold")
    fig.text(.075,.88,f"{BITGET_BTC_SOURCE if bitget else d.get('source','Unverified OHLCV fixture')} | đóng {g.index[-1]:%d/%m %H:%M} VN · research / {d.get('execution_gate','WAIT')}",color="#94a3b8",fontsize=10)
    def v(x):return f"{x:,.2f}" if isinstance(x,(int,float)) and math.isfinite(x) else "—"
    fig.text(.74,.74,"V6.1 | PLAN & WATCH",color="#e2e8f0",fontsize=10,weight="bold")
    fig.text(.74,.69,"M30: "+str(m.get("status","WAIT")).replace("_"," "),color="#f1b96a",fontsize=8)
    fig.text(.74,.65,"M15: "+str(er.get("M15",{}).get("status","WAIT")).replace("_"," "),color="#94a3b8",fontsize=8)
    plan=d.get("v6_plan") or {}
    no_vol=any(er.get(tf,{}).get("status") in (None,"NO_VOLUME_OR_WARMUP") for tf in ("M15","M30"))
    fig.text(.74,.60,"WAIT | Volume unavailable" if no_vol else "Research: "+str(plan.get("status","WAIT")),
             color="#e2e8f0",fontsize=9,weight="bold")
    for idx,(label,value,col) in enumerate(levels):
        fig.text(.74,.55-idx*.039,f"{label}  {v(value)}",color=col,fontsize=9)
    active=d.get("v6_active") or {}
    tracked=active.get("source_basis")==BITGET_BTC_BASIS and d.get("source")==BITGET_BTC_SOURCE and active.get("state") in ("PENDING","ACTIVE","SWING_HOLD")
    fig.text(.74,.29,"SIMULATED TRACKER; not broker" if tracked else "Watch triggers, not limit orders",color="#94a3b8",fontsize=8)
    fig.text(.74,.25,"BSL/SSL: structural OHLC pools",color="#94a3b8",fontsize=8)
    fig.text(.74,.21,"OI: unavailable | no fake-volume proof",color="#94a3b8",fontsize=8)
    if not g.volume.notna().any():
        vol.text(.5,.5,"No reported volume",transform=vol.transAxes,ha="center",color="#94a3b8")
    fig.text(.74,.16,"Dashed = conditional price levels\nNo guaranteed direction or timing",color="#94a3b8",fontsize=8,linespacing=1.4)
    fig.text(.075,.04,"Completed M30 pairs from Bitget M15 · dashed = conditional plan · no execution" if bitget else "Completed M30 pairs from supplied M15 · dashed = conditional plan · no execution",color="#94a3b8",fontsize=8)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=100,facecolor=fig.get_facecolor());plt.close(fig)
