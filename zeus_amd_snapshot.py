"""Causal session map in VN time; observation levels, not calibrated reversal odds."""
from pathlib import Path
import os,tempfile
import pandas as pd

def amd_levels(f):
    vn=f.index.tz_convert("Asia/Ho_Chi_Minh")
    last=vn[-1]; shift=int(4<=last.month<=10)
    start=last.normalize()+pd.Timedelta(hours=6-shift)
    end=last.normalize()+pd.Timedelta(hours=14-shift)
    # Require the first session candle and contiguous confirmed Asian bars.
    asia=f.loc[(vn>start)&(vn<=end)]
    coverage=(not asia.empty and asia.index[0].tz_convert("Asia/Ho_Chi_Minh")==start+pd.Timedelta(minutes=15)
              and (asia.index.to_series().diff().dropna()==pd.Timedelta(minutes=15)).all())
    if not coverage:
        return dict(asia_high=None,asia_low=None,amd_daily_open=None,asia_complete=False,swept_bsl=False,swept_ssl=False,reversal_level=None,watch_high=None,watch_low=None)
    hi=float(asia.high.max());lo=float(asia.low.min());op=float(asia.open.iloc[0])
    complete=last>=end and asia.index[-1].tz_convert("Asia/Ho_Chi_Minh")==end
    post=f.loc[vn>end] if complete else f.iloc[:0]
    # A sweep is penetration and subsequent close back inside; no wick-only confirmation.
    bsl=False;ssl=False
    if not post.empty:
        bsl=bool(((post.high.cummax()>hi)&(post.close<hi)).any())
        ssl=bool(((post.low.cummin()<lo)&(post.close>lo)).any())
    pivot=hi if bsl and not ssl else lo if ssl and not bsl else None
    return dict(asia_high=hi,asia_low=lo,amd_daily_open=op,asia_complete=bool(complete),
                swept_bsl=bsl,swept_ssl=ssl,reversal_level=pivot,
                reversal_basis="Confirmed Asia sweep/reclaim observation; not a calibrated reversal." if pivot is not None else None,
                watch_high=hi if complete else None,watch_low=lo if complete else None)

def render_snapshot(f,d,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Rectangle
    from zoneinfo import ZoneInfo
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    g=f.loc[f.index>=f.index[-1]-pd.Timedelta(hours=48)].copy()
    g.index=g.index.tz_convert("Asia/Ho_Chi_Minh")
    fig,ax=plt.subplots(figsize=(12,6.8),dpi=100,facecolor="#0F172A")
    ax.set_facecolor("#0F172A")
    fig.subplots_adjust(left=.08,right=.77,top=.79,bottom=.14)
    for day in pd.date_range(g.index[0].normalize(),g.index[-1].normalize(),freq="D"):
        shift=int(4<=day.month<=10)
        for a,b,color,tag in [(6,14,"#2563EB","A"),(14,16,"#D97706","M"),(16,24,"#059669","D")]:
            t1=max(g.index[0],day+pd.Timedelta(hours=a-shift));t2=min(g.index[-1],day+pd.Timedelta(hours=b-shift))
            if t2>t1:
                ax.axvspan(t1,t2,color=color,alpha=.12)
                ax.text(t1+(t2-t1)/2,.97,tag,transform=ax.get_xaxis_transform(),ha="center",va="top",color="#CBD5E1",fontsize=8)
    delta=8/1440
    for t,r in g.iterrows():
        x=mdates.date2num(t);c="#41C9A0" if r.close>=r.open else "#F07883"
        ax.vlines(x,r.low,r.high,color=c,linewidth=.7)
        ax.add_patch(Rectangle((x-delta/2,min(r.open,r.close)),delta,max(abs(r.close-r.open),1e-7),facecolor=c,edgecolor=c,linewidth=.5))
    from zeus_plan_view import view_plan,chart_lines
    plan=view_plan(d.get("symbol"),d)
    ax.set_xlim(g.index[0],g.index[-1]+pd.Timedelta(minutes=25))
    level_prices=[v for _,v,_ in plan["levels"]]
    ax.set_ylim(min([float(g.low.min())]+level_prices)*.9995,max([float(g.high.max())]+level_prices)*1.0005)
    labels=[]
    for key,name,color in [("amd_daily_open","AMD Open","#B0C4DE"),("asia_high","Asia H","#5EA8F5"),("asia_low","Asia L","#5EA8F5"),("reversal_level","Reclaim","#EBC676"),("gamma_flip","Gamma flip","#EBC676"),("call_wall","Call wall","#C084FC"),("put_wall","Put wall","#C084FC")]:
        v=d.get(key)
        if isinstance(v,(float,int)) and ax.get_ylim()[0]<=v<=ax.get_ylim()[1]:
            if not any(abs(prev-v)<1e-8 for prev in labels):
                ax.axhline(v,color=color,linestyle="--",linewidth=.7,alpha=.8);ax.text(1.015,v,f"{name} {v:,.2f}",transform=ax.get_yaxis_transform(),color=color,fontsize=8,va="center");labels.append(v)
    for name,v,color in plan["levels"]:
        ax.hlines(v,g.index[-1]-pd.Timedelta(hours=2),g.index[-1]+pd.Timedelta(minutes=25),color=color,ls="--",lw=1.5)
        ax.annotate(f"{name.strip()} {v:,.2f}",(g.index[-1],v),ha="right",va="bottom",fontsize=7.5,color=color)
    ax.grid(axis="y",alpha=.13);ax.tick_params(colors="#B7C7DE",labelsize=9);ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M",tz=ZoneInfo("Asia/Ho_Chi_Minh")))
    for sp in ax.spines.values():sp.set_color("#334155")
    fig.text(.08,.94,f"ZEUS  /  {d.get('symbol')}  ·  M15 · {d.get('action_gate','WAIT')}",color="#F4F7FB",fontsize=18,weight="bold")
    fig.text(.08,.89,f"Nến M15 đóng {d.get('timestamp_vn','—')} VN  |  {d.get('source','Research')} · bối cảnh H1",color="#A9B9D0",fontsize=10)
    fig.text(.08,.845,f"R_K {d.get('r_k','—')}   •   W2 Z {d.get('w2_z','—')}   •   {d.get('v43_guard','—')}",color="#EBC676",fontsize=10)
    def px(x):return f"{x:,.2f}" if isinstance(x,(int,float)) else "—"
    import textwrap
    summary="\n".join("\n".join(textwrap.wrap(line,29,break_long_words=False)) for line in chart_lines(plan))
    fig.text(.79,.69,summary,color="#CBD5E1",fontsize=8.5,linespacing=1.45,va="top")
    fig.text(.08,.045,"Model distribution · research only · no execution ticket on WAIT",color="#A9B9D0",fontsize=9)
    fd,tmp=tempfile.mkstemp(suffix=".png",dir=path.parent);os.close(fd)
    try:
        fig.savefig(tmp,dpi=100,facecolor=fig.get_facecolor());os.replace(tmp,path)
    finally:
        plt.close(fig);Path(tmp).unlink(missing_ok=True)
