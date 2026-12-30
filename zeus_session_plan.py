"""Session-specific AMD research planner, causal (closed M15), no trade orders.
Empirical session transitions are descriptions of available complete research days,
not estimates of validated trade win rates. MC remains a separate diagnostic.
"""
from datetime import datetime,time,timedelta
from zoneinfo import ZoneInfo
import math
import numpy as np
import pandas as pd

VN=ZoneInfo("Asia/Ho_Chi_Minh")
STEP=pd.Timedelta(minutes=15)
STATES=("BELOW","INSIDE","ABOVE")

def session_times(day):
    """Asian range follows current engine convention; market-open clocks use real DST."""
    local=pd.Timestamp(day).tz_localize(VN)
    shift=int(4<=local.month<=10)  # match existing AMD Asia-range convention
    def open_at(zone):
        return pd.Timestamp(datetime.combine(local.date(),time(8),tzinfo=ZoneInfo(zone))).tz_convert(VN)
    return (local+pd.Timedelta(hours=6-shift), local+pd.Timedelta(hours=14-shift),
            open_at("Europe/London"),open_at("America/New_York"),local+pd.Timedelta(days=1))

def contiguous_slice(f,start,end):
    """Candles close in (start,end], exactly all 15m timestamps."""
    g=f.loc[(f.index>start)&(f.index<=end)]
    n=int((end-start)/STEP)
    if n<=0 or len(g)!=n or g.index[0]!=start+STEP or g.index[-1]!=end or not g.index.to_series().diff().dropna().eq(STEP).all():
        return None
    return g

def state_at(p,lo,hi):
    return "BELOW" if p<lo else "ABOVE" if p>hi else "INSIDE"

def pre_features(g,lo,hi):
    eq=(lo+hi)/2
    if len(g)<5:return None
    px=float(g.close.iloc[-1]);mom=px-float(g.close.iloc[-5])
    return (int(px>=eq),int(mom>=0))

def historical_transitions(f,t0):
    """Only complete earlier calendar days from exact input stream; no future rows."""
    f=f.loc[f.index<=t0];current=t0.tz_convert(VN).date()
    rows=[]
    for day in sorted(set(f.index.tz_convert(VN).date)):
        if day>=current or day.weekday()>=5:continue
        a0,a1,london,ny,end=session_times(day)
        asia=contiguous_slice(f,a0,a1)
        eu=contiguous_slice(f,a1,ny)
        us=contiguous_slice(f,ny,end)
        if asia is None or eu is None or us is None:continue
        lo=float(asia.low.min());hi=float(asia.high.max())
        if not lo<hi:continue
        feat=pre_features(asia,lo,hi)
        rows.append(dict(day=str(day),features=feat,eu=state_at(float(eu.close.iloc[-1]),lo,hi),
                         us=state_at(float(us.close.iloc[-1]),lo,hi)))
    return rows

def counts(rows,key):
    count={s:sum(r[key]==s for r in rows) for s in STATES}
    return dict(n=len(rows),counts=count)

def wilson(k,n,z=1.96):
    if n==0:return None
    p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [max(0,center-half),min(1,center+half)]

def structure(f,a1,lo,hi,t0):
    """Observe sweeps, displacement MSS and break/retest from closed candles.
    Pivot known at sweep iff right 2 confirmation bars finish before sweep.
    A sweep is not a liquidity/order-book observation.
    """
    x=f.loc[f.index<=t0].tail(200)
    o=x.open.to_numpy(float); h=x.high.to_numpy(float); l=x.low.to_numpy(float); c=x.close.to_numpy(float)
    t=x.index
    body=np.abs(c-o)
    events=[]; sweeps=[]; active=None; last_break=None; segments=[]
    for i in range(len(x)):
        if t[i]<=a1 or i<20: continue
        if not t[max(0,i-20):i+1].to_series().diff().dropna().eq(STEP).all():continue
        lower=l[i]<lo and lo<c[i]<hi
        upper=h[i]>hi and lo<c[i]<hi
        if lower and upper:
            active=None;events.append((t[i],"DUAL_SWEEP",None));continue
        if lower or upper:
            side="LONG" if lower else "SHORT"
            pool=lo if lower else hi
            candidates=[]
            for k in range(max(2,i-50),i-2):
                w=h[k-2:k+3] if lower else l[k-2:k+3]
                pivot=h[k] if lower else l[k]
                if (pivot>max(w[0],w[1],w[3],w[4])) if lower else (pivot<min(w[0],w[1],w[3],w[4])):
                    candidates.append(k)
            threshold=(float(h[candidates[-1]]) if lower else float(l[candidates[-1]])) if candidates else None
            active=dict(side=side,pool=pool,at=t[i],mss_level=threshold,extreme=float(l[i] if lower else h[i]))
            sweeps.append(active.copy());events.append((t[i],"SSL_RECLAIM" if lower else "BSL_RECLAIM",pool))
        if active and t[i]>active['at']:
            side=active['side']
            if (side=="LONG" and c[i]<lo) or (side=="SHORT" and c[i]>hi):active=None
            elif active['mss_level'] is not None:
                threshold=active['mss_level']
                displace=body[i]>=1.5*float(np.mean(body[i-20:i])) and body[i]>0
                crossed=(c[i]>threshold and c[i-1]<=threshold and c[i]>o[i]) if side=="LONG" else (c[i]<threshold and c[i-1]>=threshold and c[i]<o[i])
                if displace and crossed:
                    events.append((t[i],"MSS_BULL" if side=="LONG" else "MSS_BEAR",threshold));active=None
        if c[i]<lo and c[i-1]<lo:
            if last_break!="BELOW":events.append((t[i],"BREAK_BELOW",lo));last_break="BELOW"
            if h[i]>=lo:events.append((t[i],"RETEST_BELOW",lo))
        elif c[i]>hi and c[i-1]>hi:
            if last_break!="ABOVE":events.append((t[i],"BREAK_ABOVE",hi));last_break="ABOVE"
            if l[i]<=hi:events.append((t[i],"RETEST_ABOVE",hi))
        elif lo<=c[i]<=hi:last_break=None
    recent=events[-1] if events else None
    return dict(event=recent[1] if recent else "NO_TRIGGER",level=recent[2] if recent else None,
                time=recent[0].tz_convert(VN).strftime("%H:%M") if recent else None,
                active_sweep=active,events=events)

def build_session_plan(f,d):
    t0=pd.Timestamp(d["closed_at"])
    f=f.loc[f.index<=t0].copy()
    if f.empty or f.index[-1]!=t0 or not np.isclose(f.close.iloc[-1],d["price"],rtol=0,atol=1e-6):
        raise ValueError("Snapshot and candle evidence mismatch")
    day=t0.tz_convert(VN).date()
    a0,a1,london,ny,end=session_times(day)
    a=d["amd_plan"];lo=float(a["asia_low"]);hi=float(a["asia_high"]);eq=(lo+hi)/2
    if not lo<hi:raise ValueError("invalid Asia range")
    complete=a.get("asia_complete") is True and t0>=a1
    asia=contiguous_slice(f,a0,a1) if complete else None
    if asia is None or not np.isclose(asia.low.min(),lo,atol=1e-6,rtol=0) or not np.isclose(asia.high.max(),hi,atol=1e-6,rtol=0):
        complete=False
    event=structure(f,a1,lo,hi,t0) if complete else dict(event="ASIA_NOT_FROZEN",level=None,time=None,active_sweep=None,events=[])
    hist=historical_transitions(f,t0)
    feat=pre_features(asia,lo,hi) if complete else None
    analog=[x for x in hist if feat is not None and x['features']==feat]
    eu_counts=counts(analog,"eu")
    us_counts={s:counts([r for r in hist if r['eu']==s],"us") for s in STATES}
    pulse=d.get("w2_z") is not None and d["w2_z"]>=2 and d.get("vr_t",1)<.95
    side="LOWER" if not pulse and d["mu_1h"]<0 and d.get("r_k",0)>=1.25 else "UPPER" if not pulse and d["mu_1h"]>0 and d.get("r_k",0)>=1.25 else "NEUTRAL" 
    if a.get('scenario_type'):
        side={'BULLISH_CONTEXT':'UPPER','BEARISH_CONTEXT':'LOWER'}.get(a['bias'],'NEUTRAL') if a['scenario_type']!='NEUTRAL_WAIT' else 'NEUTRAL'
    guard=str(d.get("v43_guard","UNVERIFIED"))
    blocked=(a.get('in_eq_chop') is True or pulse) or (side=="LOWER" and guard in ("VETO_SHORT_LIMIT","SQUEEZE_BULL","VETO_LIMIT")) or (side=="UPPER" and guard in ("VETO_LONG_LIMIT","SQUEEZE_BEAR","VETO_LIMIT"))
    pdh=a.get('pdh');pdl=a.get('pdl')
    down=float(pdl) if pdl is not None and float(pdl)<lo else None
    up=float(pdh) if pdh is not None and float(pdh)>hi else None
    # London outcome observed only after complete London preparation/session window.
    eu_now=None
    if t0>=ny:
        eu=contiguous_slice(f,a1,ny)
        if eu is not None:eu_now=state_at(float(eu.close.iloc[-1]),lo,hi)
    return dict(lo=lo,hi=hi,eq=eq,complete=complete,side=side,blocked=blocked,guard=guard,
                event=event,pulse=pulse,eu_counts=eu_counts,us_counts=us_counts,num_days=len(hist),eu_now=eu_now,
                down=down,up=up,times=(a0,a1,london,ny,end),position=state_at(d["price"],lo,hi))

def _fmt(x):
    return f"{x:,.2f}" if x is not None and math.isfinite(float(x)) else '—'

def _count_text(c):
    # Explicit observed sample counts; unvalidated frequencies never used to set bias.
    n=c['n'];a=c['counts']
    if not n:return "N/A · chưa có phiên đủ dữ liệu"
    return f"{a['BELOW']} dưới / {a['INSIDE']} trong / {a['ABOVE']} trên · n={n}"

def draw_session_card(d,f,outfile):
    from zeus_amd_forward import forecast,draw_density,day_timeline
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    p=build_session_plan(f,d);r=forecast(d);tl=day_timeline(d)
    ink,mut,red,teal,gold,purp='#172635','#657484','#C43845','#0E8175','#A16B1C','#7663A2'
    lo,hi,eq=p['lo'],p['hi'],p['eq'];a=d["amd_plan"];t0=tl['t0']; day=tl['day']
    hv=lambda t:(t.to_pydatetime()-day).total_seconds()/3600
    at,ae,lon,ny,end=[hv(t) for t in p['times']]
    fig=plt.figure(figsize=(16,11),dpi=100,facecolor='white')
    def ft(x,y,s,**kw):fig.text(x,y,s,color=kw.pop('color',ink),**kw)
    def box(x,y,w,h,title,lines,color=ink):
        fig.add_artist(FancyBboxPatch((x,y),w,h,transform=fig.transFigure,boxstyle="round,pad=.009,rounding_size=.012",fc='#F8FAFC',ec='#D9E1E8',lw=.9,zorder=-1))
        ft(x+.013,y+h-.027,title,fontsize=12,color=color,weight='bold')
        for j,s in enumerate(lines):ft(x+.013,y+h-.062-j*.029,s,fontsize=10,color=ink)
    try:
        ft(.05,.958,'Z E U S   /   Q U A N T   D E S K',fontsize=12,color=gold,weight='bold')
        ft(.05,.914,'XAU/USD  |  M15 · BẢN ĐỒ AMD THEO PHIÊN',fontsize=25,weight='bold')
        ft(.05,.880,f"Nến M15 đã đóng {d['timestamp_vn']} VN  |  Bối cảnh H1 · HTF 10D  |  Twelve Data (không phải OANDA)",fontsize=12,color=mut)
        v6=d.get("v6_plan") if isinstance(d.get("v6_plan"),dict) else None
        v6a=d.get("v6_active") if isinstance(d.get("v6_active"),dict) else None
        s_v6=v6.get("setup") if (v6 and v6.get("status") in ("SIGNAL_BUY","SIGNAL_SELL") and isinstance(v6.get("setup"),dict)) else None
        from zeus_plan_view import view_plan,chart_lines,zone_text,mc_fill_text,order_style
        view=view_plan('XAUUSD',d)
        ov=view['ticket']
        v6a=ov if ov and view['tracked'] else None
        s_v6=ov if ov and not v6a else None
        if v6a:
            badge='SWING · MÔ PHỎNG' if v6a.get('state')=='SWING_HOLD' else f"{v6a.get('side','')} · {'CHỜ ENTRY' if v6a.get('state')=='PENDING' else 'CHẠM ENTRY'}"
            bcol=teal if v6a.get('side')=='BUY' else red
        elif s_v6:
            badge=f"{s_v6['side']} · ỨNG VIÊN"
            bcol=teal if s_v6['side']=='BUY' else red
        elif v6 and v6.get('status')=='BLOCKED':
            badge='BLOCKED'
            bcol=red
        else:
            badge='WAIT'
            bcol=gold
        ft(.95,.940,badge,ha='right',fontsize=22,color=bcol,weight='bold')
        ft(.95,.905,_fmt(d['price'])+' USD/oz',ha='right',fontsize=16)
        ft(.95,.880,'Gate thực thi: '+str(d.get('action_gate','WAIT')),ha='right',fontsize=11,color=mut)
        direction={'LOWER':'THIÊN GIẢM','UPPER':'THIÊN TĂNG','NEUTRAL':'TRUNG TÍNH'}[p['side']]
        if a.get('scenario_type')=='MEAN_REVERSION_RANGE':direction='HỒI BIÊN VỀ OB'
        if s_v6:direction=f"v6.0 {'MUA' if s_v6['side']=='BUY' else 'BÁN'} · {v6.get('regime','')}"
        flag=' · GUARD KHÓA HƯỚNG' if (p['blocked'] and not s_v6) else ''
        extra_v6=f" · ER {v6['wavelet_er']:.2f} · VR₂ {v6['vr2']:.2f}" if (v6 and 'wavelet_er' in v6) else ''
        ft(.05,.840,f"{direction}{flag}  |  R_K {d['r_k']:.4f} · W₂ Z {_fmt(d.get('w2_z'))} · VR {_fmt(d.get('vr_t'))}{extra_v6} · HTF {a.get('htf_zone','—')}",fontsize=11.5,color=bcol if (s_v6 or v6a) else (red if p['side']=='LOWER' else teal if p['side']=='UPPER' else gold),weight='bold')
        ax=fig.add_axes([.065,.445,.586,.342]);ax.set_title('01 / NẾN M15 THỰC TẾ & MỐC QUAN SÁT',loc='left',fontsize=13,weight='bold')
        for left,right,name,c in ((at,ae,'A · Á','#2563AD'),(ae,ny,'M · Âu / London',gold),(ny,24,'D · Mỹ',teal)):
            ax.axvspan(left,right,alpha=.07,color=c)
            ax.text((left+right)/2,.97,name,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9,color=c)
        if lon>=tl['view_start']:
            ax.axvline(lon,color=gold,ls=':',lw=1)
        ax.axvline(ny,color=teal,ls=':',lw=1)
        actual=f.loc[(f.index>day+timedelta(hours=tl['view_start'])) & (f.index<=pd.Timestamp(d['closed_at']))]
        x=np.array([hv(t) for t in actual.index])
        col=np.where(actual.close>=actual.open,teal,red)
        ax.vlines(x,actual.low,actual.high,color=col,lw=.9,zorder=3)
        ax.vlines(x,actual.open,actual.close,color=col,lw=3.6,zorder=4)
        ax.axvline(t0,color=ink,lw=1,ls=':')
        ax.scatter(t0,d['price'],s=28,color=ink,zorder=6)
        ax.text(t0,.86,' T₀',transform=ax.get_xaxis_transform(),fontsize=9,color=ink)
        for k,c,ls in [('daily_open','#2458BB','--'),('fv_q','#7C3AED',':'),('asia_eq',gold,':')]:
            if a.get(k) is not None:ax.axhline(a[k],color=c,ls=ls,lw=1.4)
        m=actual.loc[(actual.index>p['times'][1])&(actual.index<=p['times'][3])]
        if not m.empty and p['complete']:
            for series,tag,dy in [(m.high,'Đỉnh M',12),(m.low,'Đáy M',-16)]:
                stamp=series.idxmax() if dy>0 else series.idxmin()
                y=series.loc[stamp]
                ax.annotate(f'{tag} {_fmt(y)}',(hv(stamp),y),xytext=(6,dy),ha='left' if hv(stamp)<21 else 'right',textcoords='offset points',fontsize=8,color=ink,bbox=dict(fc='white',alpha=.88,ec='none',pad=1))
        zone=a.get("retest_zone")
        if zone:
            low,high=zone
            mid=a['retest_mid']
            color={'BULLISH_CONTEXT':teal,'BEARISH_CONTEXT':red}.get(a.get('bias'),mut)
            ax.fill_between([t0,24],low,high,color=color,alpha=.17)
            ax.hlines(zone,t0,24,ls=':',color=color,lw=1)
            if t0<22.75 and view["kind"]!="WATCH":
                ax.annotate('OB hội tụ' if p['complete'] else 'OB tạm',(23.9,high),xytext=(0,5),ha='right',textcoords='offset points',fontsize=9,weight='bold',color=color)
            if a.get('scenario_type') in ('CONTINUATION_PULLBACK','MEAN_REVERSION_RANGE'):
                dest=a.get('target_d')
                touch=t0+(24-t0)*(.42 if dest is not None else .78)
                style=dict(arrowstyle='-|>',ls='--',color=color,lw=2,mutation_scale=15)
                ax.annotate('',xy=(touch,mid),xytext=(t0,d['price']),arrowprops=style)
                if dest is not None:
                    endx=t0+(24-t0)*.94
                    ax.update_datalim([(endx,dest)])
                    ax.annotate('',xy=(endx,dest),xytext=(touch,mid),arrowprops=style)
                    ax.annotate(f'Đích D  {_fmt(dest)}',(endx,dest),xytext=(-4,0),ha='right',va='center',textcoords='offset points',fontsize=9,weight='bold',color=color)
        if ov and all(ov.get(k) is not None for k in ('entry','sl','tp1','tp2')):
            ez=ov.get('entry_zone')
            if isinstance(ez,(list,tuple)) and len(ez)==2:
                ax.fill_between([t0,24],float(ez[0]),float(ez[1]),color='#2563EB',alpha=.12,zorder=2)
            lvls=[(float(ov['entry']),f"ENTRY {_fmt(ov['entry'])} ({ov.get('zone_tag','v6')})",'#B45309','-'),
                  (float(ov['sl']),f"SL* {_fmt(ov['sl'])}",red,'--'),
                  (float(ov['tp1']),f"TP1 {_fmt(ov['tp1'])}",'#0284C7','--'),
                  (float(ov['tp2']),f"TP2 {_fmt(ov['tp2'])}",teal,'--')]
            for val,_,_,_ in lvls:ax.update_datalim([(t0,val),(24.0,val)])
            vals_y=[v for v,_,_,_ in lvls]+[float(actual.high.max()) if not actual.empty else d['price'],float(actual.low.min()) if not actual.empty else d['price']]
            gap=max((max(vals_y)-min(vals_y))*.068,.6)
            last_y=None
            x_tag=max(tl['view_start']+.35,t0-(24-tl['view_start'])*.02)
            for val,lbl,col_l,ls_l in sorted(lvls,key=lambda item:item[0]):
                ax.hlines(val,t0,24,colors=col_l,linestyles=ls_l,linewidth=1.5,zorder=5)
                y_pos=val if last_y is None else max(val,last_y+gap)
                last_y=y_pos
                ax.annotate(lbl,(t0,val),xytext=(x_tag,y_pos),textcoords='data',ha='right' if t0>tl['view_start']+4 else 'left',va='center',fontsize=7.8,weight='bold',color=col_l,bbox=dict(fc='white',ec=col_l,alpha=.92,boxstyle='round,pad=.16'),arrowprops=dict(arrowstyle='-',color=col_l,lw=.6) if abs(y_pos-val)>1e-4 else None,zorder=8)
        if view["kind"]=="WATCH":
            for label,val,col_l in view["levels"]:
                ax.update_datalim([(t0,val),(24.,val)])
                ax.hlines(val,t0,24,colors=col_l,linestyles="--",linewidth=1.6,zorder=5)
                ax.annotate(f"{label}{_fmt(val)}",(23.9,val),ha="right",va="bottom",fontsize=8,color=col_l,
                            bbox=dict(fc="white",ec="none",alpha=.9,pad=1),zorder=8)
        ax.margins(y=.19)
        ax.set_xlim(tl['view_start']-.1,24.1);ticks=np.arange(math.ceil(tl['view_start']/2)*2,25,2)
        ax.set_xticks(ticks,[f'{h:02d}:00' for h in ticks]);ax.grid(alpha=.3);ax.tick_params(colors=mut,labelsize=9)
        for sp in ax.spines.values():sp.set_color('#D9E1E8')
        ft(.065,.413,"Daily Open "+_fmt(a.get("daily_open")),fontsize=10,color='#2458BB')
        ft(.214,.413,"FV_q "+_fmt(a.get("fv_q")),fontsize=10,color='#7C3AED')
        ft(.336,.413,"Á EQ "+_fmt(eq),fontsize=10,color=gold)
        ft(.45,.413,"Nét đứt · kịch bản, giờ chỉ minh họa",fontsize=9,color=mut)
        den=fig.add_axes([.718,.445,.228,.342]);den.set_title('02 / MC ĐẾN 24:00 VN',loc='left',fontsize=12,weight='bold')
        draw_density(den,d,r,(gold,teal,red,purp,mut,ink))
        ev=p['event'];event=f"{ev['event']}" + (f" · {ev['time']} · {_fmt(ev['level'])}" if ev['time'] else "")
        v6_tag=f"  |  v6.0: {v6['regime']}" if v6 else ""
        ft(.055,.395,f"TRẠNG THÁI CẤU TRÚC: {event}{v6_tag}    |    Guard: {p['guard']}",fontsize=11,weight='bold',color=bcol if (s_v6 or v6a) else gold)
        ft(.95,.395,'Mẫu lịch sử: '+str(p['num_days'])+' ngày đầy đủ',ha='right',fontsize=10,color=mut)
        # All levels conditional. Explicit market phase priority is not execution approval.
        if p['complete']:
            primary=f"Ưu tiên quan sát SSL {_fmt(lo)}" if p['side']=='LOWER' else f"Ưu tiên quan sát BSL {_fmt(hi)}" if p['side']=='UPPER' else "Chờ giá chạm một trong hai biên Á"
            if p['blocked'] and not s_v6:primary+=" · không đuổi/không mở lệnh"
            if p['pulse']:primary="W₂ báo nén/mở rộng · chờ phá vỡ xác nhận"
            eu_lines=[primary,f"1 ↓ 2 đóng ngoài SSL + retest giữ dưới → {_fmt(p['down'])} (PDL)",
              f"2 ↑ Sweep SSL, reclaim + MSS tăng → EQ {_fmt(eq)}",
              f"BSL sweep + MSS giảm → EQ {_fmt(eq)}; phá BSL → PDH {_fmt(p['up'])}"]
            if p["side"]=="UPPER":
                eu_lines=[primary,f"1 ↑ 2 đóng ngoài BSL + retest giữ trên → {_fmt(p['up'])} (PDH)",
                  f"2 ↓ Sweep BSL, reclaim + MSS giảm → EQ {_fmt(eq)}",
                  f"SSL sweep + MSS tăng → EQ {_fmt(eq)}; phá SSL → PDL {_fmt(p['down'])}"]
            us_lines=[f"Âu giữ dưới SSL → quan sát PDL {_fmt(p['down'])}; hủy nếu reclaim SSL.",
              f"Âu reclaim EQ {_fmt(eq)} + giữ trên → quan sát BSL {_fmt(hi)}.",
              f"Âu giữ trên BSL → PDH {_fmt(p['up'])}; hủy nếu mất BSL.",
              "Mỹ chỉ kích hoạt sau nến đóng/retest." if ov else "Mỹ chỉ kích hoạt sau nến đóng/retest. Gate vẫn WAIT."]
            if p['eu_now'] is not None:
                state_label={'BELOW':'dưới SSL','ABOVE':'trên BSL','INSIDE':'trong biên Á'}[p['eu_now']]
                us_lines[-1]=f"Âu đã đóng {state_label}; Mỹ quản trị theo v6.0." if ov else f"Âu đã đóng {state_label}; Mỹ vẫn cần retest. WAIT."
        else:
            eu_lines=["Biên Á chưa chốt (hiển thị biên Á tạm tính)." if not ov else f"Biên Á tạm tính {_fmt(lo)}–{_fmt(hi)} · áp dụng bộ lọc v6.0.",
              f"BSL/SSL 24h: {_fmt(v6['pool_hi'])} / {_fmt(v6['pool_lo'])}" if v6 else "Không coi biên tạm là sweep hoặc MSS hợp lệ.",
              f"Canh BUY > {_fmt(v6.get('watch_buy_above'))} | SELL < {_fmt(v6.get('watch_sell_below'))}" if (v6 and 'watch_buy_above' in v6) else "Chờ chốt range; chưa lập mốc điều kiện.",
              "Theo dõi Sweep + MSB hoặc Expansion ER ≥ 0.35." if v6 else "WAIT."]
            us_lines=["Chuẩn bị cấu trúc cho phiên Âu & Mỹ.",
              "Yêu cầu nến đóng M15+H1 đồng pha hoặc Sweep+MSB.",
              "Không DCA, giữ duy nhất 1 mốc SL* tham chiếu.",
              "Quản lý mô phỏng: TP1 40%→BE, TP2 Swing / Bounce."]
        if ov and all(ov.get(k) is not None for k in ('entry','sl','tp1','tp2')):
            st_lbl=ov.get('state','SETUP') if view['tracked'] else 'ỨNG VIÊN'
            z=zone_text(ov)
            eu_lines[0]=f"{ov['side']} {order_style(ov)} [{st_lbl}] · Entry {_fmt(ov['entry'])}"+(f" · vùng {z}" if z else '')
            fill=mc_fill_text(ov) if st_lbl in ('ỨNG VIÊN','PENDING') else None
            if fill:eu_lines[2]=fill
            if st_lbl in ('ỨNG VIÊN','PENDING'):eu_lines[3]='Hủy nếu chạm SL trước Entry; chưa khớp broker.'
            eu_lines[1]=f"SL* {_fmt(ov['sl'])} · R:R tới TP2 1:{ov.get('rr_net',0):.2f}"
            us_lines[0]=f"TP1 {_fmt(ov['tp1'])} (chốt 40% → dời SL về BE+0.1R)"
            us_lines[1]=f"TP2 {_fmt(ov['tp2'])} (Cổng Swing Hold ER≥0.38 hoặc Bounce thoát)"
        elif view["kind"]=="WATCH":
            eu_lines=chart_lines(view)
        elif a.get("scenario_type")=="MEAN_REVERSION_RANGE":
            eu_lines[0]="Kịch bản chính dừng tại OB. Các điều kiện đánh giá lại"
            us_lines[0]="Chưa chiếu tiếp đến D. Đánh giá lại khi có nến mới."
        box(.055,.18,.43,.17,"03 / PLAN ĐIỀU KIỆN" if view["kind"]=="WATCH" else f"03 / ÂU · London {int(lon):02d}:00 – NY {int(ny):02d}:00",eu_lines,red if (ov and ov.get('side')=='SELL') or (not ov and p['side']=='LOWER') else teal)
        box(.515,.18,.43,.17,f"04 / MỸ · New York {int(ny):02d}:00 – 24:00",us_lines,teal)
        sum_txt=a.get('plan_summary','WAIT')
        if ov:
            sum_txt=f"M15 · {ov['side']} [{ov.get('state','SIGNAL') if view['tracked'] else 'ỨNG VIÊN'}] · Các mức trên biểu đồ là tham chiếu mô phỏng, không phải lệnh broker."
        ft(.055,.13,'KỊCH BẢN NGHIÊN CỨU    /    '+sum_txt,fontsize=11,weight='bold',color=ink)
        ft(.055,.091,'Đối chiếu Âu  ·  '+_count_text(p['eu_counts'])+'     |     Mỹ sau Âu trong biên  ·  '+_count_text(p['us_counts']['INSIDE']),fontsize=10,color=mut)
        foot_note=('Mô hình v6.0 · WKB heuristic, không phải xác suất tránh SL. Không xác nhận khớp broker; dữ liệu Twelve Data.'
                   if (v6 or ov) else 'OU p từ hồi quy 48 nến H1, chỉ dùng chọn kịch bản. Đích D là mốc mô hình. Mật độ từ 60.000 quỹ đạo đến 24:00 VN. WAIT · Chưa xác nhận lệnh.')
        ft(.055,.049,foot_note,fontsize=10,color=mut)
        fig.savefig(outfile,dpi=100,facecolor='white')
    finally:plt.close(fig)
