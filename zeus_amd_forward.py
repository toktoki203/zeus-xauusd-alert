"""Prospective AMD research image; no trade signal, alerts or network calls."""
import math
import os
import tempfile
from datetime import datetime, timedelta
from numbers import Real
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
VN = ZoneInfo('Asia/Ho_Chi_Minh')
CHECKPOINTS = (4, 16, 96)
# Mutually exclusive path states at a fixed horizon, not a fit to observed prices.
BRANCHES = (
    ("SSL → hồi EQ", "lower_reclaim", "#0E8175"),
    ("SSL → chưa hồi EQ", "lower_no_eq", "#C43845"),
    ("BSL → hồi EQ", "upper_reclaim", "#A16B1C"),
    ("BSL → chưa hồi EQ", "upper_no_eq", "#2563AD"),
    ("Chưa phá biên", "inside", "#7663A2"),
)

def branch_paths(paths, lo, hi, *, representatives=True):
    """Close-step crossings. P(EQ after first crossing), not wick sweep or order fill.
    Each plotted path is an unmodified member of its own conditional sample.
    T0 outside/equal is treated as an already reached boundary (time zero).
    """
    if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] < 1 or not 0 < lo < hi:
        raise ValueError("invalid branch paths")
    if not np.isfinite(paths).all():
        raise ValueError("nonfinite simulated price")
    n, horizon = paths.shape
    eq = (lo + hi) / 2
    down, up = paths <= lo, paths >= hi
    d = np.where(down.any(axis=1), down.argmax(axis=1), horizon)
    u = np.where(up.any(axis=1), up.argmax(axis=1), horizon)
    first = np.minimum(d,u)
    after = np.arange(horizon)[None,:] > first[:,None]
    recross = ((d<u)[:,None] & (paths>=eq) | (u<d)[:,None] & (paths<=eq)) & after
    regain = np.where(recross.any(axis=1), recross.argmax(axis=1), horizon)
    masks = ((d<u)&(regain<horizon), (d<u)&(regain==horizon),
             (u<d)&(regain<horizon), (u<d)&(regain==horizon),
             (d==horizon)&(u==horizon))
    rows = {}
    for (_, key,_), mask in zip(BRANCHES,masks):
        idx = np.flatnonzero(mask)
        item = {"count":len(idx),"pct":len(idx)*100/n}
        if len(idx) and representatives:
            subset=paths[idx]
            # nearest actual path to conditional median trajectory, with
            # robust scaling and timing penalty so the example is not cherry-picked.
            q10,med,q90=np.quantile(subset,[.1,.5,.9],axis=0)
            scale=np.maximum(q90-q10,(hi-lo)*.04)
            loss=np.mean(((subset-med)/scale)**2,axis=1)
            for events in (first,regain):
                e=events[idx]
                if np.any(e<horizon):
                    loss+=.2*((e-np.median(e))/max(horizon-1,1))**2
            chosen=idx[int(np.argmin(loss))]
            item.update(path=paths[chosen].copy(),first=int(first[chosen]),reclaim=int(regain[chosen]),
                        terminal_q50=float(med[-1]),path_index=int(chosen))
        rows[key]=item
    assert sum(x["count"] for x in rows.values())==n
    return rows

def selected_branches(rows):
    """Top three base groups plus strongest opposite-liquidity branch, if absent."""
    ordered=sorted(BRANCHES,key=lambda row:rows[row[1]]['pct'],reverse=True)
    visible=[row for row in ordered[:3] if rows[row[1]]['count']]
    for polarity in ('lower_','upper_'):
        if not any(row[1].startswith(polarity) for row in visible):
            extra=next((row for row in ordered if row[1].startswith(polarity) and rows[row[1]]['count']),None)
            if extra: visible.append(extra)
    return visible

def remaining_steps(d):
    closed=datetime.fromisoformat(d['closed_at']).astimezone(VN)
    return max(0,min(96,int((24-closed.hour-closed.minute/60-closed.second/3600)*4+1e-8)))


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)

def eligible(d):
    a = d.get('amd_plan')
    if (d.get('symbol'),d.get('source'),d.get('data_mode'),d.get('action_gate')) != ('XAUUSD','Twelve Data XAU/USD','ALTERNATE','WAIT') or d.get('stale') is not False or not isinstance(a,dict):
        return False
    try:
        closed=datetime.fromisoformat(d['closed_at'])
        p,mu,sig,age=(d[k] for k in ('price','mu_1h','sigma_1h','age_minutes'))
        lo,hi=a['asia_low'],a['asia_high']
        return closed.utcoffset() is not None and all(_number(x) for x in (p,mu,sig,age,lo,hi)) and p>0 and sig>0 and 0<lo<hi and 0<=age<=20
    except (ValueError,KeyError,TypeError):
        return False

def forecast(d, *, n=60000, ns=30000):
    if not eligible(d):
        raise ValueError('Unverified, stale, or missing Asia range')
    p=d['price']; a=d['amd_plan']; lo,hi=a['asia_low'],a['asia_high']
    inside=lo<p<hi; dt=.25; day_steps=remaining_steps(d)
    def sim(size,m,s,seed):
        rng=np.random.default_rng(seed); x=np.zeros(size); first=np.zeros(size,dtype=np.int8)
        quant=[(p,p,p)];hits=[]; m,s=m/p,s/p
        day_paths=np.empty((size,day_steps+1)); day_paths[:,0]=p
        l,h=math.log(lo/p),math.log(hi/p)
        for step in range(1,97):
            j=rng.poisson(.13*dt/24,size=size)
            z=rng.standard_t(4.5,size=size)*math.sqrt((4.5-2)/4.5)
            x+=(m-.5*s*s)*dt+s*math.sqrt(dt)*z+s*np.sqrt(j)*rng.standard_normal(size)
            if inside:
                first[(first==0)&(x<=l)]=-1
                first[(first==0)&(x>=h)]=1
            px=p*np.exp(np.clip(x,-50,50))
            if step<=day_steps: day_paths[:,step]=px
            quant.append(tuple(np.quantile(px,[.1,.5,.9])))
            if step in CHECKPOINTS:
                hits.append(tuple(np.bincount(first+1,minlength=3)*100/size) if inside else None)
        return np.asarray(quant),hits,branch_paths(day_paths,lo,hi,representatives=(seed==430023)),day_paths[:,-1].copy()
    mu,sigma=d['mu_1h'],d['sigma_1h']
    b,bh,bb,bt=sim(n,mu,sigma,430023); q,qh,sb,st=sim(ns,.7*mu,1.15*sigma,430024)
    return dict(base=b,stress=q,base_hits=bh,stress_hits=qh,starting_inside=inside,n=n,ns=ns,branches=bb,stress_branches=sb,day_steps=day_steps,day_terminal=bt,stress_day_terminal=st)

def day_timeline(d):
    closed=datetime.fromisoformat(d['closed_at'])
    if closed.utcoffset() is None: raise ValueError('T0 must have a timezone')
    closed=closed.astimezone(VN)
    day=closed.replace(hour=0,minute=0,second=0,microsecond=0)
    ny=closed.astimezone(ZoneInfo('America/New_York'))
    anchor=ny.replace(hour=17,minute=0,second=0,microsecond=0)
    if ny<=anchor: anchor-=timedelta(days=1)
    shift=int(4<=day.month<=10); start=max(day,anchor.astimezone(VN))
    def hour(t): return (t-day).total_seconds()/3600
    points={}
    for row in (d.get('motion') or {}).get('bars',[]):
        try:
            t=datetime.fromisoformat(row['t']); c=row['c']
            if t.utcoffset() is None or not _number(c) or c<=0: continue
            t=t.astimezone(VN)
            if start<t<=closed:
                if t in points and points[t]!=c: raise RuntimeError('Duplicate candle mismatch')
                points[t]=c
        except (TypeError,KeyError,ValueError): continue
    if closed not in points or not math.isclose(points[closed],d['price'],rel_tol=0,abs_tol=1e-6):
        raise ValueError('No matching verified price at T0')
    actual=[]
    for t,c in sorted(points.items()):
        x=hour(t)
        if actual and x-actual[-1][0]>.25+1e-8: actual.append(((x+actual[-1][0])/2,np.nan))
        actual.append((x,c))
    return dict(day=day,t0=hour(closed),actual=np.asarray(actual),
                view_start=min(hour(start),6-shift),windows=(6-shift,14-shift,16-shift,24-shift))

def draw_day_chart(ax,d,r,timeline,colors):
    gold,teal,red,purp,mut,ink=colors
    a=d['amd_plan']; b,q=r['base'],r['stress']
    x0=timeline['t0']; xs,ys=timeline['actual'].T
    ends=timeline['windows']
    for left,right,name,c in zip(ends,ends[1:],('A · Á','M · Judas (khung giờ)','D · Phân phối (khung giờ)'),('#2563AD',gold,teal)):
        ax.axvspan(left,right,color=c,alpha=.075,lw=0)
        ax.text((left+right)*.5,.94,name,color=c,fontsize=9,ha='center',va='top',transform=ax.get_xaxis_transform())
    for key,c in (('pdh',mut),('pdl',mut),('asia_high',teal),('asia_low',red),('asia_eq',mut),('daily_open',gold),('reversal_pivot',purp)):
        z=a.get(key)
        if _number(z):
            ax.axhline(z,color=c,ls=':',lw=.85,alpha=.65)
            names={'pdh':'PDH','pdl':'PDL','asia_high':'Asia H','asia_low':'Asia L'}
            if key in names:
                ax.annotate(names[key],(timeline['view_start']+.1,z),xytext=(1,2),textcoords='offset points',
                            fontsize=8,color=c,va='bottom',bbox=dict(fc='white',ec='none',alpha=.72,pad=1))
    ax.plot(xs,ys,color=ink,lw=2.2,label='M15 đã đóng',zorder=5)
    ax.axvline(x0,color=ink,lw=1.05,alpha=.7,zorder=3)
    ax.text(x0,.70,' T0',color=ink,fontsize=11,va='top',transform=ax.get_xaxis_transform(),zorder=7)
    ax.scatter([x0],[ys[-1]],color=ink,s=27,zorder=7)
    steps=r['day_steps']
    if steps>0:
        fut=x0+np.arange(steps+1)*.25
        ax.fill_between(fut,b[:steps+1,0],b[:steps+1,2],color=teal,alpha=.09,label='Cơ sở Q10–Q90')
        ax.plot(fut,b[:steps+1,1],color=mut,lw=.9,ls=':',alpha=.5,label='Q50 tham chiếu')
        end_labels=[]
        for rank,(_,key,c) in enumerate(selected_branches(r['branches']),1):
            row=r['branches'][key]
            if not row['count']: continue
            path=row['path']
            ax.plot(fut,path,color=c,lw=2.0,ls='--',zorder=4,label=f'{rank} · {row["pct"]:.1f}%')
            for event,marker in ((row['first'],'o'),(row['reclaim'],'D')):
                if 0<event<len(path):
                    ax.scatter(fut[event],path[event],s=29,marker=marker,edgecolor=c,facecolor='#FFFFFF',zorder=6)
            end_labels.append((float(path[-1]),rank,c))
        # Stagger right labels via bounded vertical spacing to keep endpoints legible.
        spacing=max((float(np.nanmax(b[:steps+1,2]))-float(np.nanmin(b[:steps+1,0])))*.075,1.)
        last=None
        for val,rank,c in sorted(end_labels):
            y=val if last is None else max(val,last+spacing);last=y
            ax.annotate(str(rank),(fut[-1],val),xytext=(24.24,y),textcoords='data',ha='left',va='center',color=c,weight='bold',fontsize=10,annotation_clip=False,
                        arrowprops=dict(arrowstyle='-',color=c,lw=.65),bbox=dict(boxstyle='round,pad=.2',fc='#FFFFFF',ec=c,alpha=.96))
    start=timeline['view_start']; ticks=np.arange(math.ceil(start/2)*2,25,2)
    ax.set_xlim(start-.1,24.1)
    ax.set_xticks(ticks,[f'{h:02d}:00' for h in ticks]); ax.tick_params(colors=mut,labelsize=9)
    ax.grid(alpha=.6,color='#CBD5E1'); ax.margins(y=.16)
    ax.legend(loc='lower left',frameon=True,facecolor='#FFFFFF',edgecolor='none',framealpha=.92,labelcolor=mut,fontsize=8,ncol=2)

def terminal_statistics(values,p0):
    """Empirical terminal mass from EXACT same simulated paths/classification."""
    v=np.asarray(values,dtype=float)
    if v.ndim!=1 or not len(v) or not np.isfinite(v).all():raise ValueError("invalid terminal sample")
    q=np.quantile(v,[.1,.5,.9])
    return dict(q=q,below=float(np.mean(v<p0)*100),above=float(np.mean(v>p0)*100),equal=float(np.mean(v==p0)*100))

def draw_density(ax,d,r,colors):
    from scipy.stats import gaussian_kde
    gold,teal,red,purp,mut,ink=colors
    p0=d['price'];v=r['day_terminal'];stats=terminal_statistics(v,p0)
    q10,q50,q90=stats['q']
    if np.std(v)<=1e-10:
        ax.text(.5,.55,'Không còn bước dự báo',ha='center',va='center',color=mut,transform=ax.transAxes)
        ax.set_axis_off();return
    # The displayed KDE is a smoothed empirical density (USD/oz)^-1,
    # not a physical wavefunction; empirical mass is counted, not integrated from the plot.
    xmin=min(float(np.quantile(v,.005)),p0);xmax=max(float(np.quantile(v,.995)),p0)
    xs=np.linspace(xmin,xmax,220)
    ys=gaussian_kde(v)(xs)
    ax.fill_between(xs,0,ys,where=xs<=p0,interpolate=True,color=red,alpha=.15)
    ax.fill_between(xs,0,ys,where=xs>=p0,interpolate=True,color=teal,alpha=.15)
    ax.plot(xs,ys,color=ink,lw=1.8)
    for x,col,lstyle in [(p0,ink,'-'),(q10,mut,':'),(q50,gold,'--'),(q90,mut,':')]:
        ax.axvline(x,color=col,ls=lstyle,lw=1.15)
    ax.set_xlim(xmin,xmax);ax.set_ylim(0,float(ys.max())*1.22)
    ax.set_yticks([]);ax.tick_params(axis='x',colors=mut,labelsize=9)
    # Legend in header is more readable than labels over the curve.
    ax.text(.03,.96,f"Dưới P₀  {stats['below']:.1f}%",transform=ax.transAxes,va='top',color=red,fontsize=10,weight='bold')
    ax.text(.97,.96,f"Trên P₀  {stats['above']:.1f}%",transform=ax.transAxes,ha='right',va='top',color=teal,fontsize=10,weight='bold')
    ax.text(.03,.875,f"P₀ {p0:,.2f}",transform=ax.transAxes,va='top',color=ink,fontsize=9)
    ax.text(.97,.875,f"Q50 {q50:,.2f}",transform=ax.transAxes,ha='right',va='top',color=gold,fontsize=9,weight='bold')
    ax.text(.5,.055,f"Q10 {q10:,.1f}  ·  Q90 {q90:,.1f}",transform=ax.transAxes,ha='center',color=ink,fontsize=9,
            bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=2))
    ax.set_xlabel('Giá cuối ngày (USD/oz)',color=mut,fontsize=9)
    for sp in ('top','right','left'):ax.spines[sp].set_visible(False)

def draw(d,outfile,result=None,timeline=None):
    timeline=day_timeline(d) if timeline is None else timeline
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=forecast(d) if result is None else result
    a=d['amd_plan']; p=d['price']; lo=a['asia_low']; hi=a['asia_high']
    closed=datetime.fromisoformat(d['closed_at']).astimezone(VN); b,q=r['base'],r['stress']
    bg,panel,ink,mut='#FFFFFF','#FFFFFF','#172635','#657484'
    gold,teal,red,purp='#A16B1C','#0E8175','#C43845','#7663A2'
    fig=plt.figure(figsize=(16,11),dpi=100,facecolor=bg)
    def ft(x,y,t,**kw): fig.text(x,y,t,color=kw.pop('color',ink),**kw)
    def fmt(x): return f'{x:,.2f}' if _number(x) else 'N/A'
    def panel_at(rect,title):
        ax=fig.add_axes(rect,facecolor=panel)
        for spine in ax.spines.values(): spine.set_color('#D6DFE5')
        ax.set_title(title,color=ink,loc='left',fontsize=13,pad=10,weight='bold')
        return ax
    try:
        ft(.05,.958,'Z E U S   /   Q U A N T   D E S K',color=gold,fontsize=12,weight='bold')
        ft(.05,.914,'XAU/USD | M15 · Kế hoạch AMD cả ngày',fontsize=29,weight='bold')
        ft(.05,.88,f'Nến M15 đóng {closed:%H:%M %d/%m/%Y} VN · Bối cảnh H1 · Twelve Data (không phải OANDA)',fontsize=13,color=mut)
        ft(.95,.94,'WAIT',fontsize=22,color=gold,weight='bold',ha='right')
        ft(.95,.906,f'{fmt(p)} USD/oz',fontsize=17,ha='right')
        asia='BIÊN Á ĐÃ CHỐT' if a.get('asia_complete') is True else 'BIÊN Á TẠM'
        ft(.05,.836,f"Pha {a.get('amd_phase','—')}  ·  {asia}  ·  R_K {fmt(d.get('r_k'))}  ·  Z(vW₂) {fmt(d.get('w2_z'))}  ·  VRₜ {fmt(d.get('vr_t'))}  ·  10D {a.get('htf_zone','N/A')} {fmt(a.get('htf_pos_pct'))}%",color=teal,fontsize=12,weight='bold')
        y=panel_at([.066,.455,.555,.324],'01 / AMD · KỊCH BẢN ĐẾN 24:00 VN')
        draw_day_chart(y,d,r,timeline,(gold,teal,red,purp,mut,ink))
        den=panel_at([.704,.455,.24,.324],'02 / MẬT ĐỘ XÁC SUẤT MC')
        draw_density(den,d,r,(gold,teal,red,purp,mut,ink))
        ft(.066,.40,f"PDH {fmt(a.get('pdh'))} · Á trên {fmt(hi)} · EQ {fmt(a.get('asia_eq'))} · Open {fmt(a.get('daily_open'))} · Á dưới {fmt(lo)} · PDL {fmt(a.get('pdl'))} · Pivot {fmt(a.get('reversal_pivot'))}",fontsize=10,color=mut)
        ft(.054,.375,'03  /  PHÂN NHÓM QUỸ ĐẠO (ĐẾN 24:00)',fontsize=13,weight='bold')
        ft(.948,.375,'● phá biên đầu tiên   ♦ hồi EQ sau phá   |   Nét đứt: mẫu MC, không phải đường giá chắc chắn',fontsize=10,color=mut,ha='right')
        ft(.054,.341,'NHÁNH / ĐIỀU KIỆN',color=mut,fontsize=10)
        ft(.410,.341,f"CƠ SỞ · {r['n']:,}",color=teal,fontsize=10,weight='bold')
        ft(.590,.341,f"STRESS · {r['ns']:,}",color=purp,fontsize=10,weight='bold')
        ft(.785,.341,'Q50 CUỐI NGÀY*',color=mut,fontsize=10)
        ordered=sorted(BRANCHES,key=lambda row:r['branches'][row[1]]['pct'],reverse=True)
        for i,(name,key,c) in enumerate(ordered):
            row=r['branches'][key]; stress=r['stress_branches'][key]; yp=.312-.028*i
            ranks={k:j for j,(_,k,_) in enumerate(selected_branches(r['branches']),1)}
            tag=f'{ranks[key]} · ' if key in ranks else '    '
            ft(.054,yp,tag+name,fontsize=11,color=c,weight='bold' if i==0 else 'normal')
            ft(.410,yp,f"{row['pct']:.1f}%",fontsize=11,color=c)
            ft(.590,yp,f"{stress['pct']:.1f}%",fontsize=11)
            ft(.785,yp,fmt(row.get('terminal_q50')),fontsize=11)
        ft(.95,.835,'SL* / TP: — (WAIT)',ha='right',fontsize=10,color=mut)
        ft(.054,.157,'04  /  LUẬT CHUYỂN PHA',fontsize=12,weight='bold')
        ft(.054,.131,'Phá biên trước → hồi EQ mới xác nhận nhánh hồi theo mô hình. Không hồi EQ ≠ đã xác nhận tiếp diễn.',fontsize=10,color=mut)
        ft(.054,.11,'Nếu biên Á chưa chốt: chỉ minh họa theo biên tạm. Nếu T0 ngoài biên: tính biên đã chạm tại T0.',fontsize=10,color=mut)
        ft(.054,.087,f"ΔlogP=(μ/P₀−½(σ/P₀)²)Δt+(σ/P₀)√Δt·t₄.₅(chuẩn hóa)+J  |  μ {d['mu_1h']:+.2f} USD/giờ · σ₁ₕ {d['sigma_1h']:.2f} USD",fontsize=9,color=mut)
        ft(.054,.061,'*Q50 có điều kiện của từng nhóm; đường đại diện là một mẫu thật gần trung vị nhóm, không chỉnh tay.',fontsize=9,color=mut)
        ft(.054,.037,'Mật độ KDE từ đúng 60k mẫu; không phải sóng lượng tử vật lý hay tỷ lệ thắng. Bước 15 phút, drift cố định; chưa kiểm định OOS.',fontsize=9,color=mut)
        fig.savefig(outfile,format='png',dpi=100,facecolor=bg)
    finally:
        plt.close(fig)

def render_forward(d,path,*,f=None):
    if not eligible(d):return False
    try: timeline=day_timeline(d)
    except (TypeError,KeyError,ValueError,RuntimeError): return False
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(suffix='.png',dir=p.parent);os.close(fd)
    try:
        if f is not None:
            from zeus_session_plan import draw_session_card
            draw_session_card(d,f,tmp)
        else:
            draw(d,tmp,timeline=timeline)
        os.replace(tmp,p);return True
    finally:
        Path(tmp).unlink(missing_ok=True)

