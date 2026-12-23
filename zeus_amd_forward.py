"""Prospective AMD research image; no trade signal, alerts or network calls."""
import math
import os
import tempfile
from datetime import datetime
from numbers import Real
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
VN = ZoneInfo('Asia/Ho_Chi_Minh')
CHECKPOINTS = (4, 16, 96)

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
    inside=lo<p<hi; dt=.25
    def sim(size,m,s,seed):
        rng=np.random.default_rng(seed); x=np.zeros(size); first=np.zeros(size,dtype=np.int8)
        quant=[(p,p,p)];hits=[]; m,s=m/p,s/p
        l,h=math.log(lo/p),math.log(hi/p)
        for step in range(1,97):
            j=rng.poisson(.13*dt/24,size=size)
            z=rng.standard_t(4.5,size=size)*math.sqrt((4.5-2)/4.5)
            x+=(m-.5*s*s)*dt+s*math.sqrt(dt)*z+s*np.sqrt(j)*rng.standard_normal(size)
            if inside:
                first[(first==0)&(x<=l)]=-1
                first[(first==0)&(x>=h)]=1
            if step<=16 or step in CHECKPOINTS:
                quant.append(tuple(np.quantile(p*np.exp(np.clip(x,-50,50)),[.1,.5,.9])))
            if step in CHECKPOINTS:
                hits.append(tuple(np.bincount(first+1,minlength=3)*100/size) if inside else None)
        return np.asarray(quant),hits
    mu,sigma=d['mu_1h'],d['sigma_1h']
    b,bh=sim(n,mu,sigma,430023); q,qh=sim(ns,.7*mu,1.15*sigma,430024)
    return dict(base=b,stress=q,base_hits=bh,stress_hits=qh,starting_inside=inside,n=n,ns=ns)

def draw(d,outfile,result=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=forecast(d) if result is None else result
    a=d['amd_plan']; p=d['price']; lo=a['asia_low']; hi=a['asia_high']
    closed=datetime.fromisoformat(d['closed_at']).astimezone(VN); b,q=r['base'],r['stress']
    bg,panel,ink,mut='#0c1421','#111e2e','#ecf3f9','#a7b9ce'
    gold,teal,red,purp='#e8bd77','#78e1cf','#f09b90','#bcabd8'
    fig=plt.figure(figsize=(16,11),dpi=100,facecolor=bg)
    def ft(x,y,t,**kw): fig.text(x,y,t,color=kw.pop('color',ink),**kw)
    def fmt(x): return f'{x:,.2f}' if _number(x) else 'N/A'
    def panel_at(rect,title):
        ax=fig.add_axes(rect,facecolor=panel)
        for spine in ax.spines.values(): spine.set_color('#28394d')
        ax.set_title(title,color=ink,loc='left',fontsize=13,pad=10,weight='bold')
        return ax
    try:
        ft(.05,.958,'Z E U S   /   Q U A N T   D E S K',color=gold,fontsize=12,weight='bold')
        ft(.05,.914,'XAU/USD   |   Bản đồ Swing AMD',fontsize=29,weight='bold')
        ft(.05,.88,f'Twelve Data · M15 đóng {closed:%H:%M %d/%m/%Y} VN · Không phải OANDA',fontsize=13,color=mut)
        ft(.95,.94,'WAIT',fontsize=22,color=gold,weight='bold',ha='right')
        ft(.95,.906,f'{fmt(p)} USD/oz',fontsize=17,ha='right')
        asia='BIÊN Á ĐÃ CHỐT' if a.get('asia_complete') is True else 'BIÊN Á TẠM'
        ft(.05,.836,f"Pha {a.get('amd_phase','—')}  ·  {asia}  ·  R_K {fmt(d.get('r_k'))}  ·  Z(vW₂) {fmt(d.get('w2_z'))}  ·  VRₜ {fmt(d.get('vr_t'))}  ·  10D {a.get('htf_zone','N/A')} {fmt(a.get('htf_pos_pct'))}%",color=teal,fontsize=12,weight='bold')
        x=panel_at([.054,.413,.33,.377],'01  /  MỐC CÙNG NGUỒN'); x.set_xticks([]);x.set_yticks([])
        x.set_xlim(0,1);x.set_ylim(0,1)
        levels=[('PDH',a.get('pdh'),mut),('Biên Á trên',hi,teal),('EQ Á',a.get('asia_eq'),teal),('Open nghiên cứu',a.get('daily_open'),gold),('Nến đóng',p,ink),('Biên Á dưới',lo,teal),('PDL',a.get('pdl'),mut)]
        for i,(name,val,c) in enumerate(levels):
            row=.9-i*.126;x.hlines(row-.05,.035,.965,color='#28394d')
            x.text(.04,row,name,color=c,fontsize=12,va='center')
            x.text(.96,row,fmt(val),color=c,fontsize=12,ha='right',va='center')
        y=panel_at([.445,.413,.503,.377],'02  /  PHÂN VỊ GIÁ CUỐI KỲ (0–4H)');t=np.arange(17)*.25
        y.fill_between(t,b[:17,0],b[:17,2],color=teal,alpha=.22,label='Cơ sở Q10–Q90')
        y.plot(t,b[:17,1],color=teal,lw=2.1,label='Cơ sở Q50');y.plot(t,q[:17,1],color=purp,lw=1.8,ls='--',label='Stress Q50')
        for val,c in ((lo,red),(hi,teal)):y.axhline(val,color=c,ls=':',alpha=.7,lw=1.2)
        y.scatter([0],[p],color=ink,s=25,zorder=6);y.set_xlim(-.04,4.05);y.set_xticks([0,1,2,3,4],['T0','+1h','+2h','+3h','+4h'])
        y.tick_params(colors=mut,labelsize=10);y.grid(alpha=.23,color='#43546a');y.legend(loc='best',frameon=False,labelcolor=mut,fontsize=9)
        ft(.054,.375,'03  /  BIÊN Á CHẠM TRƯỚC',fontsize=13,weight='bold')
        ft(.948,.375,('Dưới trước / chưa chạm / trên trước' if r['starting_inside'] else 'T0 đã ở biên/ngoài biên; không chấm chạm đầu tiên'),fontsize=10,color=mut,ha='right')
        ft(.054,.340,'KỲ',color=mut,fontsize=10);ft(.205,.340,f"CƠ SỞ · {r['n']:,}",color=teal,fontsize=10,weight='bold')
        ft(.445,.340,f"STRESS · {r['ns']:,}",color=purp,fontsize=10,weight='bold');ft(.695,.340,'Q50 CƠ SỞ / STRESS',color=mut,fontsize=10)
        def pct(vals):return ' / '.join(f'{v:.2f}%' for v in vals) if vals is not None else 'N/A'
        for i,(h,k) in enumerate(((1,4),(4,16),(24,17))):
            yp=.311-.027*i;ft(.054,yp,f'{h}h',fontsize=11,weight='bold')
            ft(.205,yp,pct(r['base_hits'][i]),fontsize=10);ft(.445,yp,pct(r['stress_hits'][i]),fontsize=10)
            ft(.695,yp,f'{fmt(b[k,1])} / {fmt(q[k,1])}',fontsize=10)
        ft(.054,.216,'04  /  SAU KHI CHỐT BIÊN: XÁC NHẬN RỒI MỚI ĐỔI KỊCH BẢN',fontsize=13,weight='bold')
        ft(.054,.181,'THOÁT BIÊN',color=red,weight='bold',fontsize=11)
        ft(.054,.151,'Đóng ngoài biên + retest giữ phía phá.\nPDL/PDH là mốc quan sát, không phải TP.',fontsize=10,linespacing=1.5,va='top')
        ft(.361,.181,'QUÉT & QUAY LẠI',color=teal,weight='bold',fontsize=11)
        ft(.361,.151,'Xuyên biên rồi đóng lại trong hộp.\nChờ EQ/Open và cấu trúc xác nhận.',fontsize=10,linespacing=1.5,va='top')
        ft(.667,.181,'CHƯA XÁC NHẬN',color=gold,weight='bold',fontsize=11)
        ft(.667,.151,'Còn trong hộp hoặc biên chưa chốt:\ntiếp tục WAIT, không suy diễn Judas.',fontsize=10,linespacing=1.5,va='top')
        ft(.054,.068,'Biên cố định tại T0; bước 15 phút, không thấy chạm nội nến. Chỉ là mô phỏng, không phải xác suất khớp/thắng.',fontsize=9,color=mut)
        ft(.054,.043,'Student-t ν=4,5 + Poisson 0,13/ngày; drift cố định, không mô hình hóa giờ nghỉ; ngoại suy 24h dễ sai lệch.',fontsize=9,color=mut)
        fig.savefig(outfile,format='png',dpi=100,facecolor=bg)
    finally:
        plt.close(fig)

def render_forward(d,path):
    if not eligible(d):return False
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(suffix='.png',dir=p.parent);os.close(fd)
    try:
        draw(d,tmp);os.replace(tmp,p);return True
    finally:
        Path(tmp).unlink(missing_ok=True)
