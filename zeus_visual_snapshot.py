"""Additional research cards. Consume the engine snapshot, never simulate a second price series."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.dates import DateFormatter
from zoneinfo import ZoneInfo

def render(snap,df,out,profile):
    g=df.tail(96)
    p=snap['price']
    if g.empty or not np.isclose(p,g.close.iloc[-1]) or snap['closed_at']!=g.index[-1].isoformat():
        raise ValueError('Mismatched snapshot')
    grid=[1,3,1] if profile else [2,1]
    fig,axes=plt.subplots(1,len(grid),figsize=(13.6,6.4),dpi=140,width_ratios=grid)
    try:
        fig.subplots_adjust(left=.075,right=.97,bottom=.16,top=.8,wspace=.16)
        fig.text(.06,.90,'ZEUS    /    '+snap['symbol']+'     ·     '+('Structural profile' if profile else 'AMD   +   Monte Carlo')+'     /     '+snap['action_gate'],fontsize=17,weight='bold',color='#142D43')
        fig.text(.06,.845,snap['source']+'     ·     '+snap['timestamp_vn']+' GMT+7     ·     M15',color='#51677A')
        for a in axes:
            a.spines[['top','left','right']].set_visible(False)
            a.tick_params(colors='#51677A',length=0,pad=8,labelsize=9)
            a.grid(axis='y',alpha=.15)
        ax=axes[1 if profile else 0]
        ax.plot(g.index,g.close,color='#142D43',lw=2)
        ax.scatter(g.index[-1],p,color='#197F76',zorder=3)
        ax.xaxis.set_major_formatter(DateFormatter('%d/%m %H:%M',tz=ZoneInfo('Asia/Ho_Chi_Minh')))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if profile:
            liq=snap['liquidity_map']
            bins=liq['bins']
            if len(bins)<2:raise ValueError('Insufficient bins')
            y=[b['price'] for b in bins]
            for a,k,title,col in [(axes[0],'vol_norm','Volume proxy','#396FAE'),(axes[2],'tpo_count','TPO proxy','#197F76')]:
                a.set_title(title,fontsize=10)
                if all(b.get(k)!=None for b in bins):a.barh(y,[b[k] for b in bins],height=(y[1]-y[0])*.8,color=col)
                else:a.text(.5,.5,'N/A',ha='center',transform=a.transAxes)
                a.set_xticks([])
            axes[-1].invert_xaxis()
            for a in axes:a.set_ylim(y[0]-y[1]+y[0],y[-1]+y[1]-y[0])
            for a in axes[1:]:a.tick_params(labelleft=False)
            levels={'VPOC':liq.get('vpoc'),'TPO':liq.get('tpo_poc'),'Gamma':snap.get('gamma_flip'),'Call':snap.get('call_wall'),'Put':snap.get('put_wall')}
            foot='Structural OHLC pools only   /   volume distributed across ranges when available   /   no order book'
        else:
            a=axes[1]
            dist=snap['model_display']['base']['density']
            edges=np.array(dist['edges'])
            centers=(edges[1:]+edges[:-1])/2
            a.bar(centers,100*np.array(dist['mass']),width=np.diff(edges),color=np.where(centers<p,'#CF6673','#197F76'))
            a.set_title('72h    /    Probability mass per bin (%)',fontsize=10)
            a.axvline(p,color='#20304A',lw=1)
            a.axvline(snap['mc_q50'],color='#C67716',ls='--')
            a.xaxis.set_major_locator(MaxNLocator(4))
            levels={k:snap['amd_plan'].get(k) for k in ['daily_open','asia_high','asia_low','reversal_pivot']}
            foot='Model only   /   Q10, Q50, Q90     '+ '   /   '.join(f"{snap[k]:,.2f}" for k in ['mc_q10','mc_q50','mc_q90'])+'     ·     orange = median    /    black = last close'
        for (label,v),col in zip(levels.items(),['#346BB5','#197F76','#CF6673','#824EAF','#A06C1B']):
            if v is not None and (not profile or ax.get_ylim()[0]<=v<=ax.get_ylim()[1]):
                ax.axhline(v,ls='--',lw=1,color=col,label=f'{label}  {v:,.2f}')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,loc='best',ncol=2)
        fig.text(.06,.045,foot,color='#51677A')
        out=Path(out)
        out.parent.mkdir(exist_ok=True,parents=True)
        fig.savefig(out)
        return out
    finally:plt.close(fig)

def render_amd_forward_card(snap,df,out_path):
    from zeus_amd_forward import render_forward
    if render_forward(snap,out_path,f=df):
        return Path(out_path)
    return render_distribution_card(snap,df,out_path)

def render_distribution_card(snap,df,out_path):
    return render(snap,df,out_path,False)

def render_4layer_structural_card(snap,df,out_path):
    return render(snap,df,out_path,True)
