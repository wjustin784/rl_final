"""Render descriptive and inferential graphics, with embedded data and denominator notes."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from gate import P
import sys
F=P/'figures'
def get(k,name):return pd.read_csv(P/f'results/e{k}'/(name+'.csv'))
blue='#1361A3';red='#CB4F28';ink='#18354C';teal='#008576';muted='#617786';grey='#AEBDC8'
pair=['bias2_final','bias1_final']
colors=[blue,red]
refs=['fcp1','script'];egos=['sp1','fcp2']
labels=['SP1','FCP2']
plt.rcParams.update({'font.size':10,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#B5C6D1','grid.color':'#DDE7ED','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def page(n,name,title,sub,k=2,height=5.6,w=11.3):
    global fig,stem
    stem=f'F{n:02}_{name}'
    fig,ax=plt.subplots(1,k,figsize=(w,height),squeeze=False)
    fig.subplots_adjust(left=.09,right=.965,top=1-1.27/height,bottom=1.12/height,wspace=.32)
    fig.text(.035,1-.22/height,f'F{n}    {title}',fontsize=16,weight='bold',va='top')
    fig.text(.035,1-.58/height,sub,fontsize=10,color=muted,va='top')
    for a in ax.flat:a.grid(axis='y')
    return ax[0]
def finish(note,files):
    fig.text(.035,.52/fig.get_figheight(),note,size=9,color=ink)
    fig.text(.035,.2/fig.get_figheight(),'Source   •   ZSC-Eval   /   Coordination Ring      '+files,size=8.6,color=muted)
    fig.savefig(F/(stem+'.png'),dpi=175,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
def effect(a,pos,mid,lo,hi,c,hor=False):
    if np.isfinite(lo):
        if hor:a.plot([lo,hi],[pos,pos],color=c,lw=2)
        else:a.plot([pos,pos],[lo,hi],color=c,lw=2)
    if hor:a.scatter(mid,pos,s=48,c=c,zorder=3)
    else:a.scatter(pos,mid,s=48,c=c,zorder=3)
def ecdf(a,x,w,c,label):
    v=pd.DataFrame(dict(value=x,weight=w)).dropna().groupby('value').weight.sum()
    v=v[v>0]
    a.step(np.r_[v.index[0],v.index],np.r_[0,v.cumsum()/v.sum()],color=c,lw=2.3,label=label,where='post')
def e6():
    a=get(6,'candidate_pair_summary').query("variant=='primary'")
    g=get(6,'reference_sensitivity').query("variant=='primary'")
    x=get(6,'partner_reference');v=get(6,'selected_onion')
    e=get(6,'selected_episodes')
    ids=x.policy_id.drop_duplicates().tolist()
    z=a[a.support].copy()
    z=z.merge(g.assign(diff=g.delta_duration.abs()).groupby(['left','right','task']).agg(diff=('diff','max')).reset_index())
    ax=page(1,'candidates','Only two pairings meet the full screen','Overlapping points represent pairs × tasks with common support. Both passing pairs share bias1_final.',1)
    b=ax[0]
    for st,c in [('Inconclusive',grey),('Conditional',red),('Pass',teal)]:
        t=z[z.status==st]
        b.scatter(t['diff'],abs(t.balanced_delta_B)*100,c=c,s=64 if st=='Pass' else 33,alpha=.9,label=f'{st}   {len(t)}')
    b.axvline(2,ls='--',color=muted);b.axhline(5,ls='--',color=muted)
    b.set_xlabel('Largest matched median time gap across references (steps)')
    b.set_ylabel('Absolute mean B gap (pp)')
    for r in z[z.status=='Pass'].itertuples():
        b.annotate('bias1_final × '+r.right,(r.diff,abs(r.balanced_delta_B)*100),xytext=(42,12 if r.right==pair[0] else -14),textcoords='offset points',arrowprops=dict(arrowstyle='-',color=teal),fontsize=9)
    b.legend(frameon=False,loc='upper right')
    finish('89 of 513 pair × task tests had support. Dashed guides show two of the screening criteria. B = invalid / all interactions.','results/e6/candidate_pair_summary.csv  +  results/e6/reference_sensitivity.csv')
    ax=page(2,'time','Matched onion completion times','Time from pickup to placement, weighted to identical origin, orientation, roles, pot states, seat and destination.')
    for b,ref in zip(ax,refs):
        y=v[(v.mate==ref)&(v.w_complete>0)]
        b.set_title(f'{ref.upper()}    ·    {int(round(y.w_complete.sum()/2))} matched trips per side')
        for pid,c in zip(pair,colors):
            u=y[y.policy_id==pid];ecdf(b,u.duration,u.w_complete,c,pid)
        b.set_xscale('log');b.set_xlabel('Steps  (log scale)');b.yaxis.set_major_formatter(PercentFormatter(1));b.legend(frameon=False,loc='lower right')
    ax[0].set_ylabel('Cumulative share')
    finish('Empirical distributions of completed trips. See selected_intervals.csv for paired 95% intervals on medians.','results/e6/selected_onion.csv')
    ax=page(3,'invalid','Invalid interactions in matched onion attempts','Left shows matched counts, including exits and censored attempts. Right shows whole-episode ratios for comparison.')
    for pid,c in zip(pair,colors):
        y=v[v.policy_id==pid]
        ecdf(ax[0],y.invalid_steps,y.w_start,c,pid)
        g1=e[e.policy_id==pid].dropna(subset=['B'])
        ecdf(ax[1],g1.B*100,np.ones(len(g1)),c,pid)
    for b in ax:
        b.yaxis.set_major_formatter(PercentFormatter(1));b.legend(frameon=False,loc='lower right')
    ax[0].set_xscale('symlog',linthresh=1);ax[0].set_xlabel('Invalid actions / attempt  (symmetric log scale)')
    ax[1].set_xlabel('Invalid / interactions (%)');ax[0].set_ylabel('Cumulative share')
    finish(f'{v.w_start.sum()/2:.0f} weighted starts per side. {e.B.count()} of 200 episodes have defined B. Empirical CDFs, no step-level inference.','results/e6/selected_onion.csv  +  results/e6/selected_episodes.csv')
    b=page(4,'support','Common support for onion completion','Each cell shows the matched event mass per side across both references. The selected pair is outlined.',1,8.2,10.2)[0]
    fig.subplots_adjust(left=.17,bottom=.31,top=.84)
    ids=list(dict.fromkeys(get(6,'all_candidate_pairs').left.tolist()+get(6,'all_candidate_pairs').right.tolist()))
    m=a[a.task=='onion'].pivot(index='left',columns='right',values='matched_events').reindex(index=ids,columns=ids)
    b.grid(False);b.imshow(np.log1p(m.values),cmap='Blues',vmin=0,vmax=np.log(800),aspect='auto')
    b.set_xticks(range(len(ids)),ids,rotation=55,ha='right',fontsize=8)
    b.set_yticks(range(len(ids)),ids,fontsize=8)
    for i,j in np.ndindex(m.shape):
        y=m.iloc[i,j]
        if np.isfinite(y):b.text(j,i,int(y),ha='center',va='center',fontsize=7,color='white' if y>55 else ink)
    b.add_patch(plt.Rectangle((ids.index(pair[0])-.5,ids.index(pair[1])-.5),1,1,fill=False,ec=red,lw=2))
    finish('19 distinct weights, 171 unordered pairs. Darker cells indicate more support. Blank cells repeat a pair or compare a policy with itself.','results/e6/candidate_pair_summary.csv')
    ax=page(11,'types','The two invalid interaction types','Counts per 100 player steps. Each bar combines 100 episodes from two references and both seats.',1,6.1,12)
    b=ax[0];fig.subplots_adjust(bottom=.34);y=x.groupby('policy_id').sum(numeric_only=True).loc[ids]
    b.bar(range(19),y.full_pot/400,color=blue,label='Onion at full pot')
    b.bar(range(19),y.dish_incomplete_pot/400,bottom=y.full_pot/400,color=red,label='Dish at incomplete pot')
    b.set_xticks(range(19),ids,rotation=48,ha='right',fontsize=8);b.set_ylabel('Invalid actions per 100 steps');b.legend(frameon=False)
    finish('1,900 episodes, 760,000 focal steps. Pooled descriptive rates by policy.','results/e6/partner_reference.csv')
    ax=page(12,'reference','The B contrast depends on the reference','Only pairs with enough support and comparable A under both references are shown. Differences use right minus left.',1,7.4,12)
    b=ax[0];fig.subplots_adjust(left=.33)
    order=a[a.support&a.A_match].merge(get(6,'all_candidate_pairs'),on=['left','right'],suffixes=('','_pairs'))
    for j,(ref,c) in enumerate(zip(refs,colors)):
        for i,r in order.iterrows():effect(b,i+(j-.5)*.28,r[ref+'_delta_B']*100,r[ref+'_B_lo']*100,r[ref+'_B_hi']*100,c,True)
    b.grid(False);b.grid(axis='x');b.axvline(0,color=muted)
    b.set_yticks(range(len(order)),[f'{r.left} / {r.right}    ·    {r.task}' for r in order.itertuples()],fontsize=9)
    b.set_xlabel('Difference in invalid / interactions (percentage points)')
    b.legend(handles=[Line2D([],[],color=c,label=q) for q,c in zip(refs,colors)],frameon=False,loc='upper right')
    finish('13 pair × task comparisons. Each reference uses 25 shared seed blocks with both seats. Bars show 95% paired bootstrap intervals.','results/e6/all_candidate_pairs.csv  +  results/e6/candidate_pair_summary.csv')
def e7():
    z=get(7,'selected_intervals')
    ax=page(5,'recheck','The B gap narrows with both new Egos','Matched onion medians use completed trips. B uses all interactions. Each Ego × partner cell contains 50 episodes.')
    for b,k,title in zip(ax,['duration','B'],['Matched completion time (steps)','Invalid / interactions (%)']):
        for i,ego in enumerate(egos):
            for j,(pid,c) in enumerate(zip(pair,colors)):
                r=z[(z.mate==ego)&(z.policy_id==pid)&(z.metric==k)].iloc[0]
                effect(b,i+.18*(j-.5),r.estimate,r.lo,r.hi,c)
        b.set_title(title);b.set_xticks([0,1],labels);b.set_xlim(-.42,1.42);b.set_ylim(bottom=0)
    ax[1].yaxis.set_major_formatter(PercentFormatter(1))
    ax[0].legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=pid) for pid,c in zip(pair,colors)],loc='lower left',frameon=False)
    finish('249 matched trips per side with SP1 and 623 with FCP2. 95% seed-block intervals, conditional on the observed matching weights.','results/e7/selected_intervals.csv')
    b=page(6,'returns','Different Egos favor different partners','Sparse team return over 400 steps. Faint points are seat-averaged seed blocks. Large points show means and 95% intervals.',1)[0]
    x=get(7,'episode_metrics');m=get(7,'ego_partner_matrix')
    for i,ego in enumerate(egos):
        for j,(pid,c) in enumerate(zip(pair,colors)):
            r=m[(m.ego==ego)&(m.partner==pid)].iloc[0]
            y=x[(x.ego==ego)&(x.partner==pid)].groupby('seed').team_return.mean()
            pos=i+.28*(j-.5)
            b.scatter(pos+np.linspace(-.075,.075,len(y)),y,color=c,alpha=.3,s=21)
            effect(b,pos,r['mean'],r.lo,r.hi,c);b.text(pos+.095,r['mean'],f"{r['mean']:.1f}",color=c,weight='bold',va='center')
    b.set_xlim(-.45,1.53);b.set_ylim(bottom=0);b.set_ylabel('Mean team return');b.set_xticks([0,1],labels)
    b.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=pid) for pid,c in zip(pair,colors)],frameon=False,loc='upper left')
    finish('200 episodes, including four zero returns. Each cell uses 25 paired seeds with both seats.','results/e7/ego_partner_matrix.csv  +  results/e7/episode_metrics.csv')
    b=page(7,'sensitivity','Return contrasts have opposite signs','Within each Ego, subtract the bias1_final return from the bias2_final return. The final row compares these differences.',1,5.1)[0]
    fig.subplots_adjust(left=.19)
    d=get(7,'ego_sensitivity').query("metric=='team_return'").set_index('ego')
    b.axvline(0,color=grey,ls='--')
    for j,(q,c) in enumerate(zip(['sp1','fcp2','sp1 - fcp2'],[blue,red,teal])):
        v=d.loc[q];effect(b,2-j,v['mean'],v.lo,v.hi,c,True)
        b.text(v.hi+2,2-j,f"{v['mean']:+.1f}  [{v.lo:.1f}, {v.hi:.1f}]",va='center',color=c,weight='bold')
    b.set_yticks([2,1,0],['SP1','FCP2','SP1 minus FCP2']);b.set_ylim(-.5,2.5);b.set_xlim(-42,117);b.set_xlabel('Paired return difference')
    finish('25 seed blocks, 8 episodes per block. Paired 95% bootstrap intervals. The contrasts concern policy pairs, with no causal attribution.','results/e7/ego_sensitivity.csv')
    ax=page(8,'allocation','Who completes each stage?','Faint dots show the two-seat mean for each seed. Larger dots show mean counts and 95% bootstrap intervals.',2)
    z=get(7,'behavior_summary')
    values=get(7,'episode_metrics')
    for b,ego in zip(ax,egos):
        for i,pid in enumerate(pair):
            for j,t in enumerate(['onion','plate','soup']):
                for k,(role,c) in enumerate(zip(['ego','partner'],[teal,red])):
                    r=z[(z.ego==ego)&(z.partner==pid)&(z.metric==role+'_'+t)].iloc[0]
                    pos=j*2+i+.29*(k-.5)
                    raw=values[(values.ego==ego)&(values.partner==pid)].groupby('seed')[role+'_'+t].mean()
                    b.scatter(pos+np.linspace(-.09,.09,len(raw)),raw,s=11,c=c,alpha=.24,lw=0)
                    effect(b,pos,r['mean'],r.lo,r.hi,c)
        b.set_title(ego.upper());b.set_xticks(range(6),['P2','P1']*3);b.set_xlabel('Placement          Pickup          Delivery');b.set_ylim(-1,37)
    ax[0].legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=t) for t,c in zip(['Ego','Partner'],[teal,red])],frameon=False)
    finish('P2 = bias2_final, P1 = bias1_final. Each estimate uses 50 episodes. Intervals resample 25 shared seed blocks.','results/e7/behavior_summary.csv')
    ax=page(9,'bottlenecks','Progress after facing a ready pot with an onion','Resolution requires soup pickup and a new placement in the same pot within 20 steps. Latencies condition on observed events.',2,6,12)
    r=get(7,'response_latency');ev=get(7,'bottleneck_events')
    for j,(ego,pid) in enumerate(product(egos,pair)):
        v=r[(r.ego==ego)&(r.partner==pid)].iloc[0]
        c=colors[j%2];effect(ax[0],j,v.resolution,v.lo,v.hi,c)
        ax[0].text(j,.88,f'{int(v.resolved)}/{v.n}',ha='center',color=c,weight='bold')
        x=ev[(ev.ego==ego)&(ev.partner==pid)]
        for i,(m,color) in enumerate(zip(['pickup_latency','restored_latency'],[teal,red])):
            a=x[m].dropna()
            if len(a):ax[1].scatter(j+(.28*i-.14)+np.linspace(-.07,.07,len(a)),a,s=22,alpha=.6,color=color)
    for b in ax:b.set_xticks(range(4),['SP1 / P2','SP1 / P1','FCP2 / P2','FCP2 / P1'],fontsize=9)
    ax[0].set_title('Resolved / eligible onsets');ax[0].set_ylim(-.05,1);ax[0].yaxis.set_major_formatter(PercentFormatter(1))
    ax[1].set_title('Observed latency (steps)');ax[1].set_xlim(-.45,3.45);ax[1].set_ylim(0,26)
    ax[1].legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=t) for t,c in zip(['Pickup','Resolution'],[teal,red])],frameon=False,ncol=2)
    finish('116 onsets. P2 = bias2_final, P1 = bias1_final. Seed-block 95% intervals where ≥5 seeds have events. No latency for unresolved cases.','results/e7/response_latency.csv  +  results/e7/bottleneck_events.csv')
def e8():
    ax=page(10,'prediction','Adding B does not consistently lower held-out log loss','Same observations and five seed-held-out folds. Positive differences favor the extended model.',2,5.8,11.8)
    z=get(8,'horizon_sensitivity').query("target=='y_primary'").sort_values('h')
    for j,k in enumerate(['LL_A','LL_AB']):
        ax[0].bar(np.arange(3)+.32*(j-.5),z[k],width=.31,color=colors[j],label=['A + context','A + context + B'][j])
    ax[0].legend(frameon=False);ax[0].set_title('Held-out log loss')
    for j,r in enumerate(z.itertuples()):effect(ax[1],j,r.delta,r.lo,r.hi,teal)
    ax[1].axhline(0,ls='--',color=muted);ax[1].set_title('Paired log loss reduction')
    for b in ax:
        b.set_xticks(range(3),[f'{v.h} steps\n{v.n:,} points' for v in z.itertuples()])
    finish('200 episodes, 25 seed blocks. 95% paired intervals resample held-out losses. Primary history and forecast horizon are both 20 steps.','results/e8/horizon_sensitivity.csv')
from itertools import product
if __name__=='__main__':
    for stage in sys.argv[1:] or ['e6','e7','e8']:{'e6':e6,'e7':e7,'e8':e8}[stage]()
