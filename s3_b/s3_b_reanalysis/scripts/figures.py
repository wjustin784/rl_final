"""Regenerate figures only from exported CSVs, checking the underlying totals."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from analysis import read,OUT,MAIN,SEED

INK='#192f43'
TURQ='#007b78'
BLUE='#345ab2'
GOLD='#c45624'
PLUM='#875181'
plt.rcParams.update({'figure.dpi':115,'font.size':11,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
    'grid.color':'#dfe6eb','axes.titleweight':'bold','axes.titlepad':10})

def canvas(title,note,cols=1,height=5.1):
    fig,axes=plt.subplots(1,cols,figsize=(10,height),squeeze=False)
    fig.subplots_adjust(left=.1,right=.96,bottom=.15,top=1-1.13/height,wspace=.29)
    fig.text(.06,1-.36/height,title,fontsize=17,weight='bold')
    fig.text(.06,1-.65/height,note,fontsize=10,color='#475f74')
    for ax in axes[0]:
        ax.grid(axis='y')
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    return fig,axes[0]

def save(f,name):
    f.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.22)
    plt.close(f)

def distribution(ax,series,colors):
    rng=np.random.default_rng(SEED)
    labels=[]
    for pos,((label,x),color) in enumerate(zip(series.items(),colors)):
        x=x.dropna()
        labels.append(f'{label}  ·  n={len(x)}')
        ax.scatter(pos+rng.uniform(-.22,.22,len(x)),x,color=color,alpha=.75,s=34,lw=.5,edgecolors='white')
        ax.plot([pos,pos],x.quantile([.25,.75]),lw=7,color=INK,alpha=.85,solid_capstyle='round')
        ax.scatter(pos,x.median(),marker='D',s=55,color='white',edgecolors=INK,zorder=4)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_xlim(-.5,len(labels)-.5)

h=read('human_player_metrics').query('layout==@MAIN')
g=read('human_skill_group_comparison').query('layout==@MAIN and proxy=="skill" and split=="median" and outcome=="rate" and sample=="all"').iloc[0]
r=read('r_unique_metrics')
u=read('r_stage_pairs')
table=read('human_r_b_comparison').set_index('group')
w=read('window_metrics')
pulse=read('pulse_windows')
kinds=read('type_comparison')
assert len(w)==1904 and len(r)==19 and table.loc['R Early','N']==0
assert (w.rate.isna()==(w.interactions==0)).all()
for name,z in [('Human All',h),('R Unique',r),('R Mid',u.mid),('R Final',u.final),
               ('S3-B',w.query('group=="B" and run=="coverage_refined"')),('B Confirm',w.query('group=="B" and run=="confirm"'))]:
    x=z if name in ['R Mid','R Final'] else z.rate
    row=table.loc[name]
    assert np.allclose(x.quantile([.25,.5,.75]),[row.q25,row['median'],row.q75])
    if hasattr(z,'invalid'):
        assert z.invalid.sum()==row.invalid and z.interactions.sum()==row.interactions
for name in ['Human','R','S3-B','B Confirm']:
    k=kinds[kinds.group==name]
    t=table.loc[{'Human':'Human All','R':'R All'}.get(name,name)]
    assert k['count'].sum()==t.interactions and k[k.invalid]['count'].sum()==t.invalid
    assert np.isclose(k[k.invalid].rate.sum(),t.rate)
for group in ['Low','High']:
    z=h[h.skill_group==group]
    assert np.isclose(z.rate.mean(),g[group+'_mean'])
    assert z.invalid.sum()==table.loc['Human '+group+' Skill','invalid']
assert np.isclose(h.rate.corr(h.skill,method='spearman'),g.rho)
assert np.isclose(u.difference.mean(),read('r_stage_comparison').iloc[0].final_minus_mid)
assert np.isclose(read('b_task_efficiency_impact').iloc[0].delta,
                  (read('b_matched_wait_reassessment').B_task_time-read('b_matched_wait_reassessment').normal_task_time).mean())
for sample,z in pulse.groupby('group'):
    a=read('calibration_400')
    for norm,num in [('rate','invalid'),('onion_rate','onion')]:
        q=a[(a.group==sample)&(a.metric==norm)].iloc[0]
        assert np.isclose((z[num]/z.interactions.replace(0,np.nan)).median(),q['50%'])

fig,(ax,)=canvas('Other-layout performance and invalid interactions',
    f'Coordination Ring  /  {int(g.n)} players with interactions, {int(g.pairs)} pairs  /  Spearman ρ = {g.rho:.2f}   (95% CI {g.rho_lo:.2f} to {g.rho_hi:.2f})')
for label,color in [('Low',GOLD),('High',TURQ)]:
    z=h[h.skill_group==label]
    ax.scatter(z.skill,z.rate,s=54,c=color,edgecolor='white',label=label+' proxy')
ax.axvline(h.skill.median(),ls='--',lw=1,color=INK)
ax.set(xlim=(0,1),ylim=(-.03,.81),xlabel='Mean percentile rank on other layouts',ylabel='Invalid / real INTERACT')
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.legend(frameon=False)
save(fig,'human_skill_vs_invalid_interaction')

fig,axes=canvas('Human rates by performance group','Each point is one player. Dark bars show the IQR and diamonds show medians. Two zero denominators are omitted.',2)
for ax,limit,title in zip(axes,[.8,.16],['Full distribution','Detail up to 16%']):
    distribution(ax,{k:h.loc[h.skill_group==k,'rate'] for k in ('Low','High')},[GOLD,TURQ])
    ax.set(ylim=(-.035*limit,limit),title=title)
axes[0].set_ylabel('Invalid / real INTERACT')
save(fig,'human_group_invalid_interaction_distribution')

fig,axes=canvas('Human and R distributions','Empirical cumulative fractions across players and distinct weights. Each unit has equal weight.',2)
for ax,limit in zip(axes,[.18,.8]):
    for label,x,color in [('Human low',h[h.skill_group=='Low'].rate,GOLD),('Human high',h[h.skill_group=='High'].rate,TURQ),('R',r.rate,BLUE)]:
        v=np.sort(x.dropna())
        ax.step(np.r_[0,v,1],np.r_[0,np.arange(1,len(v)+1)/len(v),1],where='post',color=color,lw=2,label=f'{label} ({len(v)})')
    ax.set_xticks(np.arange(0,limit+.001,.03 if limit<.2 else .1))
    ax.set(xlim=(0,limit),ylim=(0,1.04),xlabel='Invalid / real INTERACT')
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
axes[0].set_ylabel('Fraction at or below rate')
axes[1].legend(loc='lower right',frameon=False)
save(fig,'human_r_invalid_interaction_distribution')

fig,(ax,)=canvas('R by benchmark label and HSP family','No verified Early checkpoint. Mid targets half of the final return. Family 134 shares one weight across labels.')
xs=np.arange(len(u))
ax.vlines(xs,u.mid,u.final,color='#a4b9cb',lw=3,zorder=0)
ax.scatter(xs,u.mid,s=95,color=BLUE,label='Mid')
ax.scatter(xs,u.final,s=60,color=GOLD,marker='D',edgecolor='white',label='Final')
ax.set_xticks(xs,u.family)
ax.set(xlabel='HSP family',ylabel='Invalid / real INTERACT',ylim=(-.005,.165))
ax.legend(frameon=False,ncol=2)
save(fig,'early_final_checkpoint_comparison')

labels={'onion_at_onion':'Onion at onion supply','other_full_dispenser':'Other full hands at supply',
        'empty_floor':'Empty floor','occupied_floor':'Occupied floor','no_completed_soup':'Serve without soup',
        'pot_incompatible':'Incompatible at pot','empty_counter':'Empty counter, bare hands',
        'occupied_counter':'Occupied counter, full hands','dish_incomplete_pot':'Dish at incomplete pot','full_pot':'Ingredient at full pot'}
fig,(ax,)=canvas('Which interactions account for the rates?','Counts divided by all real interactions in each group. The first eight contexts block INTERACT for deployed R.',height=6.2)
fig.subplots_adjust(left=.29)
ax.grid(False)
ax.grid(axis='x')
y=np.arange(len(labels))
for j,(label,color) in enumerate(zip(['Human','R','S3-B'],[TURQ,BLUE,GOLD])):
    vals=kinds[kinds.group==label].set_index('kind').loc[list(labels),'rate']
    ax.barh(y+(j-1)*.24,vals,height=.22,color=color,label=label)
ax.axhline(7.5,color=INK,ls=':',lw=1)
ax.set_yticks(y,list(labels.values()))
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
ax.set_xlabel('Share of all real INTERACT')
ax.legend(frameon=False,ncol=3,loc='center right',bbox_to_anchor=(1,.43))
save(fig,'invalid_interaction_type_comparison')

fig,axes=canvas('B calibration in 400-step windows','Repeated windows are descriptive. B uses the same anchors as R. Confirm uses three other scripted partners.',2)
for ax,title,metric in zip(axes,['All invalid interactions','Onion at onion supply only'],['invalid','onion']):
    for name,label,color in [('Human','Human',TURQ),('B','B',GOLD),('B Confirm','Confirm',PLUM)]:
        s=pulse[pulse.group==name]
        v=np.sort((s[metric]/s.interactions.replace(0,np.nan)).dropna())
        ax.step(np.r_[0,v,1],np.r_[0,np.arange(1,len(v)+1)/len(v),1],where='post',color=color,lw=2,label=f'{label} ({len(v)})')
    ax.set_xticks(np.arange(0,.201,.04))
    ax.set(xlim=(0,.2),ylim=(0,1.04),title=title,xlabel='Rate up to 20%')
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
axes[0].set_ylabel('Fraction at or below rate')
axes[0].legend(frameon=False,loc='lower right')
save(fig,'b_human_calibration_comparison')
print('Six figures and source tables verified.')
