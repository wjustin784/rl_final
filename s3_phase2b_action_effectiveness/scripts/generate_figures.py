from shared import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import textwrap
plt.rcParams.update({'figure.figsize':(9.6,5.4),'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac7cd','text.color':'#183449','axes.labelcolor':'#183449','font.size':10,'axes.titleweight':'bold','axes.titlepad':15,'axes.titlelocation':'left','axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
colors=['#163d61','#d67035','#008c87','#8470ab','#b24660','#68a93d']
idx=[]
def get(folder,name):return pd.read_csv(folder/(name+'.csv'))
def end(i,title,path,n,definition):
    f=plt.gcf();f.suptitle(title,fontweight='bold',x=.07,y=.96,ha='left',fontsize=15)
    f.tight_layout(rect=(.045,.15,.98,.895))
    f.text(.07,.087,definition,fontsize=9)
    f.text(.07,.041,n+'   •   '+path,fontsize=8,color='#4b6578')
    dest=P/f'figures/F{i:02}.png'
    f.savefig(dest,dpi=160)
    plt.close(f);idx.append(dict(figure=dest.name,title=title,csv='results/'+path,sample=n,metric=definition))
def heat(data,lab,lim=None,div=False):
    fig,ax=plt.subplots(figsize=(11,5.6))
    ax.grid(False)
    im=ax.imshow(data.T,aspect='auto',cmap='RdBu_r' if div else 'YlGnBu',vmin=-lim if div else 0,vmax=lim)
    ax.set_facecolor('#ddd')
    ax.set_xticks(range(len(data)),data.index,rotation=70,fontsize=8)
    ax.set_yticks(range(len(data.columns)),data.columns)
    fig.colorbar(im,ax=ax,shrink=.84,label=lab)
x=get(B1,'b1_behavior_profiles').set_index('policy_id')
for (g,a),c in zip(x.groupby('group'),colors):
    plt.scatter(100*a.invalid_rate,a.interval,label=f'{g}  ({a.interval.count()})',color=c,s=46,alpha=.8,edgecolors='white',lw=.6)
plt.yscale('log');plt.xlabel('Invalid / INTERACT (%)');plt.ylabel('Median interval (steps, log scale)');plt.legend(frameon=False)
end(1,'Frequency and spacing of invalid interactions','b1/b1_behavior_profiles.csv','26 people · 36 policies','One point per estimable profile. Gaps stay within episodes. Legend shows complete cases.')
v=get(B1,'b1_joint_coverage').query("weight=='{}' and metric=='L2' and profile=='full'")
for (g,a),c in zip(v.groupby('pool'),colors):
    plt.step(np.sort(a.distance),np.arange(1,len(a)+1)/len(a),where='post',label=g,color=c,lw=2)
plt.axvline(v.human_reference.quantile(.9),ls='--',label='Human p90',c='grey')
plt.ylabel('Cumulative share');plt.xlabel('Nearest distance');plt.legend(frameon=False)
end(2,'Nearest observed profile by candidate pool','b1/b1_joint_coverage.csv','26 people · 18 dyads','Equal group weights, RMS standardized differences. Human neighbors exclude the same dyad.')
h=x.loc[v.query("pool=='R+J' and not covered90").human]
select=['invalid_rate','invalid_per100','run_length','interval','full_pot','empty_floor','restricted_hits','pot_exposure']
z=x[x.source=='H'][select]
heat((h[select]-z.mean())/z.std().replace(0,1),'Human SD units',3,True)
end(3,'Human profiles beyond the joint 90th percentile','b1/b1_behavior_profiles.csv',f'{len(h)} people','Selected coordinates centered on humans. Colors clip at ±3. A constant coordinate uses one raw unit.')
a=get(B1,'gap_categories').groupby(['pool','category']).invalid.sum().unstack(fill_value=0)
a.plot.barh(stacked=True,color=colors);plt.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=9);plt.xlabel('Human invalid interactions');plt.ylabel('')
end(4,'What can be compared in the same context?','b1/gap_categories.csv','207 events · 30 people','Disjoint audit per source. A behavioral comparison indicates support, without assuming a difference.')
a=get(B2,'b2_next_action').pivot(index='group',columns='next_action',values='events').fillna(0)
a.columns=a.columns.fillna('censored')
a=a.div(a.sum(axis=1),axis=0)
a.plot.barh(stacked=True,color=colors+['#ccc']);plt.legend(ncol=7,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,fontsize=8);plt.ylabel('')
end(5,'Next environment action by the same player','b2/b2_next_action.csv','97,128 events','Within-source proportions. Missing next observations are shown separately when present.')
a=get(B2,'b2_block_summary').query("metric=='repeat'")
plt.barh(a.group,a.estimate,color=colors)
for i,r in enumerate(a.itertuples()):
    if pd.notna(r.lo):plt.plot([r.lo,r.hi],[i,i],color='black',lw=2)
    plt.text(1.01,i,str(r.observed),va='center',fontsize=9)
plt.xlim(0,1.17);plt.xlabel('Repeat probability                                            Observed events')
end(6,'Same signature and invalid type at the next interaction','b2/b2_block_summary.csv','5 groups · 97,128 events','Event-weighted rates. Bars with lines show 95% dyad or lineage bootstrap intervals (at least five blocks).')
for (g,a),c in zip(get(B2,'b2_valid_interaction_delay').groupby('group'),colors):
    plt.step(a.k,a.cumulative,label=g,color=c,lw=2,where='post')
plt.xlim(0,100);plt.ylim(0,1);plt.legend(frameon=False,ncol=2);plt.xlabel('Steps since invalid interaction');plt.ylabel('Cumulative probability')
end(7,'Time to the next effective interaction','b2/b2_valid_interaction_delay.csv','97,128 event origins','Descriptive 1 − Kaplan–Meier, first 100 steps. End of follow-up censors. Any effective interaction counts.')
a=get(B2,'b2_repeat_summary').query("stratum=='group+kind'").pivot(index='group',columns='kind',values='repeat_mean')
heat(a,'Repeat probability',1)
end(8,'Repeating the same invalid interaction by type','b2/b2_repeat_summary.csv','5 groups · 10 types','Event-weighted means conditional on an observed next interaction. Gray indicates unavailable cells.')
if json.loads((M/'gate1.json').read_text())['pass'] and (B4/'b4_pool_coverage.csv').exists():
    a=get(B4,'b4_pool_coverage').query("weight=='{}' and metric=='L2' and q==90")
    v=a[a.profile.isin(['FD','FT','DT','full','post'])].copy()
    v['share']=v.covered/v.n
    v.pivot(index='pool',columns='profile',values='share').loc[['P0','J','P1','R+SP','J+BC','Pall']].plot.bar(color=colors,rot=0)
    plt.legend(ncol=5,frameon=False);plt.ylim(0,1);plt.ylabel('Covered share');plt.xlabel('')
    end(9,'Coverage under the human reference threshold','b4/b4_pool_coverage.csv','26–30 people per profile','F frequency, D type shares, T timing. Full includes opportunity. Post uses five follow-up rates.')
    s=get(B4,'b4_pool_size_sensitivity')
    fig,axs=plt.subplots(1,2,figsize=(10.5,5.5))
    for ax,key in zip(axs,['full','post']):
        for g,c in zip(['P0','J','P1','Pall'],colors):
            t=s.query("unit=='policy' and pool==@g and profile==@key")
            ax.plot(t['size'],t.coverage,label=g,color=c,lw=2)
        ax.set_title(key.capitalize());ax.set_xlabel('Sampled policies');ax.legend(frameon=False);ax.set_ylim(-.005,max(.10,ax.get_ylim()[1]))
    axs[0].set_ylabel('Mean covered share')
    end(10,'Pool size and coverage at the 90th percentile','b4/b4_pool_size_sensitivity.csv','3,000 subsets per size','Uniform sampling without replacement. Overlapping curves are possible. Subset quantiles are in the CSV.')
    v=get(B4,'b4_per_human_improvement').query("pool=='Pall' and profile=='full'").sort_values('distance_P1')
    plt.plot(v.human,v.distance_P1,'o-',label='P1',c=colors[0]);plt.plot(v.human,v.distance,'x--',label='Pall',c=colors[1]);plt.xticks(rotation=65,fontsize=8)
    plt.axhline(v.human_reference.quantile(.9),color='grey',ls=':',label='Human p90')
    plt.legend(frameon=False);plt.ylabel('Nearest distance')
    end(11,'Closest full profile before and after expansion','b4/b4_per_human_improvement.csv',f'{len(v)} people','Each pair compares the same human with both pools. Lower values indicate a closer profile.')
    t=get(B4,'b4_per_human_improvement').query("pool=='Pall'")
    t['relative']=t.distance/t.groupby('profile').human_reference.transform('quantile',q=.9)
    heat(t.pivot(index='human',columns='profile',values='relative'),'Distance / threshold',3)
    end(12,'Remaining distances relative to human variability','b4/b4_per_human_improvement.csv','30 people · 9 profiles','Above 1 exceeds the profile-specific p90. Values clip at 3. Gray indicates missing data.')
save(P/'figures/index.csv',idx)
