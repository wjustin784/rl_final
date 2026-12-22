from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
P=Path('s3_phase2_existing_partners')
def read(name):return pd.read_csv(P/'results'/(name+'.csv'))
units=read('partner_metrics').query('primary')
sub=read('subtask_metrics').query("primary and restriction=='in_scope'")
tasks=['onion','plate','soup']
titles=['Onion to pot','Plate to soup','Soup to delivery']
groups=['H','R','J learned','J scripted','J BC']
labels=['Human','ZSC R','J learned','J scripted','J proxy']
colors=['#155AA2','#CB542D','#008371','#834B99','#A26B00']
markers=['o','D','^','s','P']
ink='#172D47'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
'axes.edgecolor':'#BCCADA','axes.titleweight':'bold','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
'axes.titlepad':11,'axes.titlesize':12,'axes.axisbelow':True,'grid.color':'#DDE5EC','grid.linewidth':.7,'xtick.major.size':0,'ytick.major.size':0})
rng=np.random.default_rng(33)
def make(title,desc,n=1,m=3,width=13,h=None):
    fig,ax=plt.subplots(n,m,figsize=(width,h or (4.75 if n==1 else 7.1)),squeeze=False)
    fig.subplots_adjust(top=.78 if n==1 else .84,bottom=.2 if n==1 else .14,left=.1,right=.98,wspace=.4,hspace=.49)
    fig.text(.035,.955,title,weight='bold',size=18,va='top')
    fig.text(.035,.955-.39/fig.get_figheight(),desc,fontsize=10.5,va='top',color='#455D74')
    return fig,ax
def finish(f,name,foot):
    f.text(.035,.035,foot,fontsize=9,color='#455D74')
    f.savefig(P/'figures'/(name+'.png'),dpi=170,bbox_inches='tight',pad_inches=.19)
    plt.close(f)
def points(ax,x,m,title,percent=False):
    ax.set_title(title,loc='left')
    ax.grid(axis='x')
    for i,(g,c,mark) in enumerate(zip(groups,colors,markers)):
        z=x[x.group==g][m].dropna()
        if not len(z):continue
        ax.scatter(z,i+rng.uniform(-.19,.19,len(z)),s=26,c=c,marker=mark,alpha=.72,linewidths=.35,edgecolors='white')
        if len(z)>=3:
            q=z.quantile([.25,.5,.75]).values
            ax.plot([q[0],q[-1]],[i+.26]*2,lw=2.5,c=c)
            ax.scatter(q[1],i+.26,color=ink,s=15,zorder=4)
    ax.set_yticks(range(5),labels)
    ax.set_ylim(4.65,-.55)
    if percent:ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_xlim(-.035,1.04)
    else:ax.set_xlim(left=-.03*max(x[m]))
caption='One point per observed player or distinct policy. Bars show the interquartile range and dark dots the median for groups of at least three.'
f,ax=make('A    |    Time and route efficiency','Only completed trips from the designated source enter these distributions. Groups retain their own evaluation conditions.',2)
for i,t in enumerate(tasks):
    y=sub[sub.task==t]
    points(ax[0,i],y,'duration',titles[i]+'   ·   steps')
    points(ax[1,i],y,'path_efficiency',titles[i]+'   ·   path ratio',True)
finish(f,'01_execution',caption)
f,ax=make('B    |    Interactions and movement','The denominator changes by panel. Blocked movement includes direction changes without displacement.',2)
for a,(m,title,rate) in zip(ax.flat,[('invalid_rate','Invalid / INTERACT',1),('invalid_per100','Invalid per 100 steps',0),('conditional_rate','Invalid / permitted hits',1),('stay_rate','STAY / steps',1),('blocked_rate','Blocked / steps',1),('interval','Median gap in steps',0)]):
    points(a,units,m,title,rate)
finish(f,'02_effectiveness',caption)
f,ax=make('A × B    |    Time and invalid interactions','Each point pairs a completed-task median with the same player’s or policy’s overall invalid interaction fraction.',h=5.6)
f.subplots_adjust(left=.08,bottom=.28,wspace=.31)
for a,t,title in zip(ax.flat,tasks,titles):
    for g,c,mark in zip(groups,colors,markers):
        z=units[units.group==g]
        a.scatter(z[t+'_duration'],z.invalid_rate,c=c,marker=mark,s=48,alpha=.8,lw=.65,edgecolors='white')
    a.set_title(title,loc='left');a.set_xlabel('Median steps');a.grid()
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_ylim(-.04,1.04)
ax[0,0].set_ylabel('Invalid / INTERACT')
f.legend(handles=[Line2D([],[],ls='',color=c,marker=m,label=l) for c,m,l in zip(colors,markers,labels)],ncol=5,loc='lower center',bbox_to_anchor=(.5,.075),frameon=False)
finish(f,'03_joint','Missing task medians are omitted. Different reset distributions, partners and masks limit cross-environment comparisons.')
f,ax=make('Checkpoint pairs    |    Mid and Final','No earlier checkpoint was verified. Lines join official tags within HSP export families, using matched reference, seat and seed.',h=5.1)
ck=read('checkpoint_comparisons')
for a,m,t,title in zip(ax.flat,['duration','invalid_rate','stay_rate'],['onion','all','all'],['Onion steps','Invalid / INTERACT','STAY / steps']):
    for v in ck[(ck.metric==m)&(ck.task==t)&ck.distinct_weights].dropna(subset=['mid_mean']).itertuples():
        a.plot([0,1],[v.mid_mean,v.final_mean],marker='o',color=colors[int(v.final_minus_mid>0)],alpha=.78,lw=1.8)
    a.set_xlim(-.18,1.18);a.set_xticks([0,1],['Mid','Final']);a.grid(axis='y');a.set_title(title,loc='left')
    if t=='all':a.yaxis.set_major_formatter(PercentFormatter(1))
finish(f,'04_checkpoint','Blue indicates a decrease and orange an increase. Eight families have paired onion completions. Nine have distinct weights.')
f,ax=make('Invalid interaction types    |    Share of events','Column percentages use invalid events within the group. Darker cells account for a larger share.',m=1,width=10,h=6.5)
f.subplots_adjust(left=.265,right=.95,top=.81,bottom=.14)
a=ax[0,0];z=read('type_by_group').pivot(index='kind',columns='group',values='count')[groups].fillna(0)
z=z.loc[z.H.sort_values(ascending=False).index]
v=z/z.sum()
a.imshow(v,cmap='Blues',vmin=0,vmax=.58,aspect='auto')
a.set_xticks(range(5),[f'{l}  ({int(n):,})' for l,n in zip(labels,z.sum())],fontsize=9)
a.set_yticks(range(len(z)),[i.replace('_',' ').capitalize() for i in z.index])
for i,j in np.ndindex(v.shape):
    x=v.iloc[i,j]
    a.text(j,i,'–' if not x else '<0.1%' if x<.001 else f'{x:.1%}',va='center',ha='center',color='white' if x>.31 else ink)
finish(f,'05_types','A dash marks zero recorded events. Counts are pooled within each group. Repeated actions by a single policy can dominate a column.')
f,ax=make('Interaction opportunities    |    ZSC mask','Observed hits are partitioned by the ZSC rule applied to the pre-action state. No policy was rerun with a different mask.',width=13,h=4.95)
mask=read('mask_summary').set_index(['scope','group'])
for a,(scope,key,title) in zip(ax.flat,[('actual','invalid_rate','Invalid / all hits'),('permitted','invalid_rate','Invalid / permitted hits'),('common100','standardized','Invalid / active steps¹')]):
    x=mask.loc[scope].loc[groups,key]
    a.barh(range(5),x,color=colors,height=.53)
    a.set_yticks(range(5),labels);a.invert_yaxis();a.grid(axis='x');a.xaxis.set_major_formatter(PercentFormatter(1,decimals=1 if key=='standardized' else 0))
    a.set_xlim(0,max(x)*1.31);a.set_title(title,loc='left')
    for i,y in enumerate(x):a.text(y+max(x)*.025,i,f'{y:.2%}',va='center',fontsize=9)
finish(f,'06_mask','¹ Ten permitted contexts with 100+ active steps in both H and R, weighted by human non-STAY exposure. Native sampling remains unchanged.')
f,ax=make('Task outcomes    |    Completion and counter exits','Rates condition on an observed end. A counter exit can be a handoff. Initial inventory, right censoring and unattempted tasks are excluded.',2)
for i,t in enumerate(tasks):
    z=sub[sub.task==t]
    points(ax[0,i],z,'completion_rate',titles[i]+'   ·   complete',True)
    points(ax[1,i],z,'abandonment_rate',titles[i]+'   ·   counter exit',True)
finish(f,'07_outcomes',caption)
