"""Plot scenario-level changes with paired generation-seed intervals."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from common import OUT, ROOT

data = pd.read_csv(OUT/'pilot/contrasts.csv')
data = data[(data.subset=='all')&(data.agent!='sp1-fcp2')]
colors = {'partner':'#a9580c','ego':'#00786c','team':'#243957'}
fig,axs = plt.subplots(1,3,figsize=(11,4.3),sharey=True)
fig.subplots_adjust(left=.18,right=.95,top=.73,bottom=.24,wspace=.14)
fig.text(.032,.9,'Who finishes the same pot task within 24 steps?',fontsize=17,weight='bold',color='#172f48')
fig.text(.032,.825,'Constrained minus original completion probability, in percentage points',fontsize=11,color='#46596b')
order = [('A','sp1'),('A','fcp2'),('B','sp1'),('B','fcp2')]
for ax,(metric,title) in zip(axs,[('partner','Partner first'),('ego','Ego first'),('team','Either player')]):
    ax.axvline(0,color='#8696a3',lw=1)
    ax.axhline(1.5,color='#d4dedf',lw=1)
    ax.set_title(title,color=colors[metric],fontsize=12,fontweight='bold',loc='left')
    for i,(task,name) in enumerate(order):
        row = data[(data.task==task)&(data.agent==name)&(data.metric==metric)].iloc[0]
        x,l,h = [100*row[k] for k in ('change','low','high')]
        ax.plot([l,h],[3-i]*2,color=colors[metric],lw=2)
        ax.scatter([x],[3-i],color=colors[metric],s=41,zorder=4)
        ax.text(h+.75,3-i,f'{x:.1f}',ha='left',va='center',color=colors[metric],fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=0.4))
    ax.set_xlim(-18,7)
    ax.set_ylim(-.45,3.45)
    ax.set_xticks([-15,-10,-5,0,5])
    ax.tick_params(length=0,pad=7,labelcolor='#364758')
    for sp in ax.spines.values():
        sp.set_visible(False)
axs[0].set_yticks([3,2,1,0],['Prep   ·   SP1','Prep   ·   FCP2','Serving   ·   SP1','Serving   ·   FCP2'])
fig.text(.032,.053,'468 preparation and 224 serving scenarios shared across egos. Bars show 95% intervals from 10,000 paired seed resamples.',fontsize=9.5,color='#46596b')
fig.savefig(ROOT/'reports/pilot.png',dpi=160)
