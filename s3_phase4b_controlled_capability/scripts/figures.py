from audit import *
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bccbd3','text.color':'#173148','axes.titlecolor':'#173148','axes.labelcolor':'#173148','xtick.color':'#36516a','ytick.color':'#36516a'})
colors=['#577183','#c36429','#126da0','#1e8779']
def page(i,title,sub,source,extra,cols=2):
    fig,axs=plt.subplots(1,cols,figsize=(11.5,5.2),squeeze=False)
    fig.subplots_adjust(left=.12,right=.965,top=.75,bottom=.24,wspace=.34)
    fig.text(.04,.9,f'{i:02d}    {title}',fontsize=17,weight='bold')
    fig.text(.04,.83,sub)
    fig.text(.04,.106,extra,fontsize=9)
    fig.text(.04,.05,'Coordination Ring   /   400 steps   /   bias10_final   •   results/'+source,fontsize=9,color='#4b6679')
    return axs[0]
def save(i):
    plt.savefig(P/f'figures/{i:02d}.png',dpi=165)
    plt.close()
def draw(ax,d,labels,title,unit,zero=False):
    for j,(_,r) in enumerate(d.iterrows()):
        c=colors[j%4]
        ax.plot([r.low,r.high],[j,j],color=c,lw=2)
        ax.scatter(r['mean'],j,color=c,s=35,zorder=4)
    ax.set_yticks(range(len(d)),labels)
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.set_xlabel(unit)
    ax.invert_yaxis()
    ax.margins(y=.13,x=.12)
    ax.grid(axis='x',alpha=.2)
    if zero:ax.axvline(0,color='#647783',lw=.8)
    else:ax.set_xlim(left=0)
    ax.tick_params(axis='y',length=0)
base_note='10 paired seeds × both seats = 20 episodes per cell. Points show means with 95% seed bootstrap intervals (10,000 draws).'
g=pd.read_csv(P/'results/validation/intervention_grid.csv')
ax=page(1,'Execution layer   /   one policy, four fixed settings','Native masked proposal   →   check cargo, facing and pot   →   eligible INTERACT becomes STAY with probability p','validation/intervention_grid.csv','40 validation episodes per row. Fixed design probabilities per eligible proposal, no sampling interval. Delivery is untouched.',1)[0]
ax.axis('off')
t=ax.table(cellText=[[k,f'{a:.0%}',f'{b:.0%}',int(40*(u+v)+.5)] for k,a,b,u,v in zip(g.condition,g.pA,g.pB,g.Aproposal,g.Bproposal)],colLabels=['Condition','Onion placement','Soup pickup','Observed proposals (A+B)'],loc='center',cellLoc='center')
t.scale(1,2)
for (i,j),c in t.get_celld().items():
    c.set_edgecolor('white');c.set_facecolor('#153750' if not i else ['#edf3f6','#fbeee4','#e7f3fc','#e4f3ef'][i-1])
    if not i:c.get_text().set_color('white')
save(1)
for i,title,sub,stage,metrics in [
(2,'Intervention exposure','Pilot   •   Every suppression inserts one STAY. Rate denominator includes both eligible task types.','pilot',[('cost','Suppressed actions','steps / episode'),('rate','All eligible proposals','suppressed / proposed')]),
(3,'Execution profiles under validation','References   •   Successful station transitions per eligible facing step. Repeated opportunities count separately.','validation',[('Asuccess','Onion placement','success / opportunity'),('Bsuccess','Soup pickup','success / opportunity')]),
(4,'Partner progress across both restrictions','Pilot   •   P1 directly limits placement, P2 limits pickup, P3 limits both. Other effects are indirect.','pilot',[('PA','Partner placements','events / episode'),('PB','Partner pickups','events / episode')]),
(5,'Sparse team return','Pilot   •   Native points per episode, including zero returns.','pilot',[('reward','Team return','points / episode')]),
(7,'Ego task allocation','Pilot   •   Counts reflect successful transitions. Attempted interactions alone receive no credit.','pilot',[('EA','Ego placements','events / episode'),('EB','Ego pickups','events / episode'),('ED','Ego deliveries','events / episode')]),
(9,'Verified handoffs and team progress','Pilot   •   Partner places on counter, Ego takes that object and advances it before another drop.','pilot',[('partner_verified','Partner to Ego','verified / episode'),('teamA','Team placements','events / episode'),('teamB','Team pickups','events / episode')])]:
    d=pd.read_csv(P/f'results/{stage}/stats.csv')
    axes=page(i,title,sub,stage+'/stats.csv',base_note,len(metrics))
    for ax,(m,name,u) in zip(axes,metrics):
        f=d[d.metric==m].copy()
        labels=[a.replace('bias4_final','bias4').upper()+' '+k+(f'  ({int(v)})' if pd.notna(v) else '') for a,k,v in zip(f.agent,f.condition,f.denominator)]
        draw(ax,f,labels,name,u)
    save(i)
d=pd.read_csv(P/'results/pilot/differences.csv').query('metric=="reward"')
axes=page(6,'Reward drop from the native partner','Pilot   •   Positive values mean worse performance than P0.','pilot/differences.csv',base_note)
for ax,r in zip(axes,egos):
    f=d[(d.agent==r)&(d.contrast.str.len()==2)]
    draw(ax,f,['P0 − P1','P0 − P2','P0 − P3'],r.upper(),'paired return drop',True)
save(6)
ax=page(10,'Sensitivity to placement versus pickup limits','Pilot   •   D1 − D2 equals P2 return minus P1 return. Interaction subtracts FCP2 sensitivity from SP1.','pilot/differences.csv',base_note,1)[0]
draw(ax,d[d.contrast=='D1-D2'],['SP1','FCP2','Interaction'],'Local constraint contrast','return difference in points',True)
save(10)
f=pd.read_csv(P/'results/pilot/choice_ci.csv')
axes=page(8,'Ego response when both tasks are feasible','Pilot   •   First effective event within 20 steps. Common weights per condition in brackets. No progress remains in denominator.','pilot/choice_ci.csv',base_note,3)
for ax,k,name in zip(axes,['A','B','none'],['Placement','Pickup','Neither']):
    z=f[(f.metric==k)&(f.condition!='P1-P2')]
    draw(ax,z,[f'{a.upper()} {b} ({int(c)})' for a,b,c in zip(z.agent,z.condition,z.weight)],name,'weighted probability')
save(8)
