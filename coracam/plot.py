def make_plot(records,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    eps=min(r['epsilon'] for r in records);regimes=list(dict.fromkeys(r['regime'] for r in records));x=np.arange(len(regimes));fig,ax=plt.subplots(figsize=(8,4.5))
    maxbits=max(r['bits'] for r in records)
    choices=[('dense','Dense'),('oracle','Oracle page mass'),('quest_bound','Page box bound'),('adaptive','CORA adaptive')]
    for j,(mode,label) in enumerate(choices):
        vals=[]
        for reg in regimes:
            a=[r['payload_fraction'] for r in records if r['regime']==reg and r['epsilon']==eps and r['mode']==mode and (mode!='adaptive' or (r['bits']==maxbits and r['stride']==min(t['stride'] for t in records if t['mode']=='adaptive') and r['guard']==0))]
            vals.append(np.mean(a) if a else np.nan)
        ax.bar(x+(j-1.5)*.19,vals,.18,label=label)
    ax.set_xticks(x,regimes);ax.set_ylabel('Fraction of dense payload bytes');ax.set_ylim(0,1.08);ax.set_title(f'Page-granular retrieval, omitted mass target {eps:g}');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)
