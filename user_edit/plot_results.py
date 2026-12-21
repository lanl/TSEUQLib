from run import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

COLORS = ['black','tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown']
STYLES = ['--','-','--','-.',':','-.','--']
MARKERS = ['o','s','^','D','v','P','X']
METRICS = ['Expected Value','Variance'] + (['Skewness'] if K_MAX >= 3 else []) + (['Kurtosis'] if K_MAX >= 4 else [])

def plot_results():
    PLOTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 13.5,
        'figure.facecolor': 'none', 'axes.facecolor': 'none',
        'savefig.facecolor': 'none', 'savefig.edgecolor': 'none',
        'savefig.transparent': True,
    })
    orders = [0,*TSE_ORDERS]
    prefixes = ['mcs' if n==0 else f'tseuq_order{n}' for n in orders]
    labels = ['MCS Analytical' if n==0 else f'HYPAD UQ — Order {n}' for n in orders]
    def load(suffix):
        return [pd.read_csv(RESULTS/f'{p}_{suffix}.csv') for p in prefixes]
    def save(fig,name):
        # Apply transparency consistently to every figure and axes.
        fig.patch.set_facecolor('none')
        for ax in fig.axes:
            ax.patch.set_facecolor('none')
        if name in ('Comparison_Statistical_Moments','Comparison_Absolute_Error_Radial','Comparison_PDF_CDF','Comparison_TSE_Prediction'):
            for j, ax in enumerate(fig.axes):
                ax.set_xlabel(ax.get_xlabel() + '\n(' + chr(97+j) + ')')
        fig.savefig(PLOTS / f'{name}.png', dpi=DPI,
                    transparent=True, facecolor='none', edgecolor='none',
                    bbox_inches='tight', pad_inches=0.15)
        plt.close(fig)
    def line(ax,x,y,n,markers=False):
        ax.plot(x,y,color=COLORS[n%len(COLORS)],ls=STYLES[n%len(STYLES)],lw=3.5 if n==0 else 1.8,label=labels[orders.index(n)],marker=MARKERS[n%len(MARKERS)] if markers else None,markevery=max(1,len(x)//15),ms=4)
    def legend(ax): ax.legend(loc='best',fontsize=10,framealpha=0,facecolor='none')
    stats=[d.sort_values('Coordinate').reset_index(drop=True) for d in load('statistics')]
    x=stats[0].Coordinate.to_numpy()*COORD_SCALE
    for d in stats[1:]:
        if len(d)!=len(x) or not np.allclose(d.Coordinate*COORD_SCALE,x): raise ValueError('Statistics evaluation coordinates do not match')
    units = [f'Expected Value ({VALUE_UNIT})' if VALUE_UNIT else 'Expected Value', f'Variance ({VALUE_UNIT}$^2$)' if VALUE_UNIT else 'Variance', 'Skewness', 'Kurtosis']
    scalar = len(x) == 1
    for error in (False,True):
        fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        for j,(ax,k) in enumerate(zip(axs.flat,METRICS)):
            ref=stats[0][k].to_numpy()
            if scalar:
                y = np.array([d[k].iloc[0] for d in stats[1:]])
                if error:
                    y = np.abs(y-ref[0])
                else:
                    ax.axhline(ref[0], color='black', ls='--', lw=3.5, label='MCS Analytical')
                ax.plot(list(TSE_ORDERS), y, color='tab:blue', lw=2, label='HYPAD UQ')
                ax.set_xticks(list(TSE_ORDERS))
            else:
                for n,d in zip(orders,stats):
                    if error and n==0: continue
                    y=d[k].to_numpy()
                    line(ax,x,np.abs(y-ref) if error else y,n)
            ax.set(xlabel='Taylor series order' if scalar else COORD_LABEL,
                   ylabel=units[j] if not error else units[j].replace(k,k+' Absolute Error'))
            ax.grid(False)
            if j==0: legend(ax)
        for ax in list(axs.flat)[len(METRICS):]: ax.set_visible(False)
        save(fig,'Comparison_Absolute_Error_Radial' if error else 'Comparison_Statistical_Moments')
    # PDF/CDF CSVs store native response units.
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    pdfs, cdfs = load('pdf'), load('cdf')
    limits = cdfs[:1] if PDF_CDF_MCS_RANGE else cdfs
    lo = min(d.Response.min() for d in limits)*PDF_CDF_SCALE
    hi = max(d.Response.max() for d in limits)*PDF_CDF_SCALE
    pad = max((hi-lo)*.03, 1e-12)
    lo, hi = lo-pad, hi+pad
    for n,d in zip(orders,pdfs):
        u = d.Response.to_numpy()*PDF_CDF_SCALE
        density = d.Density.to_numpy()/PDF_CDF_SCALE
        if n==0: axs[0].fill_between(u,density,color='gray',alpha=.1)
        line(axs[0],u,density,n)
    for n,d in zip(orders,cdfs):
        line(axs[1],d.Response*PDF_CDF_SCALE,d.Probability,n)
    axs[1].set_ylim(0,1)
    for ax,y in zip(axs,['PDF','Cumulative Probability']):
        ax.set(xlabel=PDF_CDF_LABEL,ylabel=y,xlim=(lo,hi))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        formatter=ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.xaxis.set_major_formatter(formatter)
        ax.tick_params(axis='both',colors='black')
        ax.xaxis.label.set_color('black')
        ax.yaxis.label.set_color('black')
    legend(axs[0]); save(fig,'Comparison_PDF_CDF')
    pred=load('predictions'); fig,axs=plt.subplots(1,len(PREDICTION_POINTS),figsize=(12,5.5),squeeze=False,layout='constrained')
    for j,ax in enumerate(axs.flat):
        a=pred[0][f'prediction_{j}'].to_numpy()*PDF_CDF_SCALE; low,high=a.min(),a.max(); xmin,xmax=low,high
        for n,d in zip(orders[1:],pred[1:]):
            b=d[f'prediction_{j}'].to_numpy()*PDF_CDF_SCALE; ax.scatter(a,b,s=5,alpha=.45,color=COLORS[n%len(COLORS)],label=labels[orders.index(n)]); low=min(low,b.min()); high=max(high,b.max())
        pad=.05*(high-low); low-=pad; high+=pad
        ax.plot([low,high],[low,high],color='black',label='Perfect agreement'); ax.set(xlabel='MCS '+PDF_CDF_LABEL,ylabel='HYPAD UQ '+PDF_CDF_LABEL,xlim=(xmin-.05*max(xmax-xmin,1e-12),xmax+.05*max(xmax-xmin,1e-12)),ylim=(low,high))
        if j==0: legend(ax)
    save(fig,'Comparison_TSE_Prediction')
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for ax, prefix, ylabel in zip(axs, ['S_', 'ST_'], ['First-order Sobol index', 'Total Sobol index']):
        for j, name in enumerate(NAMES):
            color = COLORS[1+j%(len(COLORS)-1)]
            label = '$'+PARAMETER_LABELS.get(name,name)+'$'
            if scalar:
                ax.axhline(stats[0][prefix+name].iloc[0], color=color, ls='--', lw=2)
                ax.plot(list(TSE_ORDERS), [d[prefix+name].iloc[0] for d in stats[1:]], color=color, lw=2, label=label)
                ax.set_xticks(list(TSE_ORDERS))
            else:
                ax.plot(x,stats[0][prefix+name],color=color,ls='--',lw=2)
                for n,d in zip(orders[1:],stats[1:]):
                    ax.plot(x,d[prefix+name],color=color,ls='-',alpha=.25+.75*n/MAX_TSE_ORDER,label=label if n==MAX_TSE_ORDER else '_nolegend_')
        ax.set(xlabel='Taylor series order' if scalar else COORD_LABEL,ylabel=ylabel)
    axs[0].plot([],[],color='black',ls='--',label='MCS Analytical')
    axs[0].plot([],[],color='black',ls='-',label='HYPAD UQ')
    legend(axs[0])
    save(fig, 'Comparison_Sobol')
    d=pd.read_csv(RESULTS/'remainder_error_details.csv',na_values='-'); d=d[np.isclose(d.Coordinate,REFERENCE_POINT)]
    for metric in ['Expected Value'] + [moment_name(k) for k in range(2, min(K_MAX,4)+1)]:
        fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained')
        for _,row in d[d.Metric==metric].sort_values('n').iterrows():
            n=int(row.n); m=np.arange(1,MAX_TSE_ORDER-n+1); y=np.array([abs(row['Reference error']-row[f'Remainder m={i}']) for i in m]); y[y<=0]=np.nan
            ax.plot(m,y,color=['black','tab:cyan','tab:orange','tab:green','tab:red'][n%5],ls=['-','--','-.',':','--'][n%5],marker=MARKERS[n%len(MARKERS)],label=fr'$Y_{n}$',lw=2)
        ax.set(xlabel='Remainder Order, $m$',ylabel='Absolute Remainder Prediction Error',yscale='log',xticks=range(1,MAX_TSE_ORDER+1)); ax.grid(True,which='both',alpha=.35); legend(ax); save(fig,'Remainder_'+metric.replace(' ','_'))

def main():
    plot_results()
    ref = pd.read_csv(RESULTS/'mcs_statistics.csv').set_index('Coordinate')
    fields = METRICS + [f'ST_{n}' for n in NAMES]
    for n in TSE_ORDERS:
        d = pd.read_csv(RESULTS/f'tseuq_order{n}_statistics.csv').set_index('Coordinate')
        err = (d[fields]-ref[fields]).abs().add_suffix(' Absolute Error')
        err.to_csv(RESULTS/f'tseuq_order{n}_absolute_errors.csv',float_format='%.10e')
    rem = pd.read_csv(RESULTS/'remainder_error_details.csv',na_values='-')
    cols = ['Coordinate','Metric','n']
    for m in range(1,MAX_TSE_ORDER+1):
        key = f'Absolute error m={m}'
        rem[key] = (rem['Reference error']-rem[f'Remainder m={m}']).abs()
        cols.append(key)
    rem[cols].to_csv(RESULTS/'remainder_absolute_errors.csv',index=False,float_format='%.10e',na_rep='-')
    out=PLOTS; tables=RESULTS
    out.mkdir(exist_ok=True); tables.mkdir(parents=True, exist_ok=True)
    rows=[]
    for n in [0, *TSE_ORDERS]:
        d=pd.read_csv(RESULTS/('mcs_statistics.csv' if n==0 else f'tseuq_order{n}_statistics.csv'))
        rows.append(d.iloc[np.argmin(abs(d.Coordinate-REFERENCE_POINT))])
    def table(name,fields,relative=False):
        with open(tables/name,'w') as f:
            f.write(r'\begin{tabular}{l' + 'r'*(len(TSE_ORDERS)+1) + r'}\toprule Metric & MCS & ' + ' & '.join(map(str,TSE_ORDERS)) + r'\\\midrule'+'\n')
            for key,label in fields:
                if key not in rows[0]: continue
                ref=rows[0][key]; errors=[abs(r[key]-ref) for r in rows[1:]]
                if relative:
                    errors=[100*e/abs(ref) if ref != 0 else np.nan for e in errors]
                f.write(label+' & '+f'{ref:.4g}'+' & '+' & '.join(f'{e:.4e}' if np.isfinite(e) else '--' for e in errors)+r'\\'+'\n')
            f.write(r'\bottomrule\end{tabular}')
    table('metrics_new.tex', [('Expected Value', f'Mean ({VALUE_UNIT})' if VALUE_UNIT else 'Mean'), ('Variance', f'Variance ({VALUE_UNIT}$^2$)' if VALUE_UNIT else 'Variance'), ('Skewness', 'Skewness'), ('Kurtosis', 'Kurtosis')], relative=True)
    (tables/'metrics_relative.tex').write_text((tables/'metrics_new.tex').read_text())
    table('sobol_new.tex',[(f'ST_{n}',r'$S_{T,'+PARAMETER_LABELS.get(n,n)+'}$') for n in NAMES])
    d=pd.read_csv(RESULTS/'remainder_error_details.csv',na_values='-'); d=d[np.isclose(d.Coordinate,REFERENCE_POINT)]
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,metric in zip(axs.flat,['Expected Value'] + [moment_name(k) for k in range(2, min(K_MAX,4)+1)]):
        for _,r in d[d.Metric==metric].iterrows():
            n=int(r.n); m=np.arange(1,MAX_TSE_ORDER-n+1); y=np.array([abs(r[f'Remainder m={i}']) for i in m]); y[y==0]=np.nan
            line,=ax.plot(m,y,marker='o',label=f'$Y_{n}$'); ax.plot(m,np.full(len(m),abs(r['Reference error'])),ls='--',color=line.get_color(),label='_nolegend_')
        ax.set(xlabel='Remainder order',ylabel=metric+' absolute error',yscale='log'); ax.grid(alpha=.2)
    axs.flat[0].legend(fontsize=10,loc='lower right');
    for j,ax in enumerate(axs.flat): ax.set_xlabel('Remainder order, $m$\n('+chr(97+j)+')')
    fig.savefig(out/'remainder_actual.png',dpi=300,transparent=True); plt.close(fig)
    if (RESULTS/'cpu_time_breakdown.csv').exists():
        plot_cpu_breakdown()
    if not (RESULTS/'cpu_time_breakdown.csv').exists():
        print('Run --benchmark-only to generate the new CPU plots.')

def plot_cpu_nodes(raw):
    # Extrapolate each repeat before taking medians; preparation occurs once.
    raw = raw.copy()
    raw['Estimated full mesh CPU (s)'] = (raw['UQ preparation'] +
        raw['UQ computation'] * N_TOTAL_NODES / raw['Evaluation points'])
    cpu = raw.groupby('Order')[['Evaluation points','Total UQ','Estimated full mesh CPU (s)']].median().reset_index()
    cpu = cpu.rename(columns={'Total UQ':'Measured nodal CPU (s)'})
    cpu['Total nodes'] = N_TOTAL_NODES
    cpu.to_csv(RESULTS/'cpu_time_all_nodes.csv',index=False,float_format='%.10e')
    print(cpu.to_string(index=False))

def plot_cpu_breakdown():
    PLOTS.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RESULTS/'cpu_time_repeats.csv')
    if N_TOTAL_NODES > 1:
        plot_cpu_nodes(raw)
    stages = ['UQ preparation','TSE construction','Expected value','Central moments','Sobol indices','Other loop overhead']
    # Stack stage times from the run nearest the median total for each order.
    selected = []
    for order, group in raw.groupby('Order'):
        median = group['Total UQ'].median()
        selected.append(group.loc[(group['Total UQ']-median).abs().idxmin()])
    selected = pd.DataFrame(selected)
    fig, ax = plt.subplots(figsize=(9,5), layout='constrained')
    bottom = np.zeros(len(selected))
    for stage in stages:
        values = selected[stage].to_numpy()
        ax.bar(selected.Order, values, bottom=bottom, label=stage)
        bottom += values
    ax.set(xlabel='Taylor series order', ylabel='CPU time (s)', xticks=selected.Order)
    ax.legend(fontsize=9)
    fig.savefig(PLOTS/'cpu_time_breakdown.png', dpi=DPI, transparent=True)
    plt.close(fig)

if __name__ == "__main__":
    main()
