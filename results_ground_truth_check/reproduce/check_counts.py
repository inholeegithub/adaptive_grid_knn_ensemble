"""Optional count reconciliation against the manuscript and previous Hybrid measurements."""
from collect import *
def check(root,repo):
    tex=(repo/'paper/cpc_scan_integrated.tex').read_text()
    baseline={}
    for field in ('real','complex'):
        lines=tex.split(r'\label{tab:'+field+'}')[1].split(r'\end{table}')[0]
        for line in lines.splitlines():
            cols=[c.strip() for c in line.split('&')]
            if len(cols)<9 or cols[4] not in ('K','R'): continue
            if cols[0]: n=int(cols[0])
            baseline[n,field,'Multi-'+('KNN' if cols[4]=='K' else 'RBF')]=int(cols[6])
    assert len(baseline)==48
    with (repo/'hybrid_reuse_summary.csv').open(encoding='utf-8-sig') as f:
        previous={(int(x['case']),x['mode'],x['model']):int(x['reuse_measurements']) for x in csv.DictReader(f)}
    rows=[]
    for (n,typ,model),paper in sorted(baseline.items()):
        counts=[json.loads((root/FOLDERS[mode]/f'case_{n:02d}'/f'{typ}_{model}.json').read_text())['summary']['measurements'] for mode in [1,2]]
        hybrid=previous[n,typ,model]
        row=dict(case=n,field=typ,model=model,manuscript=paper,hybrid_reuse=hybrid,validation=counts[0],measurement_only=counts[1],delta_from_paper=counts[0]-paper,delta_from_hybrid=counts[0]-hybrid)
        if paper!=counts[0] or counts[0]!=hybrid: print(n,typ,model,paper,hybrid,*counts)
        rows.append(row)
    csvout(root/'comparison'/'baseline_counts.csv',rows)
    print('paper, past hybrid, current validation, current no-truth',*[sum(row[k] for row in rows) for k in ('manuscript','hybrid_reuse','validation','measurement_only')])
if __name__=='__main__': check(Path(sys.argv[1]),Path(s.__file__).parent)
