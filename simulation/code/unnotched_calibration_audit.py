import json, math
from pathlib import Path
import greg_fit as g
T,R=g.load_tests(),g.load_runs()
stored=json.loads((Path(g.OUT)/'greg_fit.json').read_text())
rows=[]
for shape,record in stored['shapes'].items():
    p=g.Phi(R,0.,shape)
    for fit in ('peakfit','jointfit','curvefit'):
        ft,gf=(record[fit][item] for item in ('ft','GF'))
        residuals=[g.peak_model(p,d,stored['E_fit'],ft,gf)/T[0.,d]['Pmax']-1 for d in g.DEPTHS]
        if fit=='curvefit':
            assert all(abs(x-record['unnotched_prediction'][str(d)]['peak_err'])<1e-10 for d,x in zip(g.DEPTHS,residuals))
        finite = all(math.isfinite(value) for value in residuals)
        rows.append(dict(
            shape=shape,
            calibration=fit,
            bias=100*sum(residuals)/len(residuals) if finite else None,
            rms=100*math.sqrt(sum(x*x for x in residuals)/len(residuals)) if finite else None,
            error_percent={d: 100*x if math.isfinite(x) else None for d,x in zip(g.DEPTHS,residuals)},
        ))
(Path(g.OUT)/'unnotched_calibration_audit.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
for r in rows:
    print(r['shape'], r['calibration'], r['bias'], r['rms'])
