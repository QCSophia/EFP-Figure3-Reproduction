"""Independent pre-production validation on development jets, not the final review."""
from pathlib import Path as P
import numpy as np, json, hashlib
from independent_physics import graph_catalog,low_graphs,read_event,inspect_event
b=P('runs/stability'); manifest=json.loads(P('configs/graphs.json').read_text()); deg,_,_=graph_catalog(manifest,'.')
assert json.loads((b/'state/data_index.json').read_text())['fit_review']==0
out={}
for s in ('qcd','w','top'):
    sp=np.load(b/'data'/s/'split.npz'); te=sp['test']; pred=np.load(b/'results/predictions'/(s+'.npz'))
    assert np.array_equal(pred['id'],sp['id'][te])
    rows=[]
    for j in sorted(set(te)&set(range(0,10000,512))):
        tag='%04d'%(j//512); data=b/'data'/s/(tag+'.npz');a=np.load(data); k=int(np.where(te==j)[0][0]); assert a['id'][0]==pred['id'][k]
        row={key:a[key][0] for key in ('pt','y','phi','scalar_pt','mass','tau1','tau2')}
        info,z,D=inspect_event(read_event(data.with_suffix('.audit'),a['attempt'][0]),a['particles'][:a['offsets'][1]],row)
        col,ref=low_graphs(z,D,manifest); x=np.load(b/'features'/s/(tag+'.npy'),mmap_mode='r')[0];np.testing.assert_allclose(x[col],ref,atol=1e-10,rtol=1e-8)
        np.testing.assert_allclose(pred['truth'][k],[info['mass_over_scalar_pt'],info['tau2'],info['tau21']],atol=1e-10,rtol=1e-8)
        errors=[]
        for idx,d in enumerate([3,6,7]):
            m=np.load(b/'models'/s/f'd{d}.npz'); sel=np.flatnonzero((deg>0)&(deg<=d));assert np.array_equal(sel,m['columns'])
            y=m['coef'].astype(np.longdouble)@x[sel].astype(np.longdouble)+m['intercept']; delta=abs(y-pred['pred'][k,:,idx]);errors.append(float(max(delta)))
            np.testing.assert_allclose(y,pred['pred'][k,:,idx],atol=1e-6,rtol=1e-5)
        rows.append(dict(id=int(a['id'][0]),max_feature_error=float(max(abs(x[col]-ref))),max_replay_error=max(errors),truth_delta=info['abs_error']))
    assert len(rows)==5;out[s]=rows
    print(s,len(rows),'max replay',max(row['max_replay_error'] for row in rows))
files=['src/analyze.py','src/features.py','src/generate.cc','tests/independent_physics.py','tests/stability_gate.py','protocol.md','configs/run.json','configs/bins.json','runs/stability/state/data_index.json','runs/stability/results/analysis_manifest.json']
result=dict(rows=out,complete=True,hashes={p:hashlib.sha256(P(p).read_bytes()).hexdigest() for p in files}); dst=b/'state/gate.json'
if dst.exists():assert json.loads(dst.read_text())==result
else:
    temp=dst.with_suffix('.pending');temp.write_text(json.dumps(result,indent=2));temp.rename(dst)
