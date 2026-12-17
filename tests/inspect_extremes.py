"""Post-test diagnostic, not a new fit or outcome: verify tails from persisted constituents."""
import json, math, hashlib
from pathlib import Path as P
import numpy as np
import energyflow as ef
from independent_physics import angular_difference, cluster, coordinates, p4


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert __debug__ and P('state/stage.json').is_file()
    manifest=P('results/analysis_manifest.json')
    assert digest(manifest)==json.loads(P('state/stage.json').read_text())['hashes'][manifest.as_posix()]
    record=json.loads(manifest.read_text());assert record['complete']
    efps=ef.EFPSet('d<=7',measure='hadr',beta=1,kappa=1,normed=True,coords='ptyphim')
    out=dict(analysis=digest(manifest),scope='Post-test diagnostic only. Fixed d<=7, unchanged samples, models and metrics. Not a second test or a source of cuts.',samples={})
    for s in ['qcd','w','top']:
        paths=[P(f'results/predictions/{s}.npz'),P(f'models/{s}/d7.npz'),P(f'data/{s}/split.npz')]
        for p in paths:assert digest(p)==record['inputs' if p.parts[0]=='data' else 'outputs'][p.as_posix()]
        with np.load(paths[0]) as a, np.load(paths[1]) as model, np.load(paths[2]) as split:
            y=a['truth'];pred=a['pred'];assert np.isfinite(y).all() and np.isfinite(pred).all()
            ids=a['id'];test=split['test'];np.testing.assert_array_equal(ids,split['id'][test]);cols=model['columns'];coef=model['coef'];bias=model['intercept']
        ratio=np.column_stack((y[:,2],pred[:,2,:]));w=np.diff(np.percentile(ratio,[5,95],axis=0),axis=0)[0]
        rr=dict(order=['truth','d3','d6','d7'],above_one=(ratio>1).sum(0).tolist(),below_zero=(ratio<0).sum(0).tolist(),
                width_q95_minus_q05=w.tolist(),width_relative=(w/w[0]).tolist(),checks={});out['samples'][s]=rr
        cases=dict(zip(['worst_mass','worst_tau2','worst_tau21'],abs(pred[:,:,2]-y).argmax(0)))
        cases['largest_true_tau21']=y[:,2].argmax()
        for name,i in cases.items():
            row=int(test[i]);shard,k=divmod(row,512);d=P(f'data/{s}/{shard:04d}.npz');f=P(f'features/{s}/{shard:04d}.npy')
            for p in (d,f):assert digest(p)==record['inputs'][p.as_posix()]
            with np.load(d) as z:
                assert z['id'][k]==ids[i];a,b=z['offsets'][k:k+2];jet=z['particles'][a:b];t1=z['tau1'][k];t2=z['tau2'][k]
            pt,rap,az=jet.T;S=math.fsum(pt);summed=tuple(map(math.fsum,p4(jet).T));axes1=[coordinates(summed)[1:]];axes2=cluster(jet,exclusive=True)
            def tau(axes):return math.fsum(pt*np.min([np.hypot(rap-u,angular_difference(az,v)) for u,v in axes],axis=0))/S
            u,v=tau(axes1),tau(axes2);np.testing.assert_allclose([u,v,v/u],[t1,t2,y[i,2]],rtol=1e-8,atol=1e-10)
            dy=rap[:,None]-rap;dp=angular_difference(az[:,None],az)
            m=math.sqrt(2*pt@(np.sinh(dy/2)**2+np.sin(dp/2)**2)@pt)
            np.testing.assert_allclose([m/S,v,v/u],y[i],rtol=1e-8,atol=1e-10)
            x=efps.compute(jet);old=np.load(f,mmap_mode='r')[k];np.testing.assert_allclose(x,old,rtol=1e-8,atol=1e-10)
            new=np.array([math.fsum([intercept,*(c*x[cols])]) for c,intercept in zip(coef,bias)])
            delta=abs(new-pred[i,:,2]);bound=1e-10+1e-8*abs(new)+abs(coef)@abs(x[cols]-old[cols])+16*np.finfo(float).eps*(abs(coef)@abs(old[cols])+abs(bias))
            assert np.all(delta<=bound)
            rec=dict(id=str(ids[i]),row=row,multiplicity=len(jet),tau1=u,tau2=v,mass=m,axis1=axes1,axes2=axes2.tolist(),
                     truth=y[i].tolist(),archived=pred[i,:,2].tolist(),recomputed=new.tolist(),max_observable_abs=float(max(abs(np.array([m/S,v,v/u])-y[i]))),
                     max_feature_abs=float(max(abs(x-old))),max_pred_abs=float(max(delta)))
            rr['checks'][name]=rec;print(s,name,rec['id'],len(jet),rec['max_feature_abs'],rec['max_pred_abs'],flush=True)
    path=P('results/extreme_replay.json');txt=json.dumps(out,indent=2,allow_nan=False)+'\n'
    if path.exists():assert json.loads(path.read_text())==out
    else:
        temp=path.with_suffix('.pending')
        with temp.open('x',encoding='utf8') as h:h.write(txt)
        temp.rename(path)
if __name__=='__main__':main()
