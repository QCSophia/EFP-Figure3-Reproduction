"""Supplement the raw-event independent replay. No new fits, samples or saved feature copies."""
import argparse, hashlib, itertools, json, math, subprocess
from pathlib import Path
import numpy as np
import energyflow as ef
from independent_physics import require, angular_difference, read_event, massless_inputs, cluster, compare

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def match(a,b):
    require(a.shape==b.shape and len(a) in (1,2),'axis count')
    def diff(order):
        real=a[list(order)]
        return float(np.max(np.hypot(real[:,0]-b[:,0],angular_difference(real[:,1],b[:,1]))))
    err=min(map(diff,itertools.permutations(range(len(a)))))
    require(err<1e-9,'axis directions disagree: '+str(err));return err

def compare_one(sample,raw,pred,models,base,efps,exe):
    tag=raw['shard']; k=raw['test_position']; d=base/'data'/sample
    with np.load(d/(tag+'.npz')) as z:
        key=int(z['id'][0]);require(key==int(raw['id'])==int(pred['id'][k]),'ID mismatch')
        saved=z['particles'][:z['offsets'][1]]; t=z['tau1'][0],z['tau2'][0]
    params=' '.join(map(str,[len(saved),*saved.ravel()]))+'\n'
    rows=subprocess.run([exe],input=params,capture_output=True,text=True,check=True).stdout.splitlines()
    require(len(rows)==2,'probe output');axis=[];dt=[]
    for j,name in enumerate(('axis1_yphi','axes2_yphi')):
        out=np.asarray(rows[j].split(),float)
        dt.append(compare(out[0],t[j],'rerun subjettiness'))
        axis.append(match(out[1:].reshape(-1,2),np.asarray(raw[name])))
    parts,_=massless_inputs(read_event(d/(tag+'.audit'),key%10**9))
    jet=parts[cluster(parts)[0][1]]
    require(len(jet)==len(saved),'multiplicity')
    x=efps.compute(jet); archived=np.load(base/'features'/sample/(tag+'.npy'),mmap_mode='r')[0]
    delta=compare(x,archived,'EFPSet on independently reclustered raw jet')
    tests={}
    for i,m in enumerate(models):
        v=x[m['columns']]; old=archived[m['columns']]; coeff=m['coef']; bias=m['intercept']
        recomputed=np.array([math.fsum([b,*(v*c)]) for b,c in zip(bias,coeff)])
        ordinary=np.isfinite(pred['truth'][k]);observed=pred['pred'][k,:,i];
        propagation=abs(coeff)@abs(v-old); rounding=16*np.finfo(float).eps*(abs(coeff)@abs(old)+abs(bias))
        pdelta=compare(observed[ordinary],recomputed[ordinary],'raw replay', (propagation+rounding)[ordinary])
        tests[str([3,6,7][i])]=dict(max_abs=pdelta,max_prop=float(np.max(propagation)),max_round=float(np.max(rounding)),n=int(ordinary.sum()))
    print(sample,key,len(jet),max(axis),delta,tests['7']['max_abs'],flush=True)
    return dict(id=str(key),shard=tag,m=len(jet),max_axis_dr=axis,max_tau_delta=dt,max_feature_abs=delta,prediction=tests)

def main(base):
    ledger=base/'results/independent.json'; info=json.loads(ledger.read_text(encoding='utf8'));exe=Path('env/build/axes_probe.exe')
    require(info['checks_complete'] and not info['errors'],'run independent.py first')
    result=dict(ledger=sha(ledger),probe=sha(exe),mode='KT_Axes replay from saved constituents vs raw independent axes; EFPSet.compute on raw reclustered jets',samples={})
    efps=ef.EFPSet('d<=7',measure='hadr',beta=1,kappa=1,normed=True,coords='ptyphim');require(len(efps.specs)==1000,'basis')
    for sample,r in info['samples'].items():
        tests=[event for event in r['raw'] if event['partition']=='test'];require(len(tests)==(30 if info['stage']=='formal' else 5),'held-out count')
        models=[]
        for d in [3,6,7]:
            with np.load(base/'models'/sample/f'd{d}.npz') as m:models.append(dict(m))
        with np.load(base/'results/predictions'/(sample+'.npz')) as z:pred=dict(z)
        result['samples'][sample]=[compare_one(sample,a,pred,models,base,efps,exe) for a in tests]
    dst=base/'results/axes_and_efps.json'
    if dst.exists():require(json.loads(dst.read_text())==result,'saved audit differs')
    else:
        tmp=dst.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.rename(dst)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);main(ap.parse_args().base)
