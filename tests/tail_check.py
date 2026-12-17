"""Inspect conspicuous tails without modifying any model, event, bin or metric."""
import argparse,csv,hashlib,json,math
from pathlib import Path as P
import numpy as np


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(b):
    res=b/'results'; shape=read(res/'shape_diagnostics.json'); manifest=res/'analysis_manifest.json'
    assert shape['analysis']==sha(manifest) and read(manifest)['complete']
    with (res/'metrics.csv').open(encoding='utf-8-sig') as f: metrics={(r['panel'],int(r['d'])):r for r in csv.DictReader(f)}
    output=dict(source=sha(res/'shape_diagnostics.json'),scope='Descriptive only; no threshold or fit changes',samples={})
    for si,s in enumerate(['qcd','w','top']):
        with np.load(b/'data'/s/'split.npz') as z: ids,tr,te=z['id'],z['train'],z['test']
        with np.load(res/'predictions'/(s+'.npz')) as z:
            np.testing.assert_array_equal(z['id'],ids[te]); a,p=z['truth'],z['pred']
        folds=np.zeros(len(ids),bool);folds[tr]=True
        # Only retain extrema of training features and five 1-D kinematic arrays.
        lo=np.full((2,1000),np.inf);hi=-lo
        rows=[];start=0
        for path in sorted((b/'data'/s).glob('[0-9][0-9][0-9][0-9].npz')):
            with np.load(path) as z:
                n=len(z['id']); ix=slice(start,start+n); np.testing.assert_array_equal(z['id'],ids[ix]);start+=n
                t=z['tau1'];rows.append(np.column_stack((t,z['tau2'],z['mass']/z['scalar_pt'],z['mass'],np.diff(z['offsets']))))
            x=np.load(b/'features'/s/(path.stem+'.npy'),mmap_mode='r')
            for group,keep in enumerate((folds[ix],folds[ix] & (t>0))):
                if keep.any():
                    v=x[keep];lo[group]=np.minimum(lo[group],v.min(axis=0));hi[group]=np.maximum(hi[group],v.max(axis=0))
        assert start==len(ids)
        vals=np.concatenate(rows);profiles={}; output['samples'][s]=profiles
        for j in range(3):
            panel='abcdefghi'[3*j+si];mask=np.isfinite(a[:,j]);truth=a[mask,j];rat=int(j==2)
            train=vals[tr];train=train[train[:,0]>0] if rat else train
            profiles[panel]=dict(train_min_tau1=float(train[:,0].min()),train_max_mass=float(train[:,3].max()),test_min_tau1=float(vals[te[mask],0].min()))
            for k,d in enumerate([3,6,7]):
                v=p[mask,j,k];e=v-truth; idx=int(np.argmax(abs(e))); row=int(te[mask][idx]); event=shape['panels'][panel]['d'+str(d)]['max_error_event']
                assert row==event['row'] and ids[row]==event['id'] and v[idx]==event['prediction']
                path=b/'features'/s/f'{row//512:04d}.npy'; x=np.load(path,mmap_mode='r')[row%512]
                with np.load(b/'models'/s/f'd{d}.npz') as m:
                    cols=m['columns']; terms=x[cols]*m['coef'][j];bias=m['intercept'][j]; dot=math.fsum([bias,*terms]); assert abs(dot-v[idx])<=event['bound']
                count=int(np.sum((x[cols]<lo[rat,cols]) | (x[cols]>hi[rat,cols])))
                stat=metrics[panel,d];assert round(float(stat['negative_rate'])*len(e))==sum(v<0)
                rank={key:float(np.mean(train[:,c]<=vals[row,c])) for c,key in enumerate(['tau1','tau2','mass_over_S','mass','multiplicity'])}
                total=float(e@e); above=np.sum(e**2*(abs(e)>np.percentile(abs(e),99)))
                record=dict(worst_id=str(int(ids[row])),worst_row=row,columns=len(cols),univariate_train_ranges_exceeded=count,
                            empirical_train_cdf=rank,abs_terms_sum=float(np.abs(terms).sum()+abs(bias)),
                            sse_worst_jet_fraction=float(e[idx]**2/total),sse_above_p99_abs_error_fraction=float(above/total),
                            lower_than_zero=int((v<0).sum()),higher_than_true_max=int((v>truth.max()).sum()),
                            max_abs_error=float(abs(e[idx])),abs_error_q50_q95_q99=np.percentile(abs(e),[50,95,99]).tolist(),
                            pred_min_max=[float(v.min()),float(v.max())])
                profiles[panel]['d'+str(d)]=record
                print(panel,d,record['worst_id'],count,round(record['sse_worst_jet_fraction'],5),flush=True)
    dest=res/'tail_check.json'
    if dest.exists(): assert read(dest)==output
    else:
        tmp=dest.with_suffix('.pending');tmp.write_text(json.dumps(output,indent=2,allow_nan=False));tmp.rename(dest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=P,required=True);check(p.parse_args().base)
