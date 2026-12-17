"""Diagnostics for Figure 3 only. No refitting, cuts, or transformations of predictions."""
import argparse,csv,json,sys,math
from pathlib import Path as P
import numpy as np
from shards import CFG,read,save,require,sha
from pipeline import baseof,STAGES

def describe(stage):
    b=baseof(stage); path=b/'results'; hist=read(path/'histograms.json'); diag=read(path/'diagnostics.json'); manifest=read(path/'analysis_manifest.json')
    require(manifest['complete'] and all(sha(b/f)==h for f,h in manifest['outputs'].items()),'analysis checksum')
    with (path/'metrics.csv').open(encoding='utf-8-sig') as f:met={(r['panel'],int(r['d'])):r for r in csv.DictReader(f)}
    out={}
    for si,s in enumerate(CFG['keys']):
        with np.load(path/'predictions'/(s+'.npz')) as p:ids,y,pred=p['id'],p['truth'],p['pred']
        with np.load(b/'data'/s/'split.npz') as split:te=split['test'];np.testing.assert_array_equal(ids,split['id'][te])
        for j in range(3):
            panel='abcdefghi'[si+3*j];h=hist[panel];edges=np.asarray(h['edges']);mask=np.isfinite(y[:,j]);truth=y[mask,j];scores={}
            require(len(truth)==h['n'],'n inconsistent')
            for k,name in enumerate(['truth','d3','d6','d7']):
                a=truth if k==0 else pred[mask,j,k-1]; cnt=np.histogram(a,edges)[0]; np.testing.assert_array_equal(cnt,h['counts'][name]); peak=np.flatnonzero(cnt==max(cnt))
                percentiles=np.percentile(a,[0,1,5,25,50,75,95,99,100]); iqr=percentiles[5]-percentiles[3]
                scores[name]=dict(peak_bins=peak.tolist(),peak_centers=((edges[peak]+edges[peak+1])/2).tolist(),percentiles=percentiles.tolist(),iqr=float(iqr),sd=float(np.std(a)),under=h['under'][name],over=h['over'][name])
                if k==0:continue
                r=met[panel,int(name[-1])];err=a-truth;arg=int(np.argmax(abs(err))); idx=int(np.flatnonzero(mask)[arg]);row=int(te[idx]);shard,i=divmod(row,CFG['shard']);tag=f'{shard:04d}'
                with np.load(b/'data'/s/(tag+'.npz')) as data:
                    require(data['id'][i]==ids[idx],'bad tail event ID')
                    extreme=dict(id=int(ids[idx]),row=row,jet_pt=float(data['pt'][i]),mass=float(data['mass'][i]),S=float(data['scalar_pt'][i]),t1=float(data['tau1'][i]),t2=float(data['tau2'][i]),multiplicity=int(np.diff(data['offsets'])[i]),prediction=float(a[arg]),truth=float(truth[arg]))
                x=np.load(b/'features'/s/(tag+'.npy'),mmap_mode='r')[i]
                with np.load(b/'models'/s/(name+'.npz')) as m:
                    v=x[m['columns']]; c=m['coef'][j]; replay=math.fsum([*map(float,v*c),float(m['intercept'][j])]);extreme['replay']=replay
                    # Dot products with cancellation: check conservative forward error, never change prediction.
                    bound=4*len(v)*np.finfo(float).eps*(abs(v*c).sum()+abs(m['intercept'][j]))+1e-10
                    require(abs(replay-a[arg])<=bound,'extreme replay failed');extreme['bound']=float(bound)
                scores[name].update(max_error_event=extreme,iqr_ratio=float(iqr/scores['truth']['iqr']),q99_abs_error=float(np.percentile(abs(err),99)),max_error_share_sse=float(err[arg]**2/(err@err)),**{key:float(r[key]) for key in ('r_trim','r_full','rmse','ks','w1','outside_rate','negative_rate')})
            out[panel]=scores
    result=dict(stage=stage,percentile_levels=[0,1,5,25,50,75,95,99,100],panels=out,analysis=sha(path/'analysis_manifest.json'))
    target=path/'shape_diagnostics.json'
    if target.exists():require(read(target)==result,'different shape diagnostics')
    else:save(target,result)
    for k,t in out.items():print(k,*(round(t['d7'][x],6) for x in ['r_trim','r_full','ks','w1','iqr_ratio','max_error_share_sse']))
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=STAGES,required=True);describe(parser.parse_args().stage)
