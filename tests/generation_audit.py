"""Reconcile stdout, hard decays and unit-weight sample metadata for Figure 3."""
import argparse, hashlib, json, math, re, statistics
from collections import Counter
from pathlib import Path as P
import numpy as np


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inspect(base,s,index,cut):
    flows=Counter(); modes=Counter(); wchanges=[]; trials=[]; cutvars=[]; changes=[]; stored=[]; batch=[]; machine=[]; t1_zero=[]
    tags=sorted(t for t in index['shards'] if t.startswith(s+'/'))
    for k,tag in enumerate(tags):
        assert tag==f'{s}/{k:04d}'
        sh=index['shards'][tag]; paths=sh['generation']['files']; p=next(P(f) for f in paths if f.endswith('.log'))
        assert sha(p)==paths[p.as_posix()]; text=p.read_text(errors='replace')
        seed=sh['seed']; assert text.count(f'PYTHIA 8226 Tune:pp=14 Tune:ee=7 increaseMaximum=1 seed={seed}\n')==1
        decays=[tuple(map(int,m)) for m in re.findall(r'^DECAY (-?\d+) -> (-?\d+) (-?\d+)$',text,re.M)]
        expected=dict(qcd=[],w=[-24,24],top=[-24,-6,6,24])[s]; assert sorted(a for a,b,c in decays)==expected
        for a,b,c in decays:
            sign=1 if a>0 else -1
            if abs(a)==24:assert b*sign in (2,4) and c*sign in (-1,-3,-5)
            else:assert b*sign==24 and c*sign in (1,3,5)
            modes[f'{a} -> {b} {c}']+=1
        counter=json.loads(re.findall(r'^CUTFLOW (.*)$',text,re.M)[0]);flows.update(counter)
        codes={int(key[5:]):v for key,v in counter.items() if key.startswith('code_')}
        assert sum(codes.values())==counter['generated'] and counter['next_failed']==counter['attempts']-counter['generated']
        assert codes.keys()<=dict(qcd={111,112,113,114,115,116,121,122,123,124},w={233},top={601,602})[s]
        assert counter['hadronic_pairs']==(0 if s=='qcd' else counter['generated'])
        assert counter['selected']==sh['generation']['count'] and counter['nonfinite']==0
        row=re.search(r'^CHECK min_pTHat_GeV=(\S+) min_cut_pt_GeV=(\S+) max_tau_abs_diff=(\S+)',text,re.M)
        trials.append(float(row[1]));cutvars.append(float(row[2]));machine.append(float(row[3]));assert cutvars[-1]>=400-1e-8
        factors=list(map(float,re.findall(r'^ PYTHIA Maximum for .*? increased by factor (\S+) to ',text,re.M)))
        assert len(factors)==text.count('PYTHIA Maximum for ');changes+=factors
        wchanges.append(bool(factors))
        with np.load(base/'data'/(tag+'.npz')) as z:
            assert np.all(z['weight']==1) and np.all(z['id']//10**9==seed)
            ratio=z['scalar_pt']/z['pt'];assert np.min(ratio)>=1-1e-12
            invalid=z['tau1']==0
            assert invalid.sum()==counter['zero_tau1']
            t1_zero.extend({'id':str(j),'mass_GeV':float(m),'constituents':int(n)} for j,m,n in zip(z['id'][invalid],z['mass'][invalid],np.diff(z['offsets'])[invalid]))
            stored.append(np.column_stack((ratio,z['mass']/z['scalar_pt'],z['mass']/z['pt'])))
            batch.append((counter['selected'],counter['generated'],float(z['mass'].mean()),float(z['pt'].mean()),float(z['tau2'].mean())))
    assert dict(flows)==cut['cutflow'] and len(changes)==index['statistics'][s]['max_changes']
    a=np.concatenate(stored); stats={}; q=[0,5,50,95,99,100]
    for key,idx in [('maximum_increased',True),('no_increase',False)]:
        subset=np.asarray(batch)[np.asarray(wchanges)==idx]
        if len(subset):
            n=subset[:,0]; stats[key]=dict(shards=len(n),selected=int(n.sum()),acceptance=n.sum()/subset[:,1].sum(),mean_mass_pt_tau2=np.average(subset[:,2:],weights=n,axis=0).tolist())
    return dict(logs=len(tags),decays_first_success_per_shard=dict(modes),min_pTHat_GeV=min(trials),min_cut_GeV=min(cutvars),tau_error_max=max(machine),unit_weights=flows['selected'],zero_tau1=t1_zero,levels=q,S_over_pt=np.percentile(a[:,0],q).tolist(),mass_S=np.percentile(a[:,1],q).tolist(),mass_vector=np.percentile(a[:,2],q).tolist(),max_increases=len(changes),factors_as_printed=np.percentile(changes,q).tolist() if changes else [],descriptive_by_maximum=stats)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=P,required=True); b=ap.parse_args().base
    i=load(b/'state/data_index.json');cut=load(b/'results/cutflow.json');out={}
    for s in ('qcd','w','top'):
        out[s]=inspect(b,s,i,cut[s]); print(s,out[s]['logs'],out[s]['max_increases'],out[s]['min_cut_GeV'],len(out[s]['zero_tau1']))
    p=b/'results/generator_checks.json'
    if p.exists():assert load(p)==out
    else:
        tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(out,indent=2,allow_nan=False));tmp.rename(p)
