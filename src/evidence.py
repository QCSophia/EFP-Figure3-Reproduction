"""Read-only chain verification and compact, reproducible index of generated artifacts."""
import argparse,csv,json,re,sys
from collections import Counter
from pathlib import Path as P
import numpy as np
from pipeline import baseof,jobs,signatures,plan,STAGES,KEYS,usage,guard
from shards import CFG,read,require,hashes,sha,save,fingerprint

def audit(stage):
    b=baseof(stage); state=b/'state'; lock=read(state/'lock.json');sig=signatures(); n=CFG['stages'][stage]
    require(lock['signatures']==sig and lock['bins']==sha('configs/bins.json') and lock['seeds']==list(map(list,jobs(stage))),'lock mismatch')
    index={}; warn={}; allids=[]; fit=read(b/'results/analysis_manifest.json');cut=read(b/'results/cutflow.json')
    for phase in ('generation','features'):
        rec, todo=plan(stage,phase,sig); require(not todo,'unfinished '+phase)
        for m in rec:
            sample,i=m['sample'],m['shard'];tag=f'{sample}/{i:04d}'
            index.setdefault(tag,{})[phase]={'marker':sha(state/phase/(tag+'.json')),'key':m['key'],'files':m['hashes'],'count':m['count']}
            if phase=='generation':
                index[tag]['seed']=m['seed']; index[tag]['attempts']=m['cutflow']['attempts']
                log=next(P(k) for k in m['hashes'] if k.endswith('.log')); text=log.read_text(errors='replace'); sid=m['seed']
                require(f'increaseMaximum=1 seed={sid}' in text and 'PYTHIA 8226' in text and 'rc=0' in text,'log consistency')
                w=warn.setdefault(sample,dict(messages=Counter(),max_changes=0,after_init=0,shards_with_change=0,max_tau_delta=0.,min_cut_GeV=1e9))
                for count,msg in re.findall(r'(?m)^ *[|] +([0-9]+) +((?:Warning|Abort|Error) in [^|]+)[|]',text):w['messages'][msg.strip()]+=int(count)
                cnt=text.count('PYTHIA Maximum for ');w['max_changes']+=cnt;w['after_init']+=text.split('PYTHIA 8226')[-1].count('PYTHIA Maximum for ');w['shards_with_change']+=int(cnt>0)
                match=re.search(r'CHECK min_pTHat_GeV=([^ ]+) min_cut_pt_GeV=([^ ]+) max_tau_abs_diff=([^\s]+)',text)
                w['max_tau_delta']=max(w['max_tau_delta'],float(match[3]));w['min_cut_GeV']=min(w['min_cut_GeV'],float(match[2]))
            else:
                require(m['input_sha256']==sha(b/'data'/(tag+'.npz')),'stale features')
    for j,s in enumerate(KEYS):
        sp=b/'data'/s/'split.npz'; require(sha(sp)==cut[s]['split_sha256'],'changed split')
        with np.load(sp) as a:
            ids=a['id']; perm=np.random.default_rng(cut[s]['split_seed']).permutation(n)
            np.testing.assert_array_equal(perm,np.r_[a['train'],a['test']]);require(len(set(ids))==n and len(ids)==n,'duplicate ids');allids.append(ids)
            with np.load(b/'results/predictions'/(s+'.npz')) as pred:np.testing.assert_array_equal(ids[a['test']],pred['id'])
        tags=sorted(t for t in index if t.startswith(s+'/'));require(sum(index[t]['generation']['count'] for t in tags)==n,'count')
        require(all(index[t]['generation']['count']==index[t]['features']['count'] for t in tags),'shard mismatch')
        require(len(set(index[t]['seed'] for t in tags))==len(tags),'duplicated stream')
    require(len(set(np.concatenate(allids)))==n*3,'duplicate event ids across samples')
    require(fit['complete'] and fit['inputs']['code']==sha('src/analyze.py'),'analysis incomplete or changed')
    require(all(sha(b/f)==v for f,v in fit['outputs'].items()),'analysis outputs modified')
    for f,v in fit['inputs'].items():
        if '/' in f:require(sha(b/f)==v,'fit inputs changed')
    with (b/'results/panel_status.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    require(len(rows)==27 and all(r['execution']=='complete' for r in rows),'incomplete status')
    data=dict(stage=stage,classes=KEYS,n_each=n,shards=index,statistics=warn,metadata=hashes([state/'lock.json',state/'reference.json',b/'results/cutflow.json',b/'results/analysis_manifest.json',*[b/'data'/s/'split.npz' for s in KEYS]]),fit_review=fit['review'])
    path=state/'data_index.json'
    if path.exists():require(read(path)==data,'changed index')
    else:save(path,data)
    print(stage,'verified',len(index),'shards',n*3,'selected',fit['review'],'solver/result flags',guard(usage(),10**8))
    for s in KEYS:print(s,{k:v for k,v in warn[s].items() if k!='messages'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=STAGES+['all'],default='all');a=p.parse_args()
    for st in (STAGES if a.stage=='all' else [a.stage]):audit(st)
