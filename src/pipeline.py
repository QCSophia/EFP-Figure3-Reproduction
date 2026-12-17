"""Single scheduler for EFP_Fig3. Commands and all artifacts are project relative."""
import argparse, concurrent.futures as cf, contextlib, csv, msvcrt, os, psutil, sys, threading, time, traceback, uuid, subprocess
from collections import Counter
from pathlib import Path as P
import numpy as np
from shards import (CFG, EXE, XML, atomic, check, feature, fingerprint, generate, hashes, now, read, require, save, sha)
STAGES=list(CFG['stages']); KEYS=CFG['keys']; CHUNK=CFG['shard']
ROOT=P(__file__).resolve().parents[1]
def baseof(stage):return P('.') if stage=='formal' else P('runs')/stage
def jobs(stage):
    size=CFG['stages'][stage]
    for i in range((size+CHUNK-1)//CHUNK):
        for j,s in enumerate(KEYS):
            seed=CFG['seed_start'][j]+STAGES.index(stage)*CFG['stage_interval']+i
            yield s,i,min(CHUNK,size-i*CHUNK),seed

def signatures():
    g=hashes(['protocol.md','configs/run.json','src/shards.py',EXE,'src/generate.cc','env/build.py','env/requirements.lock',*[f'configs/{s}.cmnd' for s in KEYS]])
    g['xmldoc']=fingerprint(hashes(sorted(XML.glob('*.xml'))))
    f=hashes(['src/features.py','src/efp_kernel.cc','src/efp_kernel.dll','configs/graphs.json','env/requirements.lock'])
    return dict(generation=g,features=f)

def usage():
    return sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())

def guard(size,more):
    free=psutil.disk_usage('.').free
    require(size+more<CFG['hard_bytes'] and free>more+2_000_000_000,'Projected disk limit; no new large writes')
    if size+more>=CFG['soft_bytes']:print('WARNING soft storage budget',size,more,flush=True)
    return {'project_bytes':size,'disk_free':free,'reserve':more}

def monitor(log,stop,peak):
    proc=psutil.Process(); last=0
    with log.open('x') as f:
        while not stop.is_set():
            rss=0; kids=proc.children(recursive=True)
            for p in [proc,*kids]:
                try:rss+=p.memory_info().rss
                except psutil.Error:pass
            avail=psutil.virtual_memory().available
            peak['rss_max']=max(peak.get('rss_max',0),rss);peak['free_min']=min(peak.get('free_min',10**12),avail)
            if time.monotonic()-last>=20 or not last:
                last=time.monotonic();print(now(),len(kids),rss,avail,psutil.disk_usage('.').free,file=f,flush=True)
            if rss>CFG['memory_bytes'] or avail<CFG['minimum_system_free']:peak['memory_warning']=True
            stop.wait(1)

def plan(stage,phase,sig):
    base=baseof(stage); result=[]; todo=[]; seeds=set()
    for s,i,n,seed in jobs(stage):
        require(seed not in seeds and 0<seed<=900000000,'Invalid seed'); seeds.add(seed)
        name=f'{i:04d}'; marker=base/'state'/phase/s/(name+'.json')
        key=fingerprint([stage,s,i,n,seed,sig[phase],None if phase=='generation' else sha(base/'data'/s/(name+'.npz'))])
        if marker.exists():result.append(check(marker,key))
        else:todo.append((s,i,n,seed,key))
    return result,todo

def run_phase(stage,phase,sig,workers,logdir,peak,verify=False):
    base=baseof(stage); records,todo=plan(stage,phase,sig); total=len(todo)+len(records)
    print(now(),stage,phase,'reused',len(records),'remaining',len(todo),flush=True)
    if verify:require(not todo,'Missing '+phase)
    if not todo:return records
    start=time.perf_counter(); initial=len(records); last=0; pending={}; seq=iter(todo); done_n=0
    size=usage(); space=guard(size,2_000_000_000+sum(n*16000 for _,_,n,_,_ in todo)); saved=0
    pooltype=cf.ThreadPoolExecutor if phase=='generation' else cf.ProcessPoolExecutor
    with pooltype(max_workers=workers) as pool:
        while len(records)<total:
            if len(records)-initial>=saved+32:
                size=usage(); saved=len(records)-initial
                space=guard(size,1_000_000_000+max(1,total-len(records))*CHUNK*16000)
            while len(pending)<workers:
                if peak.get('memory_warning'):
                    if pending:break
                    require(psutil.virtual_memory().available>CFG['minimum_system_free'],'Memory low; resume at lower concurrency')
                    workers=max(1,workers//2); peak.pop('memory_warning',None)
                item=next(seq,None)
                if item is None:break
                s,i,n,seed,key=item
                if phase=='generation':f=pool.submit(generate,base,s,i,n,seed,key,logdir)
                else:f=pool.submit(feature,base,s,i,n,key)
                pending[f]=item
            require(pending,'No progress possible')
            for f in cf.wait(pending,return_when=cf.FIRST_COMPLETED).done:
                s,i,n,seed,key=pending.pop(f); records.append(f.result()); done_n+=n
            if time.perf_counter()-last>20 or len(records)==total:
                last=time.perf_counter(); elapsed=last-start
                info=dict(stage=stage,phase=phase,updated=now(),completed_shards=len(records),total_shards=total,selected=dict(Counter({s:sum(m['count'] for m in records if m['sample']==s) for s in KEYS})),pid=os.getpid(),workers=workers,rate=done_n/elapsed,eta_seconds=(total-len(records))*CHUNK*elapsed/done_n,elapsed=elapsed,**space,**peak)
                save('state/progress.json',info,True); print(info,flush=True)
    return records

def split(stage,records):
    base=baseof(stage); size=CFG['stages'][stage]; checks=[]; summary={}; allids=[]
    for s in KEYS:
        root=base/'data'/s; jets=[]; counts=[]; flow=Counter(); mass=[]; pt=[]; vals=[]; scalar=[]; y=[]
        rr=sorted([r for r in records if r['sample']==s],key=lambda r:r['shard'])
        for m in rr:
            path=root/('%04d.npz'%m['shard']); flow.update(m['cutflow'])
            with np.load(path) as a:
                require(m['count']==len(a['id']) and (a['id']==m['seed']*10**9+a['attempt']).all(),'Seed / index mismatch')
                jets.append(a['id']);counts.append(np.diff(a['offsets']));mass.append(a['mass']);pt.append(a['pt']);scalar.append(a['scalar_pt']);y.append(a['y']);vals.append(a['tau1'])
        ids=np.concatenate(jets);allids.append(ids);lens=np.concatenate(counts)
        require(len(ids)==size and flow['selected']==size and len(set(ids))==size,'Bad event count')
        if s!='qcd':require(flow['generated']==flow['hadronic_pairs'],'W decays')
        seed=CFG['split_seed'] if stage=='formal' else CFG['development_split_seeds'][STAGES.index(stage)]
        perm=np.random.Generator(np.random.PCG64(seed)).permutation(size).astype(np.int64);tr,te=perm[:3*size//4],perm[3*size//4:]
        sp=root/'split.npz'; data=dict(train=tr,test=te,id=ids)
        if sp.exists():
            with np.load(sp) as old:require(all(np.array_equal(old[k],v) for k,v in data.items()),'Different split')
        else:atomic(sp,lambda f:np.savez(f,**data))
        require(not np.intersect1d(ids[tr],ids[te]).size,'Leakage')
        def q(a):return np.percentile(np.concatenate(a),[0,5,50,95,99,100]).tolist()
        summary[s]=dict(cutflow=dict(flow),split_seed=seed,train=len(tr),test=len(te),split_sha256=sha(sp),id_sha256=fingerprint(ids.tolist()),source_hash=fingerprint([m['hashes'] for m in rr]),acceptance=size/flow['generated'],quantiles=[0,5,50,95,99,100],multiplicity=q(counts),mean_mult=float(lens.mean()),mass_GeV=q(mass),pt_GeV=q(pt),scalar_pt_GeV=q(scalar),jet_y=q(y),tau1=q(vals),generation_seconds=sum(r['seconds'] for r in rr))
    require(len(np.unique(np.concatenate(allids)))==3*size,'Duplicate ID')
    cf_path=base/'results/cutflow.json'
    if cf_path.exists():require(read(cf_path)==summary,'Different cutflow or split')
    else:save(cf_path,summary)
    return summary

def reference(stage):
    from features import Engine
    engine=Engine();base=baseof(stage); path=base/'state/reference.json'; out={}
    for s in KEYS:
        with np.load(base/'data'/s/'0000.npz') as data:
            offsets=data['offsets']; j=int(np.argsort(np.diff(offsets))[len(offsets)//3]); jet=data['particles'][offsets[j]:offsets[j+1]]
            y=np.load(base/'features'/s/'0000.npy',mmap_mode='r')[j]; expected=engine.efps.compute(jet)
            np.testing.assert_allclose(y,expected,rtol=1e-8,atol=1e-10)
            out[s]=dict(id=int(data['id'][j]),m=len(jet),columns=len(y),max_abs=float(abs(y-expected).max()),max_relative=float(np.max(abs(y-expected)/np.maximum(abs(expected),1e-300))))
    save(path,out); print('EFPSet checks:',out,flush=True)

def launch(cmd,log,threads=1):
    print(now(),cmd,log,flush=True); env=dict(os.environ,OPENBLAS_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads))
    with log.open('xb') as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env); rc=p.wait()
    save(log.with_suffix('.receipt.json'),dict(command=cmd,threads=threads,pid=p.pid,exit=rc,end=now(),log=log.as_posix(),sha256=sha(log)))
    require(rc==0,f'Exit {rc}: {log}')

def run(stage,a,logdir,peak):
    base=baseof(stage); sig=signatures(); stage_n=STAGES.index(stage); t=time.perf_counter()
    if stage_n:
        prev=baseof(STAGES[stage_n-1]); marker=prev/'state/stage.json'
        if stage=='formal':
            gate=prev/'state/gate.json'
            if not gate.exists():
                launch([sys.executable,'src/evidence.py','--stage','stability'],logdir/'preflight.log')
                launch([sys.executable,'tests/stability_gate.py'],logdir/'development-gate.log')
            g=read(gate);require(g['complete'] and hashes(g['hashes'])==g['hashes'],'Invalid stability gate')
            inputs=hashes(['protocol.md','src/analyze.py','src/features.py','src/generate.cc','src/shards.py','configs/bins.json','configs/run.json','configs/graphs.json','configs/labels.json','env/requirements.lock',gate])
            fixed=base/'state/pretest.json'
            if fixed.exists():require(read(fixed)==inputs,'Formal pre-test freeze changed')
            else:save(fixed,inputs)
        m=read(prev/'results/analysis_manifest.json')
        require(m['complete'] and (prev/'figures/Figure3.png').exists() and all(sha(prev/f)==v for f,v in m['outputs'].items()),'Prior development results not verified')
    guard(usage(),CFG['stages'][stage]*3*16000+1_000_000_000)
    freeze=base/'state/lock.json'; locked=dict(stage=stage,signatures=sig,seeds=list(jobs(stage)),bins=sha('configs/bins.json'))
    if freeze.exists():require(fingerprint(read(freeze))==fingerprint(locked),'Frozen configuration changed. Keep old run.')
    else:save(freeze,locked)
    records=run_phase(stage,'generation',sig,a.workers,logdir,peak,a.verify); t1=time.perf_counter()
    stats=split(stage,records)
    if a.until=='generation':return
    feats=run_phase(stage,'features',sig,a.workers,logdir,peak,a.verify);t2=time.perf_counter()
    if not (base/'state/reference.json').exists():reference(stage)
    require(signatures()==sig,'Code changed during generation')
    for s in KEYS:stats[s]['feature_seconds']=sum(r['seconds'] for r in feats if r['sample']==s)
    summary=base/'state/benchmark.json'
    if not summary.exists():
        elapsed=[t1-t,t2-t1]; serial=sum(m['seconds'] for m in records+feats)
        save(summary,dict(measured_phase_seconds=elapsed,estimated_full_seconds=serial*200000/CFG['stages'][stage]/a.workers,serial_seconds=serial,rate_including_init=3*CFG['stages'][stage]*a.workers/serial,workers=a.workers,project_bytes=usage(),stats=stats,**peak))
    if a.until=='features':return
    if stage=='formal':require(psutil.virtual_memory().available>8_500_000_000,'Insufficient solver headroom')
    launch([sys.executable,'src/analyze.py','--base',str(base)],logdir/(stage+'-fit.log'),min(4,a.workers))
    with (base/'results/metrics.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    require(len(rows)==27 and {(r['panel'],int(r['d'])) for r in rows}=={(p,d) for p in 'abcdefghi' for d in [3,6,7]},'Missing fits')
    prior_stage=base/'state/stage.json'
    if prior_stage.exists():
        old=read(prior_stage);require(old['complete'] and hashes(old['hashes'])==old['hashes'],'Do not overwrite changed stage')
    if not a.verify and not prior_stage.exists():launch([sys.executable,'src/plot.py','--base',str(base)],logdir/(stage+'-plot.log'))
    if a.until=='plot':return
    launch([sys.executable,'src/evidence.py','--stage',stage],logdir/(stage+'-evidence.log'))
    if not a.verify and not prior_stage.exists():launch([sys.executable,'tests/independent.py','--base',str(base)],logdir/(stage+'-audit.log'))
    files=[base/'results'/p for p in ('analysis_manifest.json','diagnostics.json','independent.json','metrics.csv','panel_status.csv','histograms.json','cutflow.json')]+[base/'figures'/p for p in ['Figure3.pdf','Figure3.png','comparison.pdf',*[f'Figure3{l}.pdf' for l in 'abcdefghi']]]+[base/'state/reference.json',base/'state/data_index.json',freeze,summary]
    done=dict(complete=True,stage=stage,hashes=hashes(files),chain=fingerprint(sorted(m['key'] for m in records+feats)))
    marker=base/'state/stage.json'
    if marker.exists(): require(read(marker)==done,'Stage changed')
    else:save(marker,done)
    print(now(),stage,'verified',flush=True)

def main():
    require(P.cwd()==ROOT and ROOT.drive.upper()=='F:' and str(ROOT).lower().startswith('f:'+chr(92)+'research'+chr(92)),'Run at F:/Research project root')
    require(P(os.environ['TEMP']).resolve()==ROOT/'env/tmp' and os.environ.get('OPENBLAS_NUM_THREADS')=='1','Source env/local.ps1 first')
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=STAGES+['all'],default='all');ap.add_argument('--until',choices=['generation','features','plot','audit'],default='audit');ap.add_argument('--workers',type=int,default=4,choices=range(1,17));ap.add_argument('--verify',action='store_true');a=ap.parse_args()
    require(len(set(seed for stage in STAGES for *_,seed in jobs(stage)))==sum(len(list(jobs(stage))) for stage in STAGES),'Seed reused')
    with open('state/scheduler.lock','a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        directory=P('logs')/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]);directory.mkdir()
        meta=dict(start=now(),pid=os.getpid(),command=[sys.executable,*sys.argv],cwd=str(ROOT),code=hashes(sorted(P('src').glob('*.py'))),logdir=str(directory))
        save(directory/'invocation.json',meta);save('state/latest.json',meta,True);print(meta,flush=True)
        peak={};stop=threading.Event();mon=threading.Thread(target=monitor,args=(directory/'resources.log',stop,peak));mon.start();ok=False
        try:
            for stage in (STAGES if a.stage=='all' else [a.stage]):
                d=directory/stage;d.mkdir();run(stage,a,d,peak)
            ok=True
        except BaseException:
            (directory/'exception.log').write_text(traceback.format_exc(),encoding='utf8');raise
        finally:
            stop.set();mon.join();save(directory/'exit.json',dict(end=now(),success=ok,**peak));print(now(),ok,peak,flush=True)
if __name__=='__main__': main()
