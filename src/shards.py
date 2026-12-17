"""One deterministic shard of accepted jets or features. No full raw-event dump."""
import hashlib, json, time, os, shutil, subprocess, tempfile, uuid, datetime
from pathlib import Path as P
import numpy as np

CFG=json.loads(P('configs/run.json').read_text())
EXE=P('env/build/generate.exe')
XML=P('env/build/releases-pythia8226/share/Pythia8/xmldoc')
COLUMNS='weight pt y phi mass tau1 tau2'.split()
HDR=np.dtype([('attempt','<i8'),('m','<i4')]+[(n,'<f8') for n in COLUMNS])
_ENGINE=None

def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    with P(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def hashes(paths): return {P(p).as_posix():sha(p) for p in paths}
def fingerprint(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def read(p): return json.loads(P(p).read_text(encoding='utf8'))
def require(cond,msg):
    if not cond: raise RuntimeError(msg)
def atomic(p,writer,*,replace=False):
    p=P(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.pending-'+uuid.uuid4().hex)
    with tmp.open('xb') as f: writer(f); f.flush(); os.fsync(f.fileno())
    if replace: tmp.replace(p)
    elif p.exists():
        require(sha(tmp)==sha(p),f'Existing artifact differs: {p}; preserve and inspect partial run')
        # Keep any recovered pre-commit duplicate as evidence only for manual reconciliation.
        d=P('env/tmp/recovered'); d.mkdir(exist_ok=True); tmp.rename(d/tmp.name)
    else: tmp.rename(p)
def save(p,obj,replace=False):
    data=(json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+chr(10)).encode()
    atomic(p,lambda f:f.write(data),replace=replace)
def check(marker,cache_key):
    m=read(marker); require(m['key']==cache_key and m['complete'],f'Configuration changed or incomplete: {marker}')
    require(m['hashes'] and hashes(m['hashes'])==m['hashes'],f'Integrity failure: {marker}')
    return m

def parse(path,n,seed):
    b=path.read_bytes(); pos=0; rows=np.empty(n,dtype=HDR); jets=[]
    for i in range(n):
        rows[i]=np.frombuffer(b,dtype=HDR,count=1,offset=pos)[0]; pos+=HDR.itemsize
        m=int(rows['m'][i]); require(m>0,'Empty jet')
        jets.append(np.frombuffer(b,dtype='<f8',count=3*m,offset=pos).reshape(m,3)); pos+=24*m
    require(pos==len(b),'Bad stream size')
    att=rows['attempt']; require(0<att[0] and att[-1]<10**9 and (np.diff(att)>0).all(),'Invalid event identity')
    ids=seed*10**9+att; particles=np.concatenate(jets); offsets=np.r_[np.int64(0),np.cumsum(rows['m'],dtype=np.int64)]
    out={k:np.ascontiguousarray(rows[k]) for k in COLUMNS}
    require(np.isfinite(particles).all() and (particles[:,0]>0).all() and np.isfinite(list(out.values())).all(),'Invalid four-vector or target')
    require((out['weight']==1).all() and (abs(out['y'])<1.7).all() and ((500<=out['pt'])&(out['pt']<=550)).all(),'Selection or weight')
    pt,y,phi=particles.T
    def total(x):return np.add.reduceat(x,offsets[:-1])
    S=total(pt); E=total(pt*np.cosh(y)); pz=total(pt*np.sinh(y)); x=total(pt*np.cos(phi)); v=total(pt*np.sin(phi)); vec=np.hypot(x,v)
    np.testing.assert_allclose(vec,out['pt'],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(np.arctanh(pz/E),out['y'],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(np.cos(out['phi']-np.arctan2(v,x)),1.,rtol=0,atol=1e-12)
    m2=(E+pz)*(E-pz)-vec**2
    require((m2>=-1e-7).all() and (out['mass']>=0).all(),'Unphysical mass')
    np.testing.assert_allclose(m2,out['mass']**2,rtol=1e-9,atol=1e-7)
    require((out['tau1']>=0).all() and (out['tau2']>=0).all(),'Negative tau')
    return dict(out,id=ids,offsets=offsets,particles=particles,scalar_pt=S,attempt=att,seed=np.int64(seed))

def generate(base,sample,shard,n,seed,k,logdir):
    tag=f'{shard:04d}'; path=base/'data'/sample/(tag+'.npz'); audit=path.with_suffix('.audit')
    marker=base/'state'/'generation'/sample/(tag+'.json'); log=logdir/f'{sample}-{tag}.log'
    when=now(); start=time.perf_counter(); env=dict(os.environ,PYTHIA8DATA=str(XML.resolve()))
    with tempfile.TemporaryDirectory(dir='env/tmp',prefix=f'jet-{seed}-') as d:
        stream=P(d)/'selected.bin'; cmd=[str(EXE),f'configs/{sample}.cmnd',str(seed),str(n),str(stream),str(CFG['audit_per_shard'])]
        with log.open('xb') as f:
            f.write((when+' '+json.dumps(cmd)+chr(10)).encode());f.flush()
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
            rc=proc.wait(); f.write((chr(10)+f'EXIT pid={proc.pid} rc={rc} {now()}'+chr(10)).encode())
        require(rc==0,f'generation exited {rc} -> {log}')
        cut=[json.loads(s[8:]) for s in log.read_text(errors='replace').splitlines() if s.startswith('CUTFLOW ')]
        require(len(cut)==1 and cut[0]['selected']==n and cut[0]['attempts']>=cut[0]['generated']>=cut[0]['pass_y']>=n,f'cutflow {log}')
        arr=parse(stream,n,seed); require(arr['attempt'][-1]==cut[0]['attempts'],'cutflow alignment')
        raw=P(str(stream)+'.audit').read_bytes(); require(len(raw)>12 and int.from_bytes(raw[:8],'little')==arr['attempt'][0],'audit mismatch')
        atomic(audit,lambda f:f.write(raw));atomic(path,lambda f:np.savez(f,**arr))
    m=dict(complete=True,key=k,seed=seed,count=n,shard=shard,sample=sample,start=when,end=now(),pid=proc.pid,seconds=time.perf_counter()-start,command=cmd,exit=rc,cutflow=cut[0],hashes=hashes([path,audit,log]))
    save(marker,m); return m

def feature(base,sample,shard,n,k):
    global _ENGINE
    tag=f'{shard:04d}'; inp=base/'data'/sample/(tag+'.npz'); dest=base/'features'/sample/(tag+'.npy')
    marker=base/'state'/'features'/sample/(tag+'.json'); start=time.perf_counter(); when=now()
    if _ENGINE is None:
        from features import Engine
        _ENGINE=Engine();require(_ENGINE.rows==read('configs/graphs.json'),'Different graph manifest')
    with np.load(inp) as data:
        particles,off=data['particles'],data['offsets']; require(len(off)==n+1,'Mismatch')
    X=np.empty((n,1000)); times=[]
    for j in range(n):
        t=time.perf_counter(); X[j]=_ENGINE.compute(particles[off[j]:off[j+1]]); times.append(time.perf_counter()-t)
    require(np.isfinite(X).all() and np.allclose(X[:,_ENGINE.degrees==0],1,atol=1e-10,rtol=1e-8),'Invalid EFPs')
    atomic(dest,lambda f:np.save(f,X,allow_pickle=False))
    m=dict(complete=True,key=k,shard=shard,sample=sample,count=n,start=when,end=now(),seconds=time.perf_counter()-start,input_sha256=sha(inp),slowest_index=int(np.argmax(times)),slowest_sec=max(times),hashes=hashes([dest]))
    save(marker,m); return m
