"""Repeat the last whole generator stream of each class without retaining a second dataset."""
import argparse, datetime, hashlib, io, json, os, subprocess, tempfile
from pathlib import Path as P
import numpy as np


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):return json.loads(p.read_text(encoding='utf-8'))


def run(stage):
    base=P('.') if stage=='formal' else P('runs')/stage
    assert P(os.environ['TEMP']).resolve()==P('env/tmp').resolve()
    lock=load(base/'state/lock.json'); index=load(base/'state/data_index.json')
    exe=P('env/build/generate.exe'); xml=P('env/build/releases-pythia8226/share/Pythia8/xmldoc')
    assert sha(exe)==lock['signatures']['generation'][exe.as_posix()]
    assert hashlib.sha256(json.dumps({p.as_posix():sha(p) for p in sorted(xml.glob('*.xml'))},sort_keys=True).encode()).hexdigest()==lock['signatures']['generation']['xmldoc']
    out=base/'state/seed_replay.json'; root=P('logs')/('seed-'+stage+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir(); results={}
    for s in ('qcd','w','top'):
        name=max(k for k in index['shards'] if k.startswith(s+'/')); entry=index['shards'][name]; seed=entry['seed']; n=entry['generation']['count']
        path=base/'data'/(name+'.npz'); side=path.with_suffix('.audit'); card=P('configs')/(s+'.cmnd')
        assert sha(card)==lock['signatures']['generation'][card.as_posix()]
        for p in (path,side):assert sha(p)==entry['generation']['files'][p.as_posix()]
        rec=load(base/'state/generation'/(name+'.json'));assert rec['seed']==seed
        # Reverse the documented <qi7d + (m,3) little endian stream, no parsing code reuse.
        import struct
        orig=hashlib.sha256()
        with np.load(path,allow_pickle=False) as data:
            for i,(left,right) in enumerate(zip(data['offsets'][:-1],data['offsets'][1:])):
                assert data['id'][i]==seed*10**9+data['attempt'][i]
                orig.update(struct.pack('<qi7d',data['attempt'][i],right-left,*(data[k][i] for k in ['weight','pt','y','phi','mass','tau1','tau2'])))
                orig.update(data['particles'][left:right].astype('<f8',copy=False).tobytes())
            assert i+1==n
        log=root/(s+'.log')
        with tempfile.TemporaryDirectory(dir='env/tmp',prefix='replicate-') as new:
            buf=P(new)/'selected.bin'; cmd=[str(exe),card.as_posix(),str(seed),str(n),str(buf),'1']
            with log.open('xb') as fp:
                fp.write((datetime.datetime.now().astimezone().isoformat()+' '+json.dumps(cmd)+'\n').encode());fp.flush()
                rc=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHIA8DATA=str(xml.resolve()))).returncode
                fp.write(('\nEXIT '+str(rc)+' '+datetime.datetime.now().astimezone().isoformat()+'\n').encode())
            assert rc==0,log
            assert sha(buf)==orig.hexdigest() and sha(P(str(buf)+'.audit'))==sha(side),(s,seed,'archive mismatch')
            counter=[json.loads(t[8:]) for t in log.read_text(errors='replace').splitlines() if t.startswith('CUTFLOW ')]
            assert counter==[rec['cutflow']]
            results[s]=dict(shard=name,n=n,seed=seed,stream=orig.hexdigest(),first_event=sha(side),source=sha(path),generator=sha(exe),card=sha(card),same_cutflow=True)
            print(s,name,seed,n,orig.hexdigest(),flush=True)
    receipt=dict(stage=stage,logs={p.as_posix():sha(p) for p in root.glob('*.log')},checked=results)
    txt=json.dumps(receipt,indent=2);(root/'receipt.json').write_text(txt)
    if out.exists():assert load(out)['checked']==results
    else:
        tmp=out.with_suffix('.pending');tmp.write_text(txt);tmp.rename(out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['smoke','formal'],required=True);run(ap.parse_args().stage)
