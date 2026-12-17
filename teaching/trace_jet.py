"""Read-only Figure 3(g) exercise. Run from the complete r1 project root."""
from pathlib import Path
import json, math, hashlib
import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(path, ledger):
    with open(path, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != ledger[path]:
            raise ValueError('Hash mismatch: ' + path)
    return path


def main():
    if not __debug__ or Path.cwd() != Path(__file__).resolve().parents[1]:
        raise RuntimeError('Use normal Python from the complete project root.')
    stage = load('state/stage.json')
    assert stage['complete'] and stage['stage'] == 'formal'
    manifest = load(checked('results/analysis_manifest.json', stage['hashes']))
    inputs, outputs = manifest['inputs'], manifest['outputs']
    hist = load(checked('results/histograms.json', outputs))['g']
    graphs = load(checked('configs/graphs.json', {'configs/graphs.json': inputs['graphs.json']}))
    edge, = [g['index'] for g in graphs if g['d'] == 1]
    with np.load(checked('data/qcd/split.npz', inputs)) as sp:
        row = int(sp['test'][0])  # deliberately the first test position, not a best fit
        key = int(sp['id'][row]); assert row not in sp['train']
    shard, j = divmod(row, 512)
    with np.load(checked(f'data/qcd/{shard:04d}.npz', inputs)) as a:
        assert key == a['id'][j]
        start, end = a['offsets'][j:j+2]
        pt, y, phi = a['particles'][start:end].T
        S = pt.sum(); z = pt/S
        dy = y[:,None]-y; dp = (phi[:,None]-phi+np.pi)%(2*np.pi)-np.pi
        D = np.hypot(dy,dp)
        single = z @ D @ z
        mass = np.sqrt(2*pt @ (np.sinh(dy/2)**2 + np.sin(dp/2)**2) @ pt)
        t1, t2 = a['tau1'][j], a['tau2'][j]
        np.testing.assert_allclose([S,mass],[a['scalar_pt'][j],a['mass'][j]],rtol=1e-8,atol=1e-10)
        print('id row shard local count:',key,row,shard,j,len(pt))
        print('pt_vector S mass mass/S tau1 tau2 tau21:',a['pt'][j],S,mass,mass/S,t1,t2,t2/t1)
    x = np.load(checked(f'features/qcd/{shard:04d}.npy',inputs),mmap_mode='r')[j]
    np.testing.assert_allclose(single,x[edge],rtol=1e-8,atol=1e-10)
    print('single-edge column and value:',edge,single)
    with np.load(checked('results/predictions/qcd.npz',outputs)) as a:
        assert key == a['id'][0]
        np.testing.assert_allclose(a['truth'][0],[mass/S,t2,t2/t1],rtol=1e-8,atol=1e-10)
        truth = a['truth'][:,2]; preds = a['pred'][:,2,:]
    for k,d in enumerate((3,6,7)):
        with np.load(checked(f'models/qcd/d{d}.npz',outputs)) as m:
            cols=m['columns']; terms=x[cols]*m['coef'][2]; b=m['intercept'][2]
            estimate=math.fsum([b,*terms]); target=preds[0,k]
            assert abs(estimate-target) <= 1e-10+1e-8*abs(estimate)+16*np.finfo(float).eps*(abs(b)+abs(terms).sum())
            print('degree columns prediction residual:',d,len(cols),estimate,estimate-truth[0])
    edges=np.array(hist['edges']); n=len(truth); assert n==hist['n']==50000
    for name,v in [('truth',truth),('d7',preds[:,2])]:
        counts=np.histogram(v,edges)[0];assert counts.tolist()==hist['counts'][name]
        lo=int((v<edges[0]).sum()); hi=int((v>edges[-1]).sum())
        assert (lo,hi)==(hist['under'][name],hist['over'][name]) and lo+hi+counts.sum()==n
        print(name,'under inside over:',lo,counts.sum(),hi)
        idx=int(np.searchsorted(edges,v[0],side='right')-1)
        if v[0]==edges[-1]:idx-=1
        if 0<=idx<len(counts):
            print('bin left right count density:',idx,edges[idx],edges[idx+1],counts[idx],counts[idx]/n/np.diff(edges)[idx])
    p=preds[:,2]; q05,q95=np.quantile(p,[.05,.95]); mask=(p>=q05)&(p<=q95)
    print('full r, trimmed n and r:',np.corrcoef(truth,p)[0,1],mask.sum(),np.corrcoef(truth[mask],p[mask])[0,1])

if __name__=='__main__':main()
