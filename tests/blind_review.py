"""Read-only r1 Figure 3 blind calculations. No pipeline imports, fitting or report reads.
At project root: . ./env/local.ps1; & $py tests/blind_review.py
Use --record once only to save the blind output and diagnostic redraw in logs/.
"""
import json, sys, platform, struct, hashlib, heapq
from pathlib import Path
from datetime import datetime, timezone
import numpy as np


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=1e-8, equal_nan=False)
    return float(np.max(np.abs(x-y)))


def dphi(d):
    return (d+np.pi) % (2*np.pi)-np.pi


def cluster(parts, anti):
    # Independent generalized kt in light-cone coordinates. Heap with lazy invalidation.
    pt, y, phi = parts.T
    n = len(pt)
    v = np.zeros((2*n, 4))
    v[:n] = np.stack([pt*np.cos(phi), pt*np.sin(phi), pt*np.exp(y), pt*np.exp(-y)], axis=1)
    active = np.zeros(2*n, bool)
    active[:n] = True
    k, r, a = np.empty((3, 2*n))
    k[:n], r[:n], a[:n] = pt**(-2 if anti else 2), y, phi
    R2 = .64 if anti else 1e6
    heap, jets = [], []
    indices = [[i] for i in range(n)]
    def pairs(i, j):
        x = ((r[i]-r[j])**2+dphi(a[i]-a[j])**2)/R2
        good = x < 1
        dist = np.minimum(k[i], k[j])*x
        return zip(dist[good].tolist(), np.broadcast_to(i, j.shape)[good].tolist(), j[good].tolist())
    heap.extend(pairs(*np.triu_indices(n, 1)))
    heap.extend((k[i],i,-1) for i in range(n))
    heapq.heapify(heap)
    u, count = n, n
    while count > (0 if anti else 2):
        _,i,j = heapq.heappop(heap)
        if not active[i] or (j != -1 and not active[j]):
            continue
        count -= 1
        active[i] = False
        if j == -1:
            assert anti
            jets.append(i)
            continue
        active[j] = False
        v[u] = v[i]+v[j]
        indices.append(indices[i]+indices[j])
        x,b,plus,minus = v[u]
        k[u] = (x*x+b*b)**(-1 if anti else 1)
        r[u], a[u] = .5*np.log(plus/minus), np.arctan2(b,x)
        for item in pairs(u, np.flatnonzero(active)):
            heapq.heappush(heap,item)
        heapq.heappush(heap,(k[u],u,-1))
        active[u] = True
        u += 1
    if anti:
        l = min(jets,key=lambda i:k[i])
        assert abs(r[l])<1.7 and 500<=k[l]**(-.5)<=550
        return parts[indices[l]]
    return np.array([r[active],a[active]]).T


def audit(file, attempt, q, f, ref):
    buf = file.read_bytes()
    ident,count = struct.unpack_from('<qi',buf)
    assert ident == attempt
    a = np.frombuffer(buf, dtype=[('id','<i4'),('p','<f8',4)],offset=12)
    assert len(a) == count
    px,py,pz,e = a['p'][~np.isin(abs(a['id']),[12,14,16])].T
    pt = np.hypot(px,py)
    ok = pt>0
    original = np.stack([pt[ok],np.arctanh(pz[ok]/e[ok]),np.arctan2(py[ok],px[ok])],axis=1)
    j = cluster(original,True)
    jeterr = check(j[j[:,0].argsort()], q[q[:,0].argsort()])
    pt,y,phi = j.T
    z = pt/pt.sum()
    dy,dp = y[:,None]-y,dphi(phi[:,None]-phi)
    m = np.sqrt(2*pt @ (np.sinh(.5*dy)**2+np.sin(.5*dp)**2) @ pt)
    axis1 = [.5*np.log((z@np.exp(y))/(z@np.exp(-y))),np.angle(z@np.exp(1j*phi))]
    axes = cluster(j,False)
    dist = lambda u: np.hypot(y-u[0],dphi(phi-u[1]))
    t1,t2 = z@dist(axis1), z@np.minimum(*map(dist,axes))
    errors = {'parts':jeterr, 'mass_GeV':check(m,ref[0]),'tau1':check(t1,ref[1]),'tau2':check(t2,ref[2]),'ratio':check(t2/t1,ref[2]/ref[1])}
    D = np.hypot(dy,dp)
    s, w = D@z, (D**2)@z
    a,b,c = z@s,z@w,z@s**2
    M = D*z
    vals = [1,a,b,z@(D**3)@z,c,z@(s*w),np.trace(M@M@M),z@s**3,(s*z)@D@(s*z),a*a,a*b,a*c,a**3]
    errors['EFP3'] = check(np.asarray(vals), f[[0,1,2,3,8,9,20,31,42,490,491,502,538]])
    return errors


def describe(x, edges):
    s = np.sort(x)
    index = np.searchsorted(s, edges)
    index[-1] = np.searchsorted(s,edges[-1],side='right')
    counts = np.diff(index)
    lo,hi = int(index[0]),int(len(s)-index[-1])
    assert lo+hi+counts.sum() == len(x)
    v = np.percentile(s,[1,5,25,50,75,95,99])
    return dict(counts=counts.tolist(),under=lo,over=hi,sd=x.std(),iqr=v[4]-v[2],q=v.tolist(),
                mode=(edges[np.argmax(counts)]+edges[np.argmax(counts)+1])/2,
                neg=int((x<0).sum()),outside=int((x<0).sum())+hi)


def metrics(t,p,q):
    corr = lambda a,b: np.dot(a-a.mean(),b-b.mean())/np.linalg.norm(a-a.mean())/np.linalg.norm(b-b.mean())
    kept = (p>=q[1]) & (p<=q[5])
    l,r = np.sort(t),np.sort(p)
    domain = np.union1d(l,r)
    ds = np.searchsorted(l,domain,'right')-np.searchsorted(r,domain,'right')
    e = p-t
    return dict(n=len(t),n_trim=int(kept.sum()),q05=q[1],q95=q[5],r_full=corr(t,p),r_trim=corr(t[kept],p[kept]),
                mae=np.abs(e).mean(),rmse=np.sqrt(e@e/len(t)),r2=1-(e@e)/np.sum((t-t.mean())**2),
                ks=float(np.max(abs(ds))/len(t)),w1=np.mean(abs(l-r)))


def run(key, number, out, seen):
    base = Path('data')/key
    split = base/'split.npz'
    predfile = Path('results/predictions')/(key+'.npz')
    with np.load(split) as u, np.load(predfile) as h:
        ids,train,test = u['id'],u['train'],u['test']
        truth,pred = h['truth'],h['pred']
        assert np.array_equal(ids[test],h['id']) and np.array_equal(pred-truth[:,:,None], h['residual'])
    assert np.isfinite(truth).all() and np.isfinite(pred).all() and truth.shape==(50000,3) and pred.shape==(50000,3,3)
    assert np.array_equal(np.r_[train,test],np.random.default_rng(71207124).permutation(200000))
    assert len(train)==150000 and len(test)==50000 and len(np.unique(ids))==200000 and not np.intersect1d(ids[train],ids[test]).size
    assert not seen.intersection(ids.tolist())
    seen.update(ids.tolist())
    order = np.full(200000,-1)
    order[test] = np.arange(len(test))
    selected = (test[test%512==0][:32]//512).tolist()
    assert len(selected)==32
    degrees = (3,6,7)
    models, norm = [], []
    files = [split, predfile]
    for d,ct in zip(degrees,[12,313,999]):
        path = Path(f'models/{key}/d{d}.npz')
        files.append(path)
        with np.load(path) as m:
            col, coef, b = m['columns'], m['coef'], m['intercept']
        assert len(col)==ct and np.array_equal(col,np.flatnonzero((degree<=d)&(degree>0)))
        assert coef.shape==(3,ct) and b.shape==(3,) and np.isfinite(coef).all() and np.isfinite(b).all()
        models.append((col,coef,b))
        norm.append([np.zeros((ct+1,3)),np.zeros(ct+1),np.zeros(3)])
    norms, deltas, maxerr = {}, np.zeros((3,3)), {}
    tinf, vmax, vmean, zeros = 100.,0.,0.,[]
    for shard in range(391):
        stem = f'{shard:04}'
        dat, raw, feat = base/(stem+'.npz'),base/(stem+'.audit'),Path(f'features/{key}/{stem}.npy')
        files.extend([dat,raw,feat])
        start = 512*shard
        rng = slice(start,start+512)
        p = order[rng]
        n = len(p)
        with np.load(dat) as z:
            seed = [102400001,307400001,601400001][number]+shard
            attempts = z['attempt']
            assert seed==z['seed'] and 0<attempts[0]<=attempts[-1]<10**9 and (np.diff(attempts)>0).all()
            assert np.array_equal(ids[rng],z['id']) and np.array_equal(z['id'],seed*10**9+attempts)
            with raw.open('rb') as u:
                assert struct.unpack('<q',u.read(8))[0]==attempts[0]
            assert (z['weight']==1).all() and (abs(z['y'])<1.7).all() and ((z['pt']>=500)&(z['pt']<=550)).all()
            mass,S,t1,t2 = z['mass'], z['scalar_pt'],z['tau1'],z['tau2']
            assert (t1>=0).all() and (t2>=0).all() and (mass>=0).all() and (S>=z['pt']-1e-10).all()
            tinf=min(tinf,t1[t1>0].min())
            zeros.extend(z['id'][t1==0].tolist())
            assert (p[t1==0]<0).all()
            delta=mass/z['pt']-mass/S
            vmean += delta.sum()/200000
            vmax = max(vmax,delta.max())
            t = np.stack([mass/S,t2,np.divide(t2,t1,out=np.zeros_like(t2),where=t1>0)],axis=1)
            hold = p>=0
            assert np.array_equal(t[hold],truth[p[hold]])
            X = np.load(feat)
            assert X.dtype==np.float64 and X.shape==(n,1000) and np.isfinite(X).all()
            check(X[:,0],1)
            if shard in selected:
                err = audit(raw,attempts[0],z['particles'][:z['offsets'][1]],X[0],(mass[0],t1[0],t2[0]))
                for k,v in err.items(): maxerr[k]=max(maxerr.get(k,0),v)
            for j,(cols,coef,b) in enumerate(models):
                x = X[:,cols]
                calc = x@coef.T+b
                diff = np.max(abs(calc[hold]-pred[p[hold],:,j]),axis=0)
                deltas[j] = np.maximum(deltas[j],diff)
                residual = calc[~hold]-t[~hold]
                residual[t1[~hold]==0,2] = 0.  # No contribution to ratio score from undefined rows.
                A = np.column_stack([np.ones(len(residual)),x[~hold]])
                norm[j][0][:] += A.T@residual
                norm[j][1][:] += np.einsum('ij,ij->j',A,A)
                norm[j][2][:] += np.einsum('ij,ij->j',residual,residual)
    assert np.max(deltas)<1e-6
    for d,(prod,xx,rr) in zip(degrees,norm):
        norms[d]=float(np.max(np.abs(prod)/np.sqrt(xx[:,None]*rr)))
    out['samples'][key]=dict(checked=selected,errors=maxerr,pred_delta=deltas.tolist(),gradient=norms,min_positive_tau1=tinf,zero_tau1_train=zeros,
                         mass_shift_mean=vmean,mass_shift_max=vmax,max_coef=[float(abs(m[1]).max()) for m in models])
    out['hashes'].update({str(f.as_posix()):digest(f) for f in files})
    for i in range(3):
        letter = 'abcdefghi'[3*i+number]
        edges = np.array(bins[letter])
        assert len(edges)==50 and np.allclose(np.diff(edges),np.diff(edges)[0])
        groups = {'truth':describe(truth[:,i],edges)}
        for j,d in enumerate(degrees):
            v = pred[:,i,j]
            rec = describe(v,edges)
            rec.update(metrics(truth[:,i],v,rec['q']))
            groups[f'd{d}'] = rec
        out['panels'][letter]=groups
    print(key,out['samples'][key],flush=True)


def redraw(g,path):
    from PIL import Image,ImageDraw
    canvas=Image.new('RGB',(850,430),'white')
    draw=ImageDraw.Draw(canvas)
    peak=max(max(row['counts']) for row in g.values())
    for index,(name,color) in enumerate(zip(['truth','d3','d6','d7'],['#cccccc','#92a511','#ee8800','#bd2420'])):
        prev=375
        for i,c in enumerate(g[name]['counts']):
            x=round(55+770*bins['g'][i]/bins['g'][-1]); x1=round(55+770*bins['g'][i+1]/bins['g'][-1]); y=375-round(320*c/peak)
            if index==0:
                draw.rectangle((x,y,x1,375),fill=color)
            else:
                draw.line([(x,prev),(x,y),(x1,y)],fill=color,width=2)
            prev=y
        draw.text((470+index*80,56),name,fill=color)
    draw.line([(55,44),(55,375),(825,375)],fill='black')
    for t in [0,.5,1,1.5,1.8643]: draw.text((48+770*t/bins['g'][-1],380),str(t),fill='black')
    draw.text((55,14),'(g) QCD tau21 | independent full-sample count check | same linear scale | N=50000',fill='black')
    draw.text((18,50),str(peak),fill='black')
    with path.open('xb') as handle: canvas.save(handle,format='PNG')


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--record'])
    stamp=now()
    log=Path('logs/blind-review-r1.json')
    png=Path('logs/blind-review-g.png')
    if len(sys.argv)>1: assert not log.exists() and not png.exists()
    inputs=['refs/EFP_Figure3_DSH.md','refs/1712.07124v2.pdf','protocol.md','configs/graphs.json','configs/bins.json','configs/run.json',
            'configs/qcd.cmnd','configs/w.cmnd','configs/top.cmnd','tests/blind_review.py','src/analyze.py','src/generate.cc','src/features.py','src/shards.py']
    out={'start':stamp,'python':platform.python_version(),'numpy':np.__version__,'samples':{},'panels':{},'hashes':{f:digest(f) for f in inputs}}
    bins=json.loads(Path('configs/bins.json').read_text())
    graphs=json.loads(Path('configs/graphs.json').read_text())
    degree=np.array([len(g['edges']) for g in graphs])
    assert all(i==g['index'] and g['d']==degree[i] for i,g in enumerate(graphs))
    assert np.bincount(degree).tolist()==[1,1,3,8,23,66,212,686]
    assert np.bincount([g['d'] for g in graphs if g['p']==1]).tolist()==[1,1,2,5,12,33,103,333]
    out['chi4']=[g['index'] for g in graphs if g['c']==4]
    seen=set()
    for n,key in enumerate(['qcd','w','top']): run(key,n,out,seen)
    assert len(seen)==600000
    out['end']=now()
    print('Unique IDs',len(seen),'Elapsed UTC',stamp,out['end'])
    for k,row in sorted(out['panels'].items()):
        print(k,[(d, round(v.get('r_trim',0),6),round(v['sd']/row['truth']['sd'],5),v['under'],v['over']) for d,v in row.items()])
    if len(sys.argv)>1:
        redraw(out['panels']['g'],png)
        with log.open('x',encoding='utf8') as f: json.dump(out,f,allow_nan=False,indent=2)
        print(log,digest(log),png,digest(png))
