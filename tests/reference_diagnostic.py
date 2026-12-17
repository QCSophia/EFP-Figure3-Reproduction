"""Post-lock Figure 3 comparison only. Never export reference curves, never create new predictions.
The reference lacks an absolute vertical scale so its visible median is approximate.
Each empirical CDF keeps all 50,000 observations in its denominator, including overflows.
"""
from pathlib import Path as P
import hashlib,json
import numpy as np
import pymupdf as pdf


def load(p):return json.loads(P(p).read_text(encoding='utf8'))
def sha(p):
    with P(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()


def main():
    assert __debug__
    status=load('state/stage.json');axes=load('refs/axes.json');bins=load('configs/bins.json')
    paper='refs/1712.07124v2.pdf';manifest='results/analysis_manifest.json';fit=load(manifest)
    assert status['complete'] and status['stage']=='formal' and status['hashes'][manifest]==sha(manifest)
    assert sha(paper)==axes['sha256'] and sha('configs/bins.json')==fit['inputs']['bins.json']
    assert sha('figures/Figure3.pdf')==status['hashes']['figures/Figure3.pdf']
    result=dict(note='After freeze. Published Truth inferred approximately over visible bins; local CDF uses all 50000. Edge gap is NOT a two-sample KS, not an acceptance threshold. No changes to r1.',
                source=sha(paper),analysis=sha(manifest),panels={})
    with pdf.open(paper) as doc:
        paths=doc[31].get_drawings()
        for i,s in enumerate(['qcd','w','top']):
            arch='results/predictions/'+s+'.npz';assert sha(arch)==fit['outputs'][arch]
            with np.load(arch) as z:y=z['truth']
            assert np.isfinite(y).all() and y.shape==(50000,3)
            for j in range(3):
                p='abcdefghi'[i+3*j];a=axes['panels'][p];e=np.array(bins[p]);shape=paths[a['truth_path_index']]
                assert shape['type']=='f'; segments=[(u,v) for op,u,v in shape['items'] if op=='l' and v.x-u.x>.001]
                assert len(segments)==49
                for k,(u,v) in enumerate(segments):
                    assert abs(u.x-a['step_x_pt'][k])<.001 and abs(v.x-a['step_x_pt'][k+1])<.001 and abs(u.y-v.y)<.001
                heights=np.array([a['frame_pt'][3]-u.y for u,v in segments]);assert heights.min()>-.001
                weights=np.maximum(heights,0.)*np.diff(e);ref=np.r_[0.,np.cumsum(weights)]/weights.sum()
                q=float(np.interp(.5,ref,e));v=np.sort(y[:,j]);loc=float(np.median(v))
                # P(tau/R <= edge) = P(tau <= edge*R); no alternative data or figure.
                def gap(scale):return float(np.max(abs(np.searchsorted(v,e*scale,side='right')/len(v)-ref)))
                t=dict(reference_visible_median_estimate=q,local_full_median=loc,median_ratio=q/loc,edge_gap_r1=gap(1.))
                if j==1:t['edge_gap_if_tau_divided_by_R']=gap(.8)
                result['panels'][p]=t;print(p,t)
    dest=P('results/reference_diagnostic.json')
    if dest.exists():assert load(dest)==result
    else:
        tmp=dest.with_suffix('.pending')
        with tmp.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        tmp.rename(dest)
if __name__=='__main__':main()
