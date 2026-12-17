"""After production: locate horizontal modal-bin positions only for the comparison report.
No copying of curves or reference counts. No production module imports this file.
"""
from pathlib import Path as P
import json,hashlib
import pymupdf


def load(s):return json.loads(P(s).read_text(encoding='utf8'))
def sha(s):return hashlib.sha256(P(s).read_bytes()).hexdigest()


def main():
    assert __debug__
    stage=load('state/stage.json');axes=load('refs/axes.json');bins=load('configs/bins.json')
    src='refs/1712.07124v2.pdf';hist='results/histograms.json'
    assert stage['stage']=='formal' and stage['complete'] and sha(src)==axes['sha256']
    for p in [hist,'figures/Figure3.pdf']:assert sha(p)==stage['hashes'][p]
    assert sha('configs/bins.json')==load('state/pretest.json')['configs/bins.json']
    measured=load(hist);summary={}
    with pymupdf.open(src) as book:
        paths=book[axes['pdf_index']].get_drawings()
        for key,meta in axes['panels'].items():
            ed=bins[key];x=meta['step_x_pt'];ix=meta['truth_path_index'];shape=paths[ix]
            assert shape['type']=='f' and len(x)==len(ed)==50
            # PDF page origin is top left. Only ranks are used; no ordinate is exported.
            tops={}
            for op,u,v in shape['items']:
                assert op=='l'
                if v.x-u.x<.001:continue
                j=min(range(49),key=lambda t:abs(x[t]-u.x))
                assert abs(x[j]-u.x)<.001 and abs(x[j+1]-v.x)<.001 and abs(u.y-v.y)<.001 and j not in tops
                tops[j]=u.y
            assert set(tops)==set(range(49))
            paper=[j for j,v in tops.items() if abs(v-min(tops.values()))<.00001]
            c=measured[key]['counts']['truth'];ours=[j for j,num in enumerate(c) if num==max(c)]
            center=lambda j:(ed[j]+ed[j+1])/2
            summary[key]=dict(reference_bins=paper,reference_centers=list(map(center,paper)),r1_bins=ours,r1_centers=list(map(center,ours)),bin_width=ed[1]-ed[0])
            print(key,summary[key])
    output=dict(note='Post-test comparison of modal bin x positions for Truth only. Zero-based, not continuous modes. No refit, rebinning or normalization change.',source=sha(src),histograms=sha(hist),panels=summary)
    path=P('results/peak_locations.json')
    if path.exists():assert output==load(path)
    else:
        tmp=path.with_suffix('.pending')
        with tmp.open('x',encoding='utf8') as f:json.dump(output,f,indent=2)
        tmp.rename(path)
if __name__=='__main__':main()
