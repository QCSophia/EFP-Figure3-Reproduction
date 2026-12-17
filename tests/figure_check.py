"""Compare PDF vector steps to persisted counts; check fonts and ink collisions."""
import argparse,sys,hashlib,json,math
from pathlib import Path as P
from PIL import Image
import pymupdf
import numpy as np

LABELS='abcdefghi'
KEYS=['truth','d3','d6','d7']
COLORS=np.array([[188,189,34],[255,127,14],[214,39,40]])/255

def verify_panel(paths,panel,hist,dx,dy):
    x0=dx+324*.105; width=324*.855; bottom=dy+396*.75
    edges=np.asarray(hist['edges']); mids=x0+width*(edges[1:]+edges[:-1])*.5/edges[-1]
    curves=[d for d in paths if abs(d['rect'].y1-bottom)<.01 and abs(d['rect'].x1-x0-width)<.01 and d['rect'].width>width*.75 and len(d['items'])>18]
    assert len(curves)==4,(panel,len(curves))
    assert curves[0]['type']=='f' and np.max(np.abs(np.array(curves[0]['fill'])-.816))<.003
    heights=[];expected=[]
    for k,(name,curve) in enumerate(zip(KEYS,curves)):
        if k:
            assert curve['type']=='s' and (curve['dashes']!='[] 0')==(panel=='g')
            np.testing.assert_allclose(curve['color'],COLORS[k-1],atol=.001)
        v=np.zeros(len(mids))
        for it in curve['items']:
            if it[0]!='l':continue
            _,a,b=it
            if abs(a.y-b.y)>.0001: continue
            hits=(mids>min(a.x,b.x)) & (mids<max(a.x,b.x));v[hits]=np.maximum(v[hits],bottom-a.y)
        heights.extend(v);expected.extend(np.array(hist['counts'][name])/np.diff(edges)/hist['n'])
    heights=np.array(heights);expected=np.array(expected);scale=heights.max()/expected.max()
    assert 0<heights.max()<396*.683
    np.testing.assert_allclose(heights,expected*scale,atol=.001,rtol=1e-6)
    return float(np.max(abs(heights-expected*scale)))

def check(base,ink):
    figures=base/'figures'; summary={}; hist=json.loads((base/'results/histograms.json').read_text()); assert sorted(hist)==list(LABELS)
    with Image.open(figures/'Figure3.png') as image:
        assert min(image.info['dpi'])>=300 and image.size==(4320,5280);image.verify()
    if ink:
        sys.path.insert(0,'F:/dsh/skills/academic-figures/scripts'); from verify_overlap_pixel import verify
    for name in ['Figure3',*['Figure3'+s for s in LABELS],'comparison']:
        path=figures/(name+'.pdf'); out={};summary[name]=out
        with pymupdf.open(path) as doc:
            assert len(doc)==1
            page=doc[0]; clip=page.rect; paths=page.get_drawings(); assert len(page.get_images())==0
            spans=[s for b in page.get_text('dict')['blocks'] for ln in b.get('lines',[]) for s in ln['spans']]
            out['min_font_pt']=min(s['size'] for s in spans);assert out['min_font_pt']>=5
            if name!='comparison':
                for s in spans:assert clip.contains(pymupdf.Rect(s['bbox'])),(name,s)
                for j,p in enumerate(LABELS if name=='Figure3' else name[-1]):
                    assert '('+p+')' in page.get_text()
                    out[p+'_max_step_error_pt']=verify_panel(paths,p,hist[p],(j%3)*324,(j//3)*396)
            else:
                assert '1712.07124v2' in page.get_text() and 'Independent reconstruction' in page.get_text()
            out['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        if ink:
            overlaps,examples=verify(path.as_posix()); out['ink_overlaps']=overlaps
            if overlaps: print(name,examples[:3])
        print(name,out,flush=True)
    if ink:
        assert not any(d['ink_overlaps'] for d in summary.values()),'ink overlap found'
        target=base/'state/figure_checks.json';text=json.dumps(summary,indent=2)
        if target.exists():assert json.loads(target.read_text())==summary
        else:target.write_text(text)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=P,required=True);ap.add_argument('--ink',action='store_true');a=ap.parse_args();check(a.base,a.ink)
