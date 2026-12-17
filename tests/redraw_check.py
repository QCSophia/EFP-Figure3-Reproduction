"""Replot in isolation. Read only bin counts, labels, axes and the cited paper; never open models."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path as P
import pymupdf as pdf
from PIL import Image

ROOT=P(__file__).resolve().parents[1]

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def image(p):
    if p.suffix=='.png':
        with Image.open(p) as im:return [im.width,im.height,hashlib.sha256(im.tobytes()).hexdigest()]
    with pdf.open(p) as doc:
        assert len(doc)==1
        pix=doc[0].get_pixmap(matrix=pdf.Matrix(2,2))
        return [pix.width,pix.height,hashlib.sha256(pix.samples).hexdigest()]

def run(base):
    assert P.cwd()==ROOT and P(os.environ['TEMP']).resolve()==ROOT/'env/tmp'
    relative=base.resolve().relative_to(ROOT); out={}
    with tempfile.TemporaryDirectory(dir=ROOT/'env/tmp',prefix='redraw-') as tmp:
        path=P(tmp); b=path/relative
        for f in map(P,['src/plot.py','configs/bins.json','configs/labels.json','refs/axes.json','refs/1712.07124v2.pdf',relative/'results/histograms.json']):
            (path/f).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,path/f)
        subprocess.run([sys.executable,'src/plot.py','--base',str(relative)],cwd=path,check=True)
        for file in sorted((b/'figures').iterdir()):
            original=base/'figures'/file.name
            rendered=image(file);assert image(original)==rendered,file.name
            out[file.name]=dict(same_bytes=sha(file)==sha(original),archived=sha(original),replay=sha(file),raster_size_sha256=rendered)
        assert len(out)==12
    print('Replayed in isolation:',len(out),'same pixels;',sum(x['same_bytes'] for x in out.values()),'same bytes')
    dest=base/'state/redraw_check.json'
    if dest.exists():assert json.loads(dest.read_text())==out
    else:
        dest.parent.mkdir(exist_ok=True); pending=dest.with_suffix('.pending');pending.write_text(json.dumps(out,indent=2));pending.rename(dest)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=P,required=True);run(ap.parse_args().base)
