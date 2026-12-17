"""Render the twelve r1 files from counts, without writing into production figures/."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parents[1]
if root != Path.cwd() or Path(os.environ['TEMP']).resolve() != root/'env/tmp':
    raise SystemExit('Run from project root after . ./env/local.ps1')
if root.drive.upper() != 'F:' or not root.is_relative_to(Path('F:/Research')):
    raise SystemExit('Require project on F:/Research')
if shutil.disk_usage(root).free < 2_000_000_000 or sum(p.stat().st_size for p in root.rglob('*') if p.is_file())+20_000_000 >= 25_000_000_000:
    raise SystemExit('Check space before creating new teaching outputs.')
out = root/'teaching'/datetime.now().strftime('redraw-%Y%m%d-%H%M%S-%f')
out.mkdir()
print('New folder:',out,flush=True)
for name in ['src/plot.py','configs/labels.json','configs/bins.json','refs/axes.json','refs/1712.07124v2.pdf','results/histograms.json']:
    (out/name).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/name,out/name)
subprocess.run([sys.executable,'src/plot.py','--base','.'],cwd=out,check=True)
files=list((out/'figures').iterdir())
expected=json.loads((root/'state/stage.json').read_text())['hashes']
if len(files)!=12:raise ValueError('Missing figures')
for p in files:
    if hashlib.sha256(p.read_bytes()).hexdigest()!=expected['figures/'+p.name]:
        raise ValueError('Bytes differ: '+p.name+'; check rendering environment')
print('12/12 match r1:',out/'figures'/'Figure3.png')
