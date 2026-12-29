"""Create the K25 baseline and extend it with K21 without modifying G0."""
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
from offline.documents import pages
from shared.engine import build, dump
from shared.models import E5
from offline.snapshot import ROOT, DATA, VARIANTS, freeze, verify, location, digest

def main():
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        stage = Path(td)
        source = stage / DATA
        source.mkdir(parents=True)
        for cohort, version in [('K25', 'G0'), ('K21', 'G1')]:
            files = list((ROOT / 'input').glob('*' + cohort + '*.pdf'))
            if len(files) != 1:
                raise SystemExit(f'Expected one {cohort} PDF in input/')
            pdf = files[0]
            if location(version, ROOT).exists():
                saved = verify(version)
                if not any(d['sha256'] == digest(pdf) and Path(d['source']).name == pdf.name
                           for d in saved['documents']):
                    raise SystemExit(f'{version} differs from input. Keep a backup and build in a fresh directory.')
                print(version, 'verified')
                continue
            incoming = stage / cohort
            incoming.mkdir()
            shutil.copy2(pdf, incoming / pdf.name)
            shutil.copy2(pdf, source / pdf.name)
            base = location('G0', ROOT)
            if version == 'G1':
                shutil.copytree(base / DATA, source, dirs_exist_ok=True)
            for variant in VARIANTS:
                rel = Path('runs') / variant / 'index'
                out = stage / rel
                records = list(pages(incoming, ocr='figures', layout=variant == 'fie'))
                part = build(records, out, E5, method='article', size=100, overlap=15, raw=False)
                if version == 'G1':
                    old = base / rel
                    state = json.loads((old / 'index.json').read_text('utf8'))
                    new = json.loads((out / 'index.json').read_text('utf8'))
                    if state['model'] != E5 or state['config'] != new['config']:
                        raise ValueError('Incompatible index settings')
                    for doc in part.docs:
                        doc['id'] = 'K21-' + doc['id']
                    state['docs'].extend(part.docs)
                    dump(out / 'index.json', state)
                    dump(out / 'pages.json', json.loads((old / 'pages.json').read_text('utf8')) + records)
                    np.save(out / 'vectors.npy', np.vstack([np.load(old / 'vectors.npy'), part.v]))
            freeze(version, stage)
            dest = location(version, ROOT)
            dest.parent.mkdir(exist_ok=True)
            location(version, stage).rename(dest)
            print(version, verify(version)['indices'])

if __name__ == '__main__':
    main()
