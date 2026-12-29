"""Versioned FIE corpus and experiment snapshots. Run from the project root."""
import argparse, hashlib, json, re, shutil, tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'corpus_snapshot.json'
DATA = Path('data/fie')
VARIANTS = ('fie','fie-flat')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inventory(root):
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*')) if p.is_file()}

def location(name,root):
    if not re.fullmatch(r'G[0-9]+',name):
        raise ValueError('Mã phải có dạng G0, G1, ...')
    return root/'snapshots'/name

def indices(root,files):
    import numpy as np
    info={}
    for v in VARIANTS:
        folder=root/'runs'/v/'index'
        state=json.loads((folder/'index.json').read_text('utf8'))
        docs=state['docs']
        pages=json.loads((folder/'pages.json').read_text('utf8'))
        for rows in (pages,docs):
            if not rows or {(x['doc'],x['version']) for x in rows} != set(files.items()):
                raise ValueError('Chỉ mục khác nguồn: '+v)
        mat=np.load(folder/'vectors.npy',mmap_mode='r',allow_pickle=False)
        if mat.ndim!=2 or len(mat)!=len(docs):
            raise ValueError('Sai kích thước ma trận: '+v)
        info[v]=dict(model=state['model'],config=state['config'],shape=list(mat.shape),pages=len(pages))
    return info

def freeze(name,root=ROOT,corpus_only=False):
    dest=location(name,root)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError('Đã có '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage=Path(td)/'stage'
        shutil.copytree(root/DATA,stage/DATA)
        files=inventory(stage/DATA)
        if not files or not all(Path(k).suffix.lower()=='.pdf' and '/' not in k for k in files):
            raise ValueError('data/fie cần chứa các PDF trực tiếp')
        info={}
        if not corpus_only:
            for v in VARIANTS:
                path=Path('runs')/v/'index'
                shutil.copytree(root/path,stage/path)
            info=indices(stage,files)
        manifest=dict(snapshot=name,created_utc=datetime.now(timezone.utc).isoformat(),
            documents=[dict(id=f'D{i:03}',source=(DATA/k).as_posix(),sha256=h) for i,(k,h) in enumerate(files.items(),1)],
            indices=info,files=inventory(stage))
        (stage/MANIFEST).write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
        if inventory(root/DATA)!=files:
            raise ValueError('Nguồn thay đổi khi lưu')
        stage.rename(dest)
    return manifest

def verify(name,root=ROOT,live=False,experiment=False):
    folder=location(name,root)
    m=json.loads((folder/MANIFEST).read_text('utf8'))
    actual=inventory(folder)
    actual.pop(MANIFEST)
    if m['snapshot']!=name or actual!=m['files']:
        raise ValueError('Kho lưu không khớp manifest '+name)
    if live or experiment:
        if inventory(root/DATA)!=inventory(folder/DATA):
            raise ValueError('Danh sách hoặc nội dung PDF khác '+name)
    if experiment:
        if not m['indices']:
            raise ValueError('Mốc chỉ có PDF')
        for key,h in actual.items():
            if not key.startswith('metrics/') and digest(root/key)!=h:
                raise ValueError('Đầu vào khác '+name+': '+key)
        for v in VARIANTS:
            if inventory(root/'runs'/v/'index')!=inventory(folder/'runs'/v/'index'):
                raise ValueError('Chỉ mục thay đổi '+v)
    return m

def restore(name,target,root=ROOT):
    m=verify(name,root)
    target=target.resolve()
    if (root/'snapshots').resolve() in (target,*target.parents):
        raise ValueError('Đích nằm trong kho lưu')
    if target.exists():
        raise FileExistsError('Chọn thư mục đích mới')
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        stage=Path(td)/'stage'
        shutil.copytree(location(name,root),stage)
        actual=inventory(stage)
        actual.pop(MANIFEST)
        if actual!=m['files']:
            raise ValueError('Bản phục hồi sai')
        stage.rename(target)
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','verify','check','restore'])
    p.add_argument('name')
    p.add_argument('--corpus-only',action='store_true')
    p.add_argument('--to',type=Path)
    a=p.parse_args()
    try:
        if a.action=='freeze': m=freeze(a.name,corpus_only=a.corpus_only)
        elif a.action=='restore':
            if not a.to: p.error('Cần --to thư_mục_mới')
            m=restore(a.name,a.to)
        else: m=verify(a.name,live=a.action=='check')
        print('OK',a.name,len(m['documents']),'PDF',m['indices'])
    except (ValueError,OSError,KeyError) as exc:
        p.error(str(exc))
