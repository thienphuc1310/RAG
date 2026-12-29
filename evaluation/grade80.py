import sys,csv,json,re
from pathlib import Path
from collections import Counter
folder=Path(sys.argv[1])
read=lambda f:json.loads(Path(f).read_text('utf8'))
def norm(s):
    return re.sub(r'\s*,\s*',',',s.strip().rstrip('.').upper())
def supported(row,g,k):
    for f in row['facts']:
        if f['year']!=g['year'] or f['id']+' | '+f['text'] not in row['context']:continue
        if g['code'] not in f['text'] or g['code'] not in f['text'].split(' | Prerequisite')[0]:continue
        if g['name'].lower() not in f['text'].lower():continue
        if k=='code' and f['value']==g['code']:return True
        if k!='code' and f['value']==g['credit']+' tín chỉ' and re.search(r'\bcredit\s*s?\s*:\s*'+g['credit']+r'\b',f['text'],re.I):return True
    return False
rows=[]
for c in read('evaluation/holdout80.json'):
    f=folder/(c['id']+'.json')
    if not f.exists():continue
    r=read(f);k=c['kind'];gs=c['gold']
    v=[g['code' if k=='code' else 'credit'] for g in gs]
    expected=str(sum(map(int,v))) if k=='sum' else ','.join(v)
    row=dict(id=c['id'],kind=k,history=c['history'],question=c['q'],expected=expected or k,alone=r.get('alone',''),rag=r.get('rag',''),final=r['value'] or r['mode'],mode=r['mode'])
    if gs:
        assert 'alone' in r and 'rag' in r
        check=all(supported(r,g,k) for g in gs)
        for col in ('alone','rag','final'):row[col+'_ok']=int(norm(row[col])==expected)
        row['raw_grounded']=int(check and row['rag_ok'])
        row['final_grounded']=int(check and row['final_ok'])
    else: row['control']=int(k==r['mode'])
    rows.append(row)
def stats(rr):
    return dict(n=len(rr),**{a:sum(r.get(a,0) for r in rr) for a in ('alone_ok','rag_ok','final_ok','raw_grounded','final_grounded','control')},modes=dict(Counter(r['mode'] for r in rr)))
res={k:stats([r for r in rows if r['kind']==k]) for k in sorted({r['kind'] for r in rows})}
res['total']=stats([r for r in rows if 'final_ok' in r])
print(json.dumps(res,ensure_ascii=False))
print([r['id'] for r in rows if r.get('final_ok')==0])
if len(rows)==80:
    (folder/'summary.json').write_text(json.dumps(res,indent=2),'utf8')
    with (folder/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+['control']);w.writeheader();w.writerows(rows)
