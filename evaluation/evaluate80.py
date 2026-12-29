from online.answer import *
from pathlib import Path
import json,hashlib
p=Path('evaluation/holdout80.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='dc97f25b0b9ecade4dfeda319af5078ea9d542b7ac852e54a5f72ea7e2b5f7a5'
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
rag=Rag()
cases=json.loads(p.read_text('utf8'))
for i in range(0,len(cases),4):
    rows=[]
    for c in cases[i:i+4]:
        t=perf_counter()
        r=rag.prepare(c['q'],c['history'])
        r['retrieval_ms']=round(1000*(perf_counter()-t))
        rows.append(r)
    active=[r for r in rows if r['context']]
    if active:
        drafts=generate_batch([prompt(r,b) for r in active for b in (False,True)])
        for j,r in enumerate(active):r['alone'],r['rag']=drafts[j*2:j*2+2]
    for c,r in zip(cases[i:i+4],rows):
        r.update(verify_answer(r,r.get('rag','')))
        (out/(c['id']+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2),'utf8')
    print(i+4,flush=True)
