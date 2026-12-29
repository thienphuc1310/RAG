"""Tra cứu học phần theo khóa. Chạy từ thư mục gốc của dự án."""
import re,sqlite3,json,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from offline.snapshot import verify
from shared.engine import restore,Engine,REFUSAL
from shared.models import encode,generate,CROSS
from online.query import folded,extract,NAME,CODE,CREDIT,attribute,program_total
OUT=Path('trial-g1')
BASE=Path('snapshots/G1/runs')
def cohort(d):
    return re.search(r'K\d\d',d['doc'])[0]
def years(q):
    return sorted(set('K'+v for v in re.findall(r'\b(?:k|khoa)\s*(?:20)?(\d\d)\b',folded(q))))
def strip(q):
    return re.sub(r'\b(?:k|khoa)\s*(?:20)?\d\d\b','',folded(q)).strip()
def store(e):
    OUT.mkdir(exist_ok=True)
    db=sqlite3.connect(OUT/'points.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS points(id TEXT PRIMARY KEY, cohort TEXT, source TEXT, payload TEXT, content TEXT, vector BLOB)')
    db.execute('CREATE INDEX IF NOT EXISTS by_cohort ON points(cohort)')
    heading=''
    rows=[]
    for i,d in enumerate(e.docs):
        def neighbor(j):
            return e.docs[j]['id'] if 0<=j<len(e.docs) and e.docs[j]['doc']==d['doc'] else None
        if not neighbor(i-1):heading=''
        if d.get('tag') in ['HEADING','TITLE']:heading=d['text']
        m=dict(doc_hash=d['version'],year=2000+int(cohort(d)[1:]),page=d['page'],tag=d.get('tag'),bbox=d.get('row_bbox',d.get('bbox')),heading_path=heading,parent_id=cohort(d)+'-'+d.get('region_id',str(d['page'])),prev_chunk_id=neighbor(i-1),next_chunk_id=neighbor(i+1))
        rows.append((d['id'],cohort(d),d['doc'],json.dumps(m,ensure_ascii=False),d['text'],e.v[i].tobytes()))
    with db:
        db.executemany('INSERT OR REPLACE INTO points VALUES(?,?,?,?,?,?)',rows)
    assert db.execute('SELECT COUNT(*) FROM points').fetchone()[0]==len(rows)
    return db
def render(facts,use_llm):
    lines=[]
    for f in facts:
        prefix=f['year']+' · '+f['title']
        val=f['value']
        cite=f" [{f['source']}, tr. {f['page']}, {f['id']}]"
        body=prefix+' — '+val
        if use_llm:
            from shared.models import load,QWEN
            config=load(QWEN,'llm')[1].generation_config
            config.temperature,config.top_p,config.top_k=1.,1.,50
            out,_=generate('Chỉ ghi lại chính xác một dòng sau, không giải thích.\n'+body)
            if out==body:body=out
            f['llm_exact']=out==body
            f['draft']=out
        lines.append(body+cite)
    return '\n'.join(lines)
def cell_title(d):
    import pymupdf
    for field in d.get('fields',[]):
        if re.sub('[^a-z]','',field['key'].lower()) not in NAME:continue
        x,y,u,v=field['bbox']
        with pymupdf.open(BASE.parent/'data/fie'/d['doc']) as pdf:
            words=pdf[d['page']-1].get_text('words',sort=True)
        return ' '.join(t for a,b,c,e,t,*_ in words if x<=a and c<=u and y<=b and e<=v)
    return ''

class Search:
    def __init__(self):
        verify('G1')
        self.e=restore(BASE/'fie/index')
        self.db=store(self.e)
        self.sources={y:s for y,s in self.db.execute('SELECT DISTINCT cohort,source FROM points')}
        self.cache={}
    def vector(self,q):
        if q not in self.cache:self.cache[q]=encode([q],query=True)[0]
        return self.cache[q]
    def turn(self,q,history='',llm=False):
        start=perf_counter()
        ys=years(q)
        follow=bool(history and (folded(strip(q)) in ('','con','con thi sao','thi sao') or re.search(r'\b(mon|hoc phan) (do|nay|ay)\b',folded(q))))
        if follow:
            if not ys:ys=years(history)
            if not attribute(q):q=strip(history)+' '+' '.join(ys)
            else:q=strip(history).split('bao nhieu')[0]+' '+q
        ylist=ys
        r=dict(query=q,hits={},facts=[])
        def finish(kind,ans):
            return dict(r,status=kind,answer=ans,ms=round(1000*(perf_counter()-start),2))
        if any(y not in self.sources for y in ylist):return finish('refuse','Kho chỉ có K21 và K25. '+REFUSAL)
        if not ylist:return finish('clarify','Bạn muốn hỏi K21 hay K25?')
        attr=attribute(q)
        for y in ylist:
            text=strip(q)
            if not text:return finish('clarify','Bạn muốn hỏi học phần nào?')
            if program_total(text):text='total program credits'
            if len(ylist)>1:text=re.sub(r'\b(so sanh|giua|va)\b',' ',text).strip()
            source=self.db.execute('SELECT source FROM points WHERE cohort=? LIMIT 1',(y,)).fetchone()[0]
            pool=self.e.search(text,doc=source,vector=self.vector(text),pool=12,k=12)
            scores=encode([d['text'] for d in pool],CROSS,cross_query=text)
            ranked=[pool[i] for i in np.argsort(-scores)]
            r['hits'][y]=dict(rrf=[d['id'] for d in pool],cross=[d['id'] for d in ranked],scores=[float(s) for s in sorted(scores,reverse=True)])
            # Exact course name/code is stronger evidence than a similar title.
            candidates=[]
            for d in ranked:
                name,code,credit=[extract(d,a) for a in (NAME,CODE,CREDIT)]
                if program_total(text):
                    m=re.search(r'Total program credits:\s*(\d+)',d['text'],re.I)
                    if m:candidates.append((d,'Toàn chương trình',m[1]+' tín chỉ'))
                    continue
                if not name or not code:continue
                if not any(' '+folded(x)+' ' in ' '+text+' ' for x in (name,code)):
                    if not (set(folded(name).split()) & set(text.split())):continue
                    actual=cell_title(d)
                    if not actual or ' '+folded(actual)+' ' not in ' '+text+' ':continue
                    r.setdefault('repairs',[]).append(dict(id=d['id'],before=name,after=actual))
                    name=actual
                if attr==CREDIT and re.match(r'^\d+',credit):v=re.match(r'^\d+',credit)[0]+' tín chỉ'
                elif attr==CODE:v=code
                elif attr==NAME:v=name
                else:continue
                candidates.append((d,name,v))
            h=r['hits'][y]
            h['top3']=list(dict.fromkeys([d['id'] for d,_,_ in candidates]+h['cross']))[:3]
            if not candidates or len({v for _,_,v in candidates})!=1:continue
            d,name,v=candidates[0]
            r['facts'].append(dict(year=y,id=d['id'],page=d['page'],source=d['doc'],title=name,value=v,text=d['text']))
        if len(r['facts'])!=len(ylist):return finish('refuse',REFUSAL+' Hãy ghi rõ tên môn, khóa và thông tin cần tra.')
        return finish('answer',render(r['facts'],llm))
if __name__=='__main__':
    s=Search();prev=''
    print('RAG K21 + K25 | /new đặt lại | /exit thoát')
    while True:
        try:q=input('Bạn > ').strip()
        except (EOFError,KeyboardInterrupt):break
        if q=='/exit':break
        if q=='/new':prev='';continue
        if not q:continue
        a=s.turn(q,prev,'--llm' in sys.argv)
        print(a['answer'])
        if a['status']=='clarify' or a['status']=='answer':prev=a['query']
