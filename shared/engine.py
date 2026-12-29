from collections import Counter, defaultdict
import math
import re
import json
from time import perf_counter
import numpy as np
from offline.documents import clean, chunks
from shared.models import E5, CROSS, QWEN, encode, generate


def terms(text):
    return re.findall(r"\w+", clean(text).casefold())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def build(records, folder, model=E5, **config):
    docs = chunks(records, model=model, **config)
    folder.mkdir(parents=True, exist_ok=True)
    vectors = encode([d["text"] for d in docs], model) if model else None
    if model:
        np.save(folder/"vectors.npy", vectors)
    dump(folder/"pages.json", records)
    dump(folder/"index.json", {"model":model, "config":config, "docs":docs})
    return Engine(docs, vectors, model)


def restore(folder):
    state = json.loads((folder/"index.json").read_text("utf8"))
    model = state["model"]
    return Engine(state["docs"], np.load(folder/"vectors.npy") if model else None, model)


class Engine:
    def __init__(self, docs, vectors=None, model=""):
        self.docs, self.v, self.model = docs, vectors, model
        self.inv = defaultdict(dict)
        self.lengths = []
        for i,d in enumerate(docs):
            tokens = terms(d["text"])
            self.lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.inv[term][i] = tf
        self.avg = np.mean(self.lengths) or 1

    def bm25(self, query, k1=1.5, b=.75):
        n = len(self.docs)
        scores = np.zeros(n)
        for t in set(terms(query)):
            hits = self.inv.get(t, {})
            idf = math.log(1+(n-len(hits)+.5)/(len(hits)+.5))
            for i,tf in hits.items():
                scores[i] += idf*tf*(1+k1)/(tf+k1*(1-b+b*self.lengths[i]/self.avg))
        return scores

    def search(self, q, method="rrf", k=5, pool=20, rerank=False, alpha=.5,
               doc=None, vector=None,tag=None):
        if not terms(q) or not 0 < k <= pool or not 0 <= alpha <= 1:
            raise ValueError("Kiểm tra câu hỏi, 0 < k <= pool và alpha trong [0,1].")
        ids = [i for i,d in enumerate(self.docs) if (not doc or d["doc"]==doc)
               and (not tag or d.get("tag")==tag)]
        bm = self.bm25(q)
        dense = np.zeros(len(bm))
        if method != "bm25":
            if self.v is None:
                raise ValueError("Hãy index lại với E5 hoặc chọn bm25.")
            vector = encode([q], self.model, query=True)[0] if vector is None else vector
            dense = self.v @ vector
        lex = sorted((i for i in ids if bm[i]>0), key=lambda i:-bm[i])[:pool]
        sem = sorted(ids, key=lambda i:-dense[i])[:pool] if method!="bm25" else []
        ranks = [{i:r for r,i in enumerate(seq,1)} for seq in (lex,sem)]
        def scale(scores, seq):
            if not seq:
                return {}
            lo,hi = min(scores[seq]),max(scores[seq])
            return {i:(scores[i]-lo)/(hi-lo) if hi>lo else 1. for i in seq}
        left,right = scale(bm,lex),scale(dense,sem)
        candidates = {"bm25":lex, "dense":sem, "rrf":sorted(set(lex+sem)),
                      "weighted":sorted(set(lex+sem))}[method]
        hits = []
        for i in candidates:
            score = {"bm25":bm[i], "dense":dense[i],
                     "rrf":sum(1/(60+r[i]) for r in ranks if i in r),
                     "weighted":(1-alpha)*left.get(i,0)+alpha*right.get(i,0)}[method]
            hits.append(dict(**self.docs[i], bm25=float(bm[i]), dense=float(dense[i]),
                             lex_rank=ranks[0].get(i), dense_rank=ranks[1].get(i), score=float(score)))
        hits.sort(key=lambda h:-h["score"])
        hits = hits[:pool]
        for j,h in enumerate(hits,1):
            h["before"] = j
        if hits and rerank:
            scores = encode([h["text"] for h in hits], CROSS, cross_query=q)
            for h,s in zip(hits,scores):
                h["cross"] = float(s)
            hits.sort(key=lambda h:-h["cross"])
        return hits[:k]


def select(hits, budget):
    seen, selected = set(), []
    for h in hits:
        text = clean(h["text"])
        n = len(text.split())
        if n<=budget and text not in seen:
            selected.append(h)
            budget -= n
            seen.add(text)
    return selected


REFUSAL = "Không đủ bằng chứng."


def answer(q, context, llm=QWEN, style="cite"):
    source = "\n".join(f'[S{i}] {h["text"]}' for i,h in enumerate(context,1))
    instruction = "Trả lời ngắn gọn bằng tiếng Việt."
    if style in ("ground","cite"):
        instruction += f' Chỉ dùng thông tin trong nguồn. Nếu thiếu dữ liệu hãy ghi "{REFUSAL}"'
    if style=="quote":
        instruction = ('Chép nguyên văn một câu từ nguồn trả lời câu hỏi, kèm mã [S1] hoặc mã nguồn tương ứng. '
                       f'Nếu không có câu phù hợp, ghi "{REFUSAL}"')
    if style=="cite":
        instruction += " Dẫn mã [S1], [S2] tương ứng sau mỗi kết luận."
    prompt = f"{instruction}\nNguồn dữ liệu:\n{source}\nCâu hỏi: {q}\nTrả lời:"
    if style=="quote":
        passages = "\n".join(f'[S{i}] ({h["doc"]}, p.{h["page"]}) {h["text"]}' for i,h in enumerate(context,1))
        prompt = ("Copy ONE Vietnamese sentence verbatim from the passages that answers the question. "
                  "Include its [S1] or corresponding passage label. Do not explain. "
                  f"If not found output: {REFUSAL}\nPassages:\n{passages}\nQuestion: {q}\nQuote:")
    start = perf_counter()
    if llm:
        text, tokens = generate(prompt, llm)
    else:
        text = "[S1] "+context[0]["text"] if context else REFUSAL
        tokens = None
    raw_answer = text
    auto_source = False
    if llm and style=="quote" and "[S" not in text and text!=REFUSAL:
        exact = [i for i,h in enumerate(context,1) if text.strip(' “”"')==h["text"]]
        if len(exact)==1:
            text = f"[S{exact[0]}] "+text
            auto_source = True
    ids = [int(x) for x in re.findall(r"\[S(\d+)\]", text)]
    refs = [dict(source=f"S{i}", doc=context[i-1]["doc"], page=context[i-1]["page"],
                 **{k:context[i-1][k] for k in ("tag","region_id","bbox","row","row_bbox","column_id","review") if k in context[i-1]},
                 quote=context[i-1]["text"]) for i in ids if 1<=i<=len(context)]
    blocked = False
    if style=="quote" and llm and text!=REFUSAL:
        quote = re.sub(r"\[S\d+\]", "", text).strip(' “”"\n')
        if len(ids)!=1 or not refs or not quote or quote not in refs[0]["quote"]:
            blocked = True
            text = "Đã chặn đầu ra vì thiếu mã nguồn hoặc trích đoạn không khớp."
    return dict(prompt=prompt, answer=text, raw_answer=raw_answer, blocked=blocked, auto_source=auto_source,
                prompt_tokens=tokens, citations=refs,
                valid_ids=bool(ids) and len(ids)==len(refs), refused=text.strip()==REFUSAL,
                generator=llm or "extract-top1", generation_ms=round((perf_counter()-start)*1000,1))


def ask(engine,q,method="rrf",k=3,budget=350,llm=QWEN,style="cite",**options):
    start = perf_counter()
    hits = engine.search(q,method,k,**options)
    context = select(hits,budget)
    elapsed = (perf_counter()-start)*1000
    return dict(question=q, terms=terms(q), retrieval_ms=round(elapsed,2), method=method,
                hits=hits, context_ids=[h["id"] for h in context], **answer(q,context,llm,style))
