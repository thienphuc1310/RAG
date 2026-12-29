import re
import unicodedata
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from shared.models import encode, E5


def clean(text):
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    return "\n".join(" ".join(x.split()) for x in text.splitlines() if x.strip())


@lru_cache
def reader():
    import easyocr
    return easyocr.Reader(["vi", "en"], gpu=False)


def pages(folder, ocr="auto", tables=False, layout=True, assets=None):
    for path in sorted(Path(folder).iterdir()):
        ext = path.suffix.lower()
        if ext not in {".txt", ".md", ".pdf"}:
            continue
        version = hashlib.sha256(path.read_bytes()).hexdigest()
        if ext != ".pdf":
            text = path.read_text(encoding="utf-8-sig")
            yield dict(doc=path.name, page=1, version=version, method="text", raw=text)
            continue
        import pymupdf
        sidecar=path.with_suffix(".layout.json")
        overrides=json.loads(sidecar.read_text("utf-8-sig")) if layout and sidecar.exists() else {}
        with pymupdf.open(path) as pdf:
            for page in pdf:
                if layout:
                    from offline.layout_parser import parse_page
                    sub = path.name+"-"+version[:10]
                    parsed = parse_page(page,ocr,assets/sub if assets else None,
                                        overrides.get(str(page.number+1),[]))
                    yield dict(doc=path.name,page=page.number+1,version=version,method="layout",
                               asset_folder=sub,**parsed)
                    continue
                raw = page.get_text(sort=True)
                method = "pdf"
                if ocr == "always" or (ocr == "auto" and len(raw.strip()) < 15):
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csRGB)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                    raw = "\n".join(reader().readtext(rgb, detail=0))
                    method = "ocr"
                if tables:
                    for table in page.find_tables().tables:
                        raw += "\n" + table.to_markdown()
                        method += "+table"
                yield dict(doc=path.name, page=page.number+1, version=version, method=method, raw=raw)


def chunks(records, method="article", size=100, overlap=15, model=E5, raw=False):
    """Offsets refer to the selected text unit (region/row, or page in flat mode)."""
    from offline.region_router import units
    if not 0 <= overlap < size:
        raise ValueError("Cần 0 <= overlap < size")
    results = []
    for record in (unit for page in records for unit in units(page)):
        text = record["raw"] if raw else clean(record["raw"])
        boundaries = []
        if method == "article":
            boundaries = [m.start() for m in re.finditer(r"(?im)^điều\s+\d+\b", text)]
        elif method == "semantic":
            sentences = list(re.finditer(r"[^.!?\n]+[.!?]*", text))
            if len(sentences) > 1:
                v = encode([s.group() for s in sentences], model)
                boundaries = [sentences[i].start() for i in range(1, len(v)) if v[i] @ v[i-1] < .84]
        bounds = sorted(set([0, *boundaries, len(text)]))
        for left, right in zip(bounds, bounds[1:]):
            words = list(re.finditer(r"\S+", text[left:right]))
            start = 0
            while start < len(words):
                end = min(len(words), start+size)
                if method == "recursive" and end < len(words):
                    for pattern in (r"\n", r"[.!?]", r"[,;:]"):
                        cut = next((i for i in range(end, start+max(overlap,size//2), -1)
                                    if re.search(pattern, text[left+words[i-1].start():left+words[i].start()])), None)
                        if cut:
                            end = cut
                            break
                a, b = left+words[start].start(), left+words[end-1].end()
                meta = {k:v for k,v in record.items() if k != "raw"}
                results.append(dict(**meta, id=f"C{len(results)+1:04d}", start=a, end=b, text=text[a:b]))
                if end == len(words):
                    break
                start = end-overlap
    if not results:
        raise ValueError("Kho trống. Kiểm tra PDF/TXT/MD hoặc bật OCR.")
    return results
