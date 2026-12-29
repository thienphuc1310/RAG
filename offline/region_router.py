"""Tag → handler → independently indexable units with provenance."""
import re
import unicodedata
from offline.layout_parser import crop, inside, optical, union


def normalize(t):
    return re.sub(r"[ \t]+"," ",unicodedata.normalize("NFC",t).replace("\u00ad","")).strip()


def process_table(page,image,region,mode):
    cells=region["cells"]
    rows=[]
    for line in cells:
        values=[]
        for x,y,u,v in line:
            value=page.get_textbox((x+1,y+1,u-1,v-1)) if mode!="always" else ""
            values.append(normalize(value.replace("\n"," ")))
        rows.append(values)
    if mode=="always" or (mode=="auto" and any(not v for row in rows for v in row)):
        labels=optical(crop(image,region["bbox"]))
        x,y=region["bbox"][:2]
        for i,line in enumerate(cells):
            for j,box in enumerate(line):
                if not rows[i][j]:
                    local=[box[0]-x,box[1]-y,box[2]-x,box[3]-y]
                    rows[i][j]=" ".join(z["text"] for z in labels if inside(z["bbox"],local))
        region["review"]=True
        region["used_ocr"]=True
    region["rows"]=rows
    if any(not v for row in rows for v in row):
        region["review"]=True
    keys=[v or f"Cột {j+1}" for j,v in enumerate(rows[0])]
    units=[]
    for i,row in enumerate(rows[1:],1):
        if not any(row):
            continue
        fields=[]
        for j,(key,value) in enumerate(zip(keys,row)):
            field=dict(key=key,value=value,bbox=cells[i][j])
            # Only interpret thousands separators in an explicitly monetary column.
            if re.search(r"phí|tiền|đơn giá",key,re.I) and re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{3})+",value):
                field["amount"]=int(value.replace(".",""))
            fields.append(field)
        sentence=" | ".join(f'{f["key"]}: {f["value"]}' for f in fields)
        units.append(dict(text=region.get("caption","Bảng")+" | "+sentence,row=i,
                          fields=fields,row_bbox=union(cells[i])))
    return units


def process_figure(image,r,mode,assets):
    from PIL import Image
    part=crop(image,r["bbox"])
    if not part.size:
        return []
    if assets:
        r["asset"]=r["region_id"]+".png"
        Image.fromarray(part).save(assets/r["asset"])
    labels=optical(part) if mode!="off" else []
    r["labels"]=labels
    pieces=[r.get("caption",""),r.get("description","")]
    if labels:
        pieces.append("Nhãn OCR: "+", ".join(normalize(l["text"]) for l in labels))
    text=" | ".join(s for s in pieces if s)
    return [dict(text=text)] if text else []


def route(page,image,regions,mode,assets):
    headers={}
    for r in regions:
        tag=r["tag"]
        col=r["column_id"]
        r["units"]=[]
        if tag in ("PAGE_NUMBER","IGNORE") or (tag=="CAPTION" and "parent" in r):
            r["handler"]="metadata_only"
        elif tag=="TABLE":
            r["handler"]="grid_to_rows"
            r["units"]=process_table(page,image,r,mode)
        elif tag=="FIGURE":
            r["handler"]="crop_caption_ocr"
            r["units"]=process_figure(image,r,mode,assets)
        else:
            value=normalize(r["text"])
            if tag=="HEADING":
                if col is None:
                    headers.clear()
                headers[col]=value
                r["handler"]="heading"
            elif tag=="LIST":
                r["handler"]="keep_list"
            else:
                r["handler"]="column_text" if col else "paragraph"
                value=re.sub(r"(?<![.!?])\n(?=\S)"," ",value)
            if tag in ("TEXT","LIST") and col in headers:
                r["heading"]=headers[col]
                value=headers[col]+" — "+value
            if value:
                r["units"]=[dict(text=value)]


def units(record):
    if "regions" not in record:
        yield record
        return
    base={k:record[k] for k in ("doc","version","page","method")}
    keys=("tag","region_id","bbox","column_id","handler","order","heading","caption_id","asset","review")
    for r in record["regions"]:
        for unit in r["units"]:
            yield dict(**base,**{k:r[k] for k in keys if k in r},
                       **{k:v for k,v in unit.items() if k!="text"},raw=unit["text"])
