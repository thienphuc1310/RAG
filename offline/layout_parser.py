"""Layout analysis in unrotated PDF points. Detection precedes content routing."""
import re
import numpy as np

SCALE = 2


def mid(box, axis=0):
    return (box[axis]+box[axis+2])/2


def inside(box, outer):
    return outer[0] <= mid(box) <= outer[2] and outer[1] <= mid(box,1) <= outer[3]


def union(boxes):
    return [min(x[0] for x in boxes),min(x[1] for x in boxes),
            max(x[2] for x in boxes),max(x[3] for x in boxes)]


def points(box):
    return [round(float(x),2) for x in box]


def crop(image, box):
    x,y,r,b = [max(0,round(n*SCALE)) for n in box]
    return np.ascontiguousarray(image[y:b,x:r])


def grid_tables(image):
    """Detect connected ruled grids in scans as well as vector PDFs."""
    import cv2
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    bw = cv2.threshold(gray,195,255,cv2.THRESH_BINARY_INV)[1]
    def lines(w,h):
        return cv2.morphologyEx(bw,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(w,h)))
    h,v = lines(45,1),lines(1,30)
    def centers(hist):
        idx = np.flatnonzero(hist)
        return [int(round(float(a.mean()))) for a in np.split(idx,np.where(np.diff(idx)>3)[0]+1) if len(a)]
    contours,_ = cv2.findContours(h|v,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x,y,w,height = cv2.boundingRect(contour)
        if w<100 or height<48:
            continue
        xs = centers(np.count_nonzero(v[y:y+height,x:x+w],axis=0)>.42*height)
        ys = centers(np.count_nonzero(h[y:y+height,x:x+w],axis=1)>.55*w)
        if min(len(xs),len(ys))<3 or min(np.diff(xs))<8 or min(np.diff(ys))<8:
            continue
        xs=[(x+i)/SCALE for i in xs]
        ys=[(y+i)/SCALE for i in ys]
        cells = [[[l,t,r,b] for l,r in zip(xs,xs[1:])] for t,b in zip(ys,ys[1:])]
        yield dict(tag="TABLE", bbox=[xs[0],ys[0],xs[-1],ys[-1]], cells=cells,
                   detector="ruled_grid", review=False)


def native_lines(page):
    import pymupdf
    for bi,block in enumerate(page.get_text("dict",flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]):
        for ln in block.get("lines",[]):
            spans=ln["spans"]
            value="".join(s["text"] for s in spans).strip()
            if value:
                yield dict(bbox=points(ln["bbox"]),text=value,size=max(s["size"] for s in spans),block=bi)


def optical(image):
    from offline.documents import reader
    if min(image.shape[:2])<5:
        return []
    result=[]
    for i,(coords,t,conf) in enumerate(reader().readtext(image,detail=1)):
        xs,ys=zip(*coords)
        result.append(dict(text=t,block=i,bbox=points(np.array([min(xs),min(ys),max(xs),max(ys)])/SCALE),
                           size=float((max(ys)-min(ys))/SCALE),ocr_score=round(float(conf),3)))
    return result


def order_regions(regions,width):
    """Split into full-width bands, then order adjacent columns left to right."""
    ordered=sorted(regions,key=lambda r:(r["bbox"][1],r["bbox"][0]))
    split=width/2
    for r in ordered:
        r["column_id"]=None
    for i,a in enumerate(ordered):
        x,t,u,b=a["bbox"]
        if u>split or a["tag"] not in ("TEXT","HEADING","LIST"):
            continue
        for z in ordered:
            l,y,r,h=z["bbox"]
            if l>=split and l-u>width*.025 and min(b,h)>max(t,y) and z["tag"] in ("TEXT","HEADING","LIST"):
                a["column_id"]="L"
                z["column_id"]="R"
    out=[]
    band=[]
    for r in ordered+[None]:
        if r and r["column_id"]:
            band.append(r)
            continue
        out.extend(sorted(band,key=lambda a:a["column_id"]))
        band=[]
        if r:
            out.append(r)
    return out


def manual_regions(items,width,height):
    """Explicit PDF-point boundaries for scans, diagrams and borderless tables."""
    for item in items:
        tag=item["tag"]
        if tag=="TABLE":
            xs,ys=item["x"],item["y"]
            if any(len(axis)<3 or any(a>=b for a,b in zip(axis,axis[1:])) for axis in (xs,ys)):
                raise ValueError("Cần ít nhất ba biên tăng dần trên mỗi trục của bảng.")
            box=[xs[0],ys[0],xs[-1],ys[-1]]
            extra={"cells":[[[a,t,b,u] for a,b in zip(xs,xs[1:])] for t,u in zip(ys,ys[1:])]}
        elif tag in ("FIGURE","IGNORE"):
            box=item["bbox"]
            extra={"description":item.get("description","")}
        else:
            raise ValueError("Vùng thủ công hỗ trợ TABLE, FIGURE và IGNORE.")
        if not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
            raise ValueError(f"Vùng nằm ngoài trang: {box}")
        yield dict(tag=tag,bbox=box,detector="manual",review=False,**extra)


def parse(page, image, mode, overrides=()):
    width,height=page.rect.width,page.rect.height
    regions=list(manual_regions(overrides,width,height))
    for table in grid_tables(image):
        if not any(inside(table["bbox"],r["bbox"]) or inside(r["bbox"],table["bbox"]) for r in regions):
            regions.append(table)
    scanned=False
    for obj in page.get_image_info():
        box=points(obj["bbox"])
        w,h=box[2]-box[0],box[3]-box[1]
        if w*h>.72*width*height:
            scanned=True
            continue
        if min(w,h)<15 or any(inside(box,r["bbox"]) for r in regions):
            continue
        regions.append(dict(tag="FIGURE",bbox=box,detector="embedded_image",review=True))
    lines=list(native_lines(page))
    use_ocr=mode=="always" or (mode=="auto" and (not lines or
              (scanned and sum(len(l["text"]) for l in lines)<50)))
    if use_ocr:
        lines=optical(image)
    size=np.median([l["size"] for l in lines]) if lines else 12
    blocks=[]
    for line in lines:
        box=line["bbox"]
        if any(inside(box,r["bbox"]) for r in regions):
            continue
        t=line["text"]
        if box[1]>.92*height and re.fullmatch(r"(?:Trang\s*)?\d+(?:\s*/\s*\d+)?",t,re.I):
            tag="PAGE_NUMBER"
        elif re.match(r"^(?:Bảng|Hình|Figure|Table)\s*\d+[\s.:–-]",t,re.I):
            tag="CAPTION"
        elif line["size"]>1.17*size or re.match(r"^(?:Điều|Chương)\s+[\dIVX]+\b",t,re.I):
            tag="HEADING"
        elif re.match(r"^(?:[•▪–-]|\d+[.)])\s+",t):
            tag="LIST"
        else:
            tag="TEXT"
        prev=blocks[-1] if blocks else None
        if (prev and prev["block"]==line["block"] and tag==prev["tag"]=="TEXT"
            and abs(box[0]-prev["bbox"][0])<28 and box[1]>=prev["bbox"][3]-3):
            prev["text"]+="\n"+t
            prev["bbox"]=union([prev["bbox"],box])
        else:
            blocks.append(dict(**line,tag=tag,detector="ocr" if use_ocr else "pdf",
                               review=line.get("ocr_score",1)<.65))
    regions=order_regions(regions+blocks,width)
    for i,r in enumerate(regions,1):
        r.update(order=i,region_id=f"P{page.number+1:03d}-R{i:03d}")
    for region in regions:
        if region["tag"] not in ("TABLE","FIGURE"):
            continue
        pattern=r"^(Bảng|Table)" if region["tag"]=="TABLE" else r"^(Hình|Figure)"
        x,t,u,b=region["bbox"]
        choices=[]
        for cap in regions:
            if cap["tag"]!="CAPTION" or "parent" in cap or not re.match(pattern,cap["text"],re.I):
                continue
            l,y,r,h=cap["bbox"]
            gap=min(abs(t-h),abs(b-y))
            if gap<55 and min(u,r)>max(x,l):
                choices.append((gap,cap))
        if choices:
            cap=min(choices,key=lambda pair:pair[0])[1]
            cap["parent"]=region["region_id"]
            region.update(caption=cap["text"],caption_id=cap["region_id"])
    return regions


def parse_page(page, mode, assets=None, overrides=()):
    import pymupdf
    from offline.region_router import route
    original=page.rotation
    try:
        page.set_rotation(0)
        pix=page.get_pixmap(matrix=pymupdf.Matrix(SCALE,SCALE),colorspace=pymupdf.csRGB,alpha=False)
        image=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
        regions=parse(page,image,mode,overrides)
        if assets:
            assets.mkdir(parents=True,exist_ok=True)
            pix.save(str(assets/f"p{page.number+1}.png"))
        route(page,image,regions,mode,assets)
        return dict(width=page.rect.width,height=page.rect.height,rotation=original,regions=regions,
                    raw="\n".join(u["text"] for r in regions for u in r["units"]))
    finally:
        page.set_rotation(original)
