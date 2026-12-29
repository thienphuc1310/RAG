"""Query normalisation and course field selection."""
import re, unicodedata
from shared.engine import clean, terms

def norm(t):return ' '.join(clean(t).split())
def key(t):return ' '.join(terms(t))
def folded(t):
    return ''.join(c for c in unicodedata.normalize('NFD',key(t).replace('đ','d')) if not unicodedata.combining(c))
REF=re.compile(r'\b(?:m[oô]n|h[oọ]c ph[aầ]n)(?: h[oọ]c)? (?:n[aà]y|[dđ][oó]|[aấ]y)\b',re.I)
def extract(d,attr):
    for f in d.get('fields',[]):
        k=re.sub('[^a-z]','',f['key'].lower())
        if k in attr:return norm(f['value'])
    return ''
NAME=['coursename','coursetitle']
CODE=['courseid','coursesid']
CREDIT=['credit','credits']
PRE=['prerequisite','prerequisites','prereq']
def attribute(q):
    t=folded(q)
    if re.search(r'\b(hoc phi|ngay thi|bao nhieu tien|don gia|gia tien|le phi)\b',t):return []
    if 'tien quyet' in t:return PRE
    if re.search(r'\b(tin chi|tc|credits?|may tin|bao nhieu tin)\b',t):return CREDIT
    if 'ma' in t.split() and not re.search(r'[a-z]{3,}\d{5}',t):return CODE
    if 'ten mon' in t or 'ten hoc phan' in t:return NAME
    return []
def program_total(q):
    t=folded(q)
    if attribute(q)!=CREDIT:return False
    if not re.search(r'\b(tong|toan khoa|ca khoa|chuong trinh|tot nghiep|total program)\b',t):return False
    rest=re.sub(r'\b(tong cong|tong|so|bao nhieu|may|la|co|tin chi|tin|tc|toan khoa|ca khoa|chuong trinh|dao tao|toan bo|cua|can|de|tot nghiep|hoc|tich luy|k25|fie|cntt|nganh|cong nghe thong tin|vay|a|cho minh hoi|total program credits?)\b',' ',t)
    return not rest.strip()
