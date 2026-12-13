"""Narrow source-backed capital relation extraction, not a learned judge.
No country/capital lookup. Only explicit present-tense assertions, in English.
"""
import re
from .direct_evidence import norm, SENTENCE, NEG, META

# A bare name/value, not an entire clause. Avoid swallowing compound claims.
_NAME = r"[\w\-’']+(?:[ \t]+[\w\-’']+|,\s*[A-Z](?:\.[A-Z]){1,4}\.?){0,7}"
_BAD = re.compile(r'\b(?:or|but|which|where|while|because|is|are|was|were|has|have|had|will|became|formerly|former|historical|proposed|planned|temporary|administrative|legislative|judicial|not|never)\b', re.I)
_PREFIX = re.compile(r'^\s*(?:[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4}\s*[·:–-]\s*)')
_CITATION = r'(?:\[[\w]{1,8}\])*'

def _patterns(country=None, source=False):
    c = re.escape(country).replace(r'\ ',r'\s+') if country else _NAME
    c = rf'(?P<country>{c})'
    city = rf'(?P<city>{_NAME})'
    cap = r'capital(?:\s+and\s+largest\s+city|\s+city)?' if source else r'capital(?:\s+city)?'
    end = r'(?=\s*(?:[.!?;]|$))' if not source else r'(?=\s*(?:[.!?;,]|$))'
    # Source tails after commas may contain qualifiers; allow only a plain
    # sentence or a non-assertive trailing phrase below, never a new predicate.
    return [re.compile(p+end,re.I) for p in (
        rf'^\s*(?:the\s+)?{cap}\s+of\s+{c}\s+is\s+{city}{_CITATION}',
        rf'^\s*{city}{_CITATION}\s+is\s+(?:the\s+)?{cap}\s+of\s+{c}{_CITATION}',
        rf'^\s*{c}[’\']s\s+{cap}\s+is\s+{city}{_CITATION}',
        rf'^\s*{city}{_CITATION}\s+is\s+{c}[’\']s\s+{cap}{_CITATION}',
    )]

def _clean(s):
    return bool(s and not _BAD.search(s) and not re.search(r'\band\s+(?:it|they|he|she|there|the)\b',s,re.I) and 1<len(norm(s))<=80)

def parse_capital_claim(text):
    for p in _patterns():
        m=p.match(text)
        if m and not text[m.end():].strip(' .!?;\r\n\t'):
            city=m.group('city');country=m.group('country')
            if _clean(city) and _clean(country):return {'country':country,'city':city,'start':m.start('city'),'end':m.end('city')}
    return None

def extract_capitals(country,text):
    out=[]
    for raw in re.split(r'(?<=[.!?])\s+(?=(?:\[[\w]{1,8}\]\s*)*[A-ZÀ-Ü\"“])|[\n\r]+',text or ''):
        quote=raw.strip()
        if not quote or len(quote)>1200:continue
        s=re.sub(r'^(?:\[[\w]{1,8}\]\s*)+','',_PREFIX.sub('',quote))
        # Do not use speculative, negated or qualified claims as direct proof.
        if META.search(s) or NEG.search(s) or re.search(r'\b(?:former(?:ly)?|historical|proposed|planned|temporary|administrative|legislative|judicial|would|could|may|might|until|previously)\b',s,re.I):continue
        for p in _patterns(country,source=True):
            m=p.match(s)
            if not m:continue
            city=m.group('city')
            # In the absence of entity linking, decline qualifiers/extra predicates.
            if not _clean(city):continue
            tail=s[m.end():].strip()
            if tail and not re.match(r'^[.!?;](?:\s|$)|^,\s+(?:a|an|the|with|located|which)\b',tail,re.I):continue
            out.append({'value':city,'quote':quote});break
    return out

def assess_capital(claim,sources):
    d=parse_capital_claim(claim)
    if not d:return None
    matches=[]
    for s in sources:
        for r in extract_capitals(d['country'],s.get('text','')):
            matches.append({**r,'document_id':s.get('document_id') or s.get('id'),'url':s.get('url','')})
    if not matches:return None
    values={norm(r['value']) for r in matches}
    if len(values)>1:return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'Explicit sources name different capitals; review required.','conflicting_values':sorted(values)}
    best=matches[0];supported=norm(d['city'])==norm(best['value'])
    result={'verdict':'SUPPORTED' if supported else 'CONTRADICTED','basis':'Explicit present-tense capital relation from source (structured comparator, not ML probability)','reason':f"The cited source identifies {best['value']} as the capital of {d['country']}.", 'evidence':{k:best[k] for k in ('document_id','quote','url')},'relation':{'type':'capital','subject':d['country'],'claimed_value':d['city'],'source_value':best['value']}}
    if not supported:result['span']={'start':d['start'],'end':d['end'],'text':d['city'],'replacement':best['value'],'basis':'Exact source-backed capital value mismatch'}
    return result
