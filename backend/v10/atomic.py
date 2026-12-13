"""Conservative clause candidates with original offsets. Not a full semantic parser.
Never drop an unsplit complex assertion; contextual text is an explicit hypothesis.
"""
import re
from .spans import sentence_spans
_EXPLICIT=re.compile(r'\s*,?\s+\b(?:where|whereas|but)\s+(?=(?:[\w-]+\s+){1,5}(?:is|are|was|were|has|have|had|absorbs?|releases?|produces?|contains?|consumes?|occurs?|uses?|causes?|increases?|decreases?)\b)',re.I)
_SHARED=re.compile(r'\s+and\s+(?=(?:release|releases|produce|produces|consume|consumes|absorb|absorbs|contain|contains|use|uses|cause|causes|increase|increases|decrease|decreases)\b)',re.I)
_SUBJECT=re.compile(r'^(?:During [^,]+,\s*)?(?P<s>(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,5}?)\s+(?:is|are|was|were|has|have|had|absorbs?|releases?|produces?|contains?|consumes?|occurs?|uses?|causes?|increases?|decreases?)\b',re.I)
# Avoid splitting quotes, conditionals, negated coordination and reported speech.
_COMPLEX=re.compile(r'\b(?:if|unless|whether|not|never|neither|either|according to|said|claimed|reported|might|could|may)\b|["“”]',re.I)
def candidates(text,question='',limit=60):
    out=[];prev_subject=''
    for row in sentence_spans(text,max_claims=100000):
        raw=row['text'];base=row['start'];subject_match=_SUBJECT.match(raw);subject=subject_match.group('s') if subject_match else ''
        subject_in_question=bool(prev_subject and re.search(r'(?<!\w)'+re.escape(prev_subject)+r'(?!\w)',question,re.I))
        cuts=[] if _COMPLEX.search(raw) else sorted([*[(m,False) for m in _EXPLICIT.finditer(raw)],*[(m,True) for m in _SHARED.finditer(raw)]],key=lambda x:x[0].start())
        # Overlap between explicit and shared markers is not meaningful.
        start=0;prefix=''
        def add(lo,hi,prefix=''):
            while lo<hi and raw[lo].isspace():lo+=1
            while hi>lo and (raw[hi-1].isspace() or raw[hi-1]==','):hi-=1
            if hi<=lo:return
            value=raw[lo:hi];statement=prefix+value
            if not prefix and re.match(r'^It\s+',value,re.I) and subject_in_question and not _COMPLEX.search(value):
                statement=re.sub(r'^It\b',prev_subject,value,count=1,flags=re.I)
            out.append({'text':value,'start':base+lo,'end':base+hi,'statement':statement,'contextualized':statement!=value})
        for m,shared in cuts:
            if m.start()<start or (shared and (not subject or subject.lower() in ('it','they','he','she'))):continue
            add(start,m.start(),prefix);start=m.end();prefix=subject+' ' if shared else ''
        add(start,len(raw),prefix)
        if subject and subject.lower() not in ('it','they','he','she','this','that'):prev_subject=subject
    return out[:limit]
