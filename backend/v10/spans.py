import re
WORDS=re.compile(r"\b[\w]+(?:[-'][\w]+)*\b",re.UNICODE)

def sentence_spans(text,max_claims=8):
    """Keep exact offsets; omit markdown structure and conventional sign-offs."""
    slices=[]
    def add(a,b):
        raw=text[a:b]; left=len(raw)-len(raw.lstrip()); a+=left
        b=a+len(raw.strip()); raw=text[a:b]
        prefix=re.match(r'(?:[-*+]\s+|\d+[.)]\s+)',raw)
        if prefix:a+=prefix.end();raw=text[a:b]
        if not raw or not WORDS.search(raw):return
        plain=raw.strip('*_ `').strip()
        if re.fullmatch(r'\d+[.)]?',plain) or re.fullmatch(r'(?:hope this helps|thank you|thanks|let me know if you have any questions)[.! ]*',plain,re.I):return
        if re.fullmatch(r'(?:see|refer to)\s+(?:fig(?:ure)?|table|section)\.?\s+\d+[.!]?',plain,re.I):return
        if plain.endswith(':') and len(plain.split())<=8 and not re.search(r'\b(?:is|are|was|were|has|have|had|does|did|will|can)\b',plain,re.I):return
        slices.append({'text':raw,'start':a,'end':b})
    for line in re.finditer(r'[^\r\n]+',text):
        a=line.start(); line_text=line.group()
        heading=re.match(r'^\s*#{1,6}\s+',line_text)
        if heading:
            a+=heading.end()
            heading_text=text[a:line.end()]
            if re.fullmatch(r'(?:summary|overview|introduction|conclusion|key facts|key points|results|references|answer|background|details)[ :]*',heading_text,re.I):continue
        marker=re.match(r'^\s*(?:[-*+]\s+|\d+[.)]\s+)',line_text)
        if marker:a+=marker.end()
        start=a
        for m in re.finditer(r'[.!?؟]+["”’\']*(?=\s|$)',text[a:line.end()]):
            pos=a+m.start(); b=a+m.end(); before=text[start:pos]
            if m.group()=='.' and re.search(r'\b(?:[A-Z]\.)+[A-Z]$',before) and re.match(r'\s+(?:is|was|are|were|has|have|contains|lies|stands|became)\b',text[b:line.end()],re.I):continue
            if m.group().startswith('.') and re.search(r'\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|Fig|e\.g|i\.e)$',before,re.I) and b<line.end():continue
            if m.group()=='.' and re.search(r'\b[A-Z]$',before) and re.match(r'\s+[A-Z][a-z]+\s+[A-Z][a-z]+',text[b:line.end()]):continue
            add(start,b);start=b
            if len(slices)>=max_claims:return slices
        if start<line.end():add(start,line.end())
        if len(slices)>=max_claims:return slices[:max_claims]
    return slices


def multi_granularity(text,limit=220):
    """Token, 2..4 gram and whole clause with offsets, keeping source text intact.
    Ngrams locate candidate errors; semantic judgments use the full sentence/context.
    """
    tok=[(m.group(),m.start(),m.end()) for m in WORDS.finditer(text)]
    spans=[]
    for size in range(1,5):
        for i in range(max(0,len(tok)-size+1)):
            beg=tok[i][1];end=tok[i+size-1][2]
            spans.append({'level':f'{size}-gram','start':beg,'end':end,'text':text[beg:end]})
            if len(spans)>=limit:break
        if len(spans)>=limit:break
    # Unlike arbitrary ngrams, dependencies and negation must be checked as whole clauses.
    for m in re.finditer(r'[^,;.!?؟\n]+',text):
        if m.group().strip():spans.append({'level':'clause','start':m.start(),'end':m.end(),'text':m.group().strip()})
    return spans[:limit+40]


