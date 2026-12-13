"""Bounded evidence windows for screening, not a proof of truth."""
import re
from .spans import sentence_spans
_WORD=re.compile(r'\w+',re.UNICODE)
_STOP=set('the a an is are was were of in to for and or it this that what who when how where'.split())
def relevant_context(answer,context,question='',limit=12000):
    if len(context)<=limit:return context
    windows=[context[i:i+1200] for i in range(0,len(context),1000)]
    terms=[set(_WORD.findall(w.casefold()))-_STOP for w in windows]
    queries=[p['text'] for p in sentence_spans(answer,60)] or [answer]
    chosen=[]
    for q in queries:
        qt=set(_WORD.findall(q.casefold()))-_STOP
        best=max(range(len(windows)),key=lambda i:(len(qt&terms[i]),i))
        if best not in chosen:chosen.append(best)
    qt=set(_WORD.findall((question+' '+answer).casefold()))-_STOP
    for i in sorted(range(len(windows)),key=lambda i:(len(qt&terms[i]),i),reverse=True):
        if i not in chosen:chosen.append(i)
    return '\n'.join(windows[i] for i in chosen)[:limit]
