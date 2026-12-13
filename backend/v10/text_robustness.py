"""Normalize retrieval text; preserve original claims and evidence."""
import re, unicodedata

def canonical(s):
    s=unicodedata.normalize('NFKC',s or '').casefold()
    return ' '.join(s.translate(str.maketrans({'ي':'ی','ك':'ک','ى':'ی','\u200c':' ','\u200d':' ','’':"'",'‐':'-','‑':'-','–':'-','—':'-'})).split())

def search_form(s):
    s=unicodedata.normalize('NFKC',s or '')
    return ' '.join(re.sub(r'(?<!\w)k[\s‐‑–-]*pop(?!\w)','K-pop',s,flags=re.I).split())

def exact_slice(text, fragment):
    if not fragment:return None
    matches=list(re.finditer(re.escape(fragment),text))
    if not matches:matches=list(re.finditer(re.escape(fragment),text,re.I))
    if len(matches)!=1:return None
    m=matches[0];return m.start(),m.end(),m.group()

class CharacterIndex:
    def __init__(self, passages):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,max_features=60000)
        self.matrix=None
        if passages:
            try:self.matrix=self.v.fit_transform([canonical(s) for s in passages])
            except ValueError:pass
    def rank(self,query,limit):
        if not query or self.matrix is None:return []
        from sklearn.metrics.pairwise import linear_kernel
        scores=linear_kernel(self.v.transform([canonical(query)]),self.matrix).ravel()
        return [i for i in sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:limit] if scores[i]>.08]

def character_rank(query,passages,limit):
    return CharacterIndex(passages).rank(query,limit)

def reformulate_question(question,llm):
    if not llm or not question or len(question)>300:return None
    try:
        client,model=llm
        obj=client.ask(model,'Correct only spelling, capitalization, punctuation and grammar in this search question. Preserve language, topic, names, dates, numbers and negation. Do not answer or add facts. Return JSON {"query":"..."}.',question,temperature=0,num_predict=110)
        q=str(obj.get('query','')).strip()
        if not q or len(q)>350 or canonical(q)==canonical(question):return None
        if re.findall(r'\d+',q)!=re.findall(r'\d+',question):return None
        neg=r'\b(?:not|never|no|without|isn.t|doesn.t|didn.t)\b'
        if re.findall(neg,canonical(q))!=re.findall(neg,canonical(question)):return None
        from difflib import SequenceMatcher
        if SequenceMatcher(None,canonical(q),canonical(question)).ratio()<.65:return None
        return search_form(q)
    except Exception:return None
