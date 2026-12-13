"""Frozen training-compatible features, without importing training code."""
def features(q,context,a):
    return f'[QUESTION] {str(q)[:1000]} [DOCUMENTS] {str(context)[:4500]} [ANSWER] {str(a)[:2500]}'

def feature_text(question,context,claim):
    return f'[QUESTION] {str(question)[:400]} [EVIDENCE] {str(context)[:850]} [CLAIM] {str(claim)[:400]}'
