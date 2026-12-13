"""English response-level RAGTruth risk. Independent of the evidence-verdict path."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[2]
vectorizer = HashingVectorizer(n_features=384, alternate_sign=False, ngram_range=(1, 2), dtype=np.float32)

def features(answers, contexts):
    a = vectorizer.transform([s[:5000] for s in answers]).toarray()
    c = vectorizer.transform([s[:10000] for s in contexts]).toarray()
    return np.concatenate([a, a-c, a*c], axis=1)

@lru_cache(maxsize=1)
def weights():
    with np.load(ROOT/'models/response11.npz', allow_pickle=False) as data:
        return dict(data)

def predict(answer, context, lang, scope):
    if lang != 'en' or scope != 'supplied_documents' or not context.strip():
        return {'available': False, 'reason': 'English supplied-document benchmark only'}
    m = weights()
    h = np.maximum(0, features([answer], [context]) @ m['w1'] + m['b1'])
    h = np.maximum(0, h @ m['w2'] + m['b2'])
    logit = float((h @ m['w3'] + m['b3']).item())
    p = float(1/(1+np.exp(-np.clip(logit*m['slope'].item()+m['offset'].item(),-50,50))))
    return {'available': True, 'probability': p, 'confidence': max(p, 1-p),
            'prediction': 'HALLUCINATED' if p>=.5 else 'GROUNDED', 'model': 'RAGTruth response MLP V11',
            'scope': 'English benchmark screening'}
