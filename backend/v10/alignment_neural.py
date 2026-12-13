"""Portable English sentence screener. Its scores never set an evidence verdict."""
import math
import re
from functools import lru_cache

import numpy as np

from . import window_neural
from .learned_relation import LABELS, pair, sets
from .windowed import relevant_context

WEIGHTS = window_neural.ROOT / 'models/alignment_neural_v1019.npz'
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
NUMBERS = re.compile(r"(?<!\w)\d+(?:[,.]\d+)*(?:%|\b)")
NAMES = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
SENTENCES = re.compile(r'(?<=[.!?])\s+|\n+')
MODALS = {'may', 'might', 'must', 'should', 'can', 'could', 'would', 'will'}
NEGATIONS = {'not', 'no', 'never', 'none', 'without', 'neither'}

def profile(text):
    words = [w.casefold() for w in WORDS.findall(text)]
    tokens = set(words)
    return (tokens, set(zip(words, words[1:])), set(zip(words, words[1:], words[2:])),
            set(NUMBERS.findall(text)), {w.casefold() for w in NAMES.findall(text)},
            MODALS & tokens, NEGATIONS & tokens)

def coverage(left, right):
    return len(left & right) / max(1, len(left))

class EvidenceWindow:
    """Prepared within one request or training batch; never cache user inputs globally."""
    def __init__(self, context):
        self.text = context
        self.sets = sets(context)
        self.profile = profile(context)
        self.sentences = [s[:1500] for s in SENTENCES.split(context) if s.strip()] or [context]
        self.parts = [sets(s) for s in self.sentences]
        self.profiles = [profile(s) for s in self.sentences]
        self.vectors = window_neural.vectorizer().transform(self.sentences).toarray()

    def features(self, claim):
        q = sets(claim)
        p = profile(claim)
        scores = [pair(q, s) for s in self.parts]
        indices = sorted(range(len(scores)), key=lambda i: (scores[i][0]+.5*scores[i][2], scores[i][1]), reverse=True)[:3]
        indices += [indices[-1]] * (3-len(indices))
        qv = window_neural.vectorizer().transform([claim]).toarray()[0]
        ev = self.vectors[indices]
        original = np.concatenate((qv, ev.mean(0), np.max(np.abs(ev-qv), axis=0), (ev*qv).mean(0),
                         *[scores[i] for i in indices], pair(q, self.sets)))
        extra = [math.log1p(len(claim)), math.log1p(len(self.text)), math.log1p(len(self.parts)),
                 float(claim.casefold().rstrip('.!? ') in self.text.casefold())]
        extra.extend(math.log1p(len(a)) for a in p)
        for reference in (self.profile, *(self.profiles[i] for i in indices)):
            extra.extend(coverage(a, b) for a, b in zip(p, reference))
            extra.extend(math.log1p(len(a-b)) for a, b in zip(p[3:], reference[3:]))
        return np.r_[original, extra].astype(np.float32)

@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS, allow_pickle=False) as archive:
            model = {k: archive[k] for k in archive.files}
        if not np.all(np.isfinite(logits(np.zeros_like(model['mean']), model))) or model['temperature'].item() <= 0:
            return None
        return model
    except (OSError, ValueError, KeyError, IndexError, EOFError):
        return None

def logits(features, model):
    hidden = (features-model['mean'])/model['scale']
    for i in range(3):
        weights = model[f'w{i}']
        y = (np.einsum('i,oi->o', hidden, weights) if hidden.ndim == 1 else hidden @ weights.T) + model[f'b{i}']
        hidden = np.maximum(y, 0) if i < 2 else y
    return hidden

def prepare_features(claim, context, windows):
    selected = relevant_context(claim, context, limit=12000)
    if selected not in windows:
        if len(windows) >= 8:
            windows.pop(next(iter(windows)))
        windows[selected] = EvidenceWindow(selected)
    return windows[selected].features(claim)

def predict_features(features):
    model = load()
    if model is None or features is None:
        return {'available': False, 'reason': 'English alignment model requires its weights and a reference document.'}
    values = logits(features, model) / model['temperature'].item()
    values = np.exp(values-values.max())
    probabilities = dict(zip(LABELS, map(float, values/values.sum())))
    return {'available': True, 'model': 'TruthNet Alignment MLP 10.19', 'prediction': max(probabilities, key=probabilities.get),
            'probabilities': probabilities, 'research_only': True,
            'scope': 'English annotated RAGTruth sentences; diagnostic score on the retrieved text.'}
