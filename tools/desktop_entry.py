"""Frozen Windows core entry point; no external interpreter on target.
Optional semantic model dependencies require a separately validated bundle.
"""
from __future__ import annotations
import sys
from backend.api import app

def self_test():
    from backend.challenge10 import ChallengeInput,RetrievedDocument
    from backend.v10.engine import analyze
    from backend.v10 import truthnet,neural_consensus
    assert truthnet.load() is not None and truthnet.load_aggregate() is not None and neural_consensus.load() is not None
    sample=ChallengeInput(ai_answer='The sample observatory was founded in 2000.',retrieved_documents=[RetrievedDocument(id='D1',text='The sample observatory was founded in 2006.')])
    r=analyze(sample,provider='off',web_opt_in=False,cloud_opt_in=False)
    assert r['grounded_or_hallucinated']=='HALLUCINATED',r['grounded_or_hallucinated']
    assert r['claims'][0]['suspicious_span']['text']=='2000'
    assert r['deep_learning']['response']['available']
    print('PASS: packaged core imports, saved models, offline evidence verdict and span.')

def main():
    if '--self-test' in sys.argv:
        self_test()
        return
    from backend.local_server import serve
    serve(app)

if __name__=='__main__':
    main()
