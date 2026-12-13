"""No-network, no-LLM installation acceptance check for V10 Reborn."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.challenge10 import ChallengeInput,RetrievedDocument
from backend.v10.engine import analyze

cases=[
 ('wrong_location','The Eiffel Tower is located in New York City.',
  'The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France.','HALLUCINATED','New York City'),
 ('correct_location','The Eiffel Tower is located in Paris, France.',
  'The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France.','GROUNDED',None),
 ('wrong_year','The Aurora Observatory was founded in 2008.',
  'The Aurora Observatory was founded in 2006.','HALLUCINATED','2008'),
 ('wrong_quantity','The museum received 15,200 visitors in 2024.',
  'The museum received 12,500 visitors in 2024.','HALLUCINATED','15,200'),
]
for name,answer,evidence,expected,span in cases:
    req=ChallengeInput(ai_answer=answer,retrieved_documents=[RetrievedDocument(id='D1',text=evidence)])
    d=analyze(req,provider='off',web_opt_in=False)
    predicted=d['grounded_or_hallucinated']
    got_span=d['claims'][0].get('suspicious_span') or {}
    if predicted!=expected or (span and got_span.get('text')!=span):
        print('FAIL',name,'verdict=',predicted,'span=',got_span)
        sys.exit(1)
    print('PASS',name,predicted,span or '')
print('PASS: V10.5 offline source-relation smoke check complete (4/4)')
