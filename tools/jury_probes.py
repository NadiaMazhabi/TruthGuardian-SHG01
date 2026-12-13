"""Small authored document-grounding probes; keep raw decisions and accepted quotes."""
import sys,csv
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.challenge10 import ChallengeInput,RetrievedDocument
from backend.v10.engine import analyze,get_nli
cases=[
 ('exact','The Cedar Archive was founded in 1986.','The Cedar Archive was founded in 1986.','GROUNDED'),
 ('number','The Cedar Archive was founded in 1986.','The Cedar Archive was founded in 1989.','HALLUCINATED'),
 ('missing','The hall has blue chairs.','The hall has four projectors.','REVIEW_REQUIRED'),
 ('compound','The Cedar Archive was founded in 1986. The forum received 45 visitors in 2024.','The Cedar Archive was founded in 1986. The forum received 50 visitors in 2024.','HALLUCINATED'),
 ('persian','این جعبه آبی است.','این جعبه قرمز است.','HALLUCINATED'),
 ('qualification','The machines work outdoors only when the temperature is above freezing.','The machines work outdoors at every temperature.','HALLUCINATED'),
 ('ambiguous','The two reports give different totals of 32 and 38 visitors. Neither has been verified.','The venue had exactly 32 visitors.','REVIEW_REQUIRED'),
 ('incomplete','The rule requires both a badge and an appointment.','The rule requires a badge.','REVIEW_REQUIRED')]
assert get_nli()[0] is not None
with (root/'reports/V11/diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);w.writerow(['case','document','answer','expected','actual','accepted_quotes'])
 for tag,doc,answer,gold in cases:
  question='List all entry requirements.' if tag=='incomplete' else 'Check the answer against the document.'
  r=analyze(ChallengeInput(language='fa' if tag=='persian' else 'en',question=question,ai_answer=answer,retrieved_documents=[RetrievedDocument(id='D1',text=doc,language='fa' if tag=='persian' else 'en')]),provider='off',web_opt_in=False)
  w.writerow([tag,doc,answer,gold,r['grounded_or_hallucinated'],' | '.join(c['evidence']['quote'] for c in r['claims'] if c.get('evidence'))])
