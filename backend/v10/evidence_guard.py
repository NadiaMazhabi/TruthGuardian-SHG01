"""Conservative citation eligibility, NOT a factuality classifier."""
from .direct_evidence import assess_direct, parse_claim, YEAR_CLAIM, COUNT_CLAIM, norm
from .capital_relation import parse_capital_claim
from .text_robustness import exact_slice
import re
DECISIVE={'SUPPORTED','CONTRADICTED'}
_STOP=set('a an the and or but is are was were be been being has have had do does did in on at for of to by with from as it its they their this that those these who what when where why how which can could would should will may might not no yes most more less than about into during there then'.split())
def _anchors(text):
    words=set(norm(text).split())-_STOP
    return {w[:-1] if len(w)>4 and w.endswith('s') else w for w in words if len(w)>2 and not w.isdigit()}
def structured_claim(claim):
    return bool(parse_capital_claim(claim) or parse_claim(claim) or YEAR_CLAIM.match(claim) or COUNT_CLAIM.match(claim))
def eligibility(claim,quote,question='',language='',source_language='',label=None):
    if not isinstance(quote,str) or not quote.strip():return False,'Empty quotation.'
    if structured_claim(claim):
        result=assess_direct(claim,[{'document_id':'quote','text':quote}])
        if not result or result.get('verdict') not in DECISIVE:
            return False,'Quote does not establish the same explicit subject and relation unambiguously.'
        if label in DECISIVE and result['verdict']!=label:return False,'Structured evidence polarity disagrees with reviewer.'
        return True,''
    # Negative filter only; overlap is never a proof. No English lexical gate on multilingual pairs.
    if language=='en' and source_language in ('en','unknown','auto','') and not re.search(r'[^\x00-\x7f\u00c0-\u024f\u2000-\u206f]',quote):
        ca=_anchors(claim);qa=_anchors(question);ev=_anchors(quote)
        anchor=qa if len(claim.split())<=3 and qa else ca
        if anchor and (not ev or len(anchor & ev)<min(2,len(anchor)) or len(anchor & ev)/len(anchor)<.45):
            return False,'Insufficient subject/relation anchor coverage in the English claim (or short-answer question) and quotation.'
        # Explicit locative predicates require some locative relation in the quotation.
        if re.search(r'\b(?:occurs?|takes? place|happens?|is located|are located)\s+(?:in|at|on)\b',claim,re.I) and not re.search(r'\b(?:occurs?|takes? place|happens?|is located|are located|located|found|within|inside)\b',quote,re.I):
            return False,'Quotation does not express the claimed locative relation.'
    return True,''
def check_vote(claim,vote,sources,question='',language=''):
    if vote.get('label') not in DECISIVE or not vote.get('verified_quote'):return vote
    quote=vote.get('quote');did=vote.get('document_id')
    row=next((x for x in sources if x['document_id']==did and isinstance(quote,str) and exact_slice(x['text'],quote)),None)
    if row:
        quote=exact_slice(row['text'],quote)[2]
        ok,reason=eligibility(claim,quote,question,language,row.get('language',''),vote['label'])
    else:ok,reason=False,'Quote does not belong to a passage in this claim and source scope.'
    if not ok:
        return {**vote,'initial_label':vote['label'],'rejected_quote':vote.get('quote'),'label':'INSUFFICIENT_EVIDENCE','verified_quote':False,'quote':None,'relation_audit':{},'reason':reason,'citation_rejected':True}
    return {**vote,'quote':quote,'passage_id':row['id']}
