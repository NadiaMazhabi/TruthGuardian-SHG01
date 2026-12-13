"""Small English comparators for complete, unqualified schedule and finding statements."""
import calendar
import re
from datetime import date

MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTH_PATTERN = '|'.join(MONTHS)
DATE_PATTERN = rf'(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}} (?:{MONTH_PATTERN}) \d{{4}}|(?:{MONTH_PATTERN}) \d{{1,2}},? \d{{4}})'
SUBJECT = r'(?P<subject>(?:the|a|an|this|our)\s+[\w-]+(?:\s+[\w-]+){0,7}?)'
SCHEDULE = re.compile(rf'{SUBJECT}\s+(?P<event>will take place on|will be held on|is scheduled for|was held on)\s+(?P<value>{DATE_PATTERN})\.?',re.I)
VERBS={'find':('found','finds'),'show':('showed','shows'),'detect':('detected','detects'),
       'observe':('observed','observes'),'report':('reported','reports'),'demonstrate':('demonstrated','demonstrates')}
FORMS={form:(base,tense) for base,(past,present) in VERBS.items() for form,tense in [(base,'present'),(past,'past'),(present,'present')]}
FINDING=re.compile(rf"{SUBJECT}\s+(?P<value>(?:(?:did|do|does) not (?:{'|'.join(VERBS)})|(?:{'|'.join(FORMS)})))\s+(?P<object>[\w -]+)\.?",re.I)
QUALIFIER = re.compile(r"\b(?:if|unless|before|after|when|may|might|could|would|rumou?r|alleged|possibly|purported|retracted|correction|superseded|earlier|previous|disputed|and|or|but|that|whether|neither|nor|never|no|not|failed|failure|absence)\b", re.I)

def parse_date(value):
    try:
        if '-' in value:
            return date.fromisoformat(value)
        a,b,y=value.lower().replace(',','').split()
        month, day=(MONTHS[a],b) if a in MONTHS else (MONTHS[b],a)
        return date(int(y),month,int(day))
    except (ValueError, KeyError):
        return None

def parse(text):
    txt=text.strip()
    m=SCHEDULE.fullmatch(txt)
    if m and not QUALIFIER.search(m['subject']):
        value=parse_date(m['value'])
        if value:
            return ('event_date',m['subject'].casefold(),m['event'].casefold()),value,m
    m=FINDING.fullmatch(txt)
    if not m or QUALIFIER.search(m['subject']+' '+m['object']):
        return None
    v=m['value'].lower().split()
    if len(v)==3:
        verb=v[2];tense='past' if v[0]=='did' else 'present'; positive=False
    else:
        verb,tense=FORMS[v[0]];positive=True
    return ('finding_polarity',m['subject'].casefold(),verb,tense,m['object'].casefold()),positive,m

def assess(claim, sources):
    target=parse(claim)
    if not target:
        return None
    key,value,m=target
    matches=[]
    for source in sources:
        # A later revision or adjacent reported speech may change an isolated sentence.
        text=source.get('text','').strip()
        candidate=parse(text)
        if candidate and candidate[0]==key:
            matches.append((source,text,candidate))
        elif key[1] in text.casefold() and re.search(r'\b(?:retract\w*|supersed\w*|correct(?:ed|ion)|disputed|earlier|previously|later notice)\b',text,re.I):
            return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'A revision or disputed statement needs contextual review.'}
    if not matches:return None
    if len({other[1] for _,_,other in matches})>1:
        return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'Same-subject source statements disagree.'}
    source,quote,(_,actual,matched)=matches[0]
    agrees=value==actual
    result={'verdict':'SUPPORTED' if agrees else 'CONTRADICTED',
            'basis':'Complete, same-subject '+key[0].replace('_',' ')+' comparison',
            'reason':'The source and claim use matching subjects, predicates and scope.',
            'relation':{'type':key[0],'subject':m['subject'],'claimed_value':m['value'],'source_value':matched['value']},
            'evidence':{'document_id':source.get('document_id') or source.get('id'),'quote':quote,'url':source.get('url','')}}
    if not agrees:
        offset=len(claim)-len(claim.lstrip())
        result['span']={'start':offset+m.start('value'),'end':offset+m.end('value'),'text':m['value'],
                        'replacement':matched['value'],'basis':'Opposed statements with identical scope in the supplied text'}
    return result
