"""Narrow, auditable, text-to-text verification of explicit location relations.

This is a *symbolic evidence comparator*, never a learned probability. The
literal values are extracted from the user's claim and attributable evidence;
there is NO city, monument, or answer lookup table. It intentionally abstains
unless an original-entity, affirmative, direct location statement exists.

This module is not a substitute for multilingual NLI. It prevents an LLM from
misusing comparison/replica snippets when the evidence itself is explicit.
"""
from __future__ import annotations
import re
import unicodedata
from collections import defaultdict

CLAIM_RE = re.compile(
    r'^\s*(?P<subject>(?:the\s+)?[\w][\w\s\-\u00c0-\u017f]{2,110}?)\s+'
    r'(?:(?:is|was)\s+(?:(?:currently|originally)\s+)?(?:(?:located|situated)\s+)?|(?:stands|stood|lies|sits)\s+)'
    r'(?:in|at|on)\s+(?P<value>[^.!?;\n]{2,110})\s*[.!?]?\s*$',re.I)
REPLICA = re.compile(r'\b(replica|replicas|scale model|miniature|reproduction|copy of|imitat\w*|lookalike|model of|replique|réplique)\b',re.I)
META = re.compile(r'\b(according to a rumor|falsely claimed|allegedly|claimed that|myth that|not actually|false (?:statement|report|claim|information)|incorrect (?:statement|report|claim)|misleading (?:report|claim)|fictional|hypothetical|supposedly|might have|could have)\b',re.I)
NEG = re.compile(r'\b(?:not|never|isn.t|wasn.t)\b',re.I)
SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-ZÀ-Ü\"“])|[\n\r]{2,}')


def norm(s):
    s=unicodedata.normalize('NFKD',s or '')
    s=''.join(c for c in s if not unicodedata.combining(c)).casefold()
    s=re.sub(r'\bthe\b','',s)
    return ' '.join(re.findall(r'[\w]+',s))


def _clean_place(s):
    s=s.strip(' \t\r\n,.;:()[]\"\'')
    # Only one location and optional country; trailing elaborations are not a value.
    s=re.split(r'\s+(?:near|along|which|where|while|because|during|that|but|and)\s+',s,maxsplit=1,flags=re.I)[0]
    s=re.split(r',\s+(?:on|at|near|next|beside|located|within|by)\b',s,maxsplit=1,flags=re.I)[0]
    segments=[x.strip() for x in s.split(',')]
    if len(segments)>2:segments=segments[:2]
    return ', '.join(segments).strip(' ,.')


def parse_claim(claim):
    m=CLAIM_RE.match(claim.strip())
    if not m:return None
    raw_value=m.group('value')
    # Do not silently drop an independently asserted second predicate. A
    # comparator covering one relation must not certify a compound statement.
    if re.search(r'\b(?:and|but|while|whereas)\s+(?:(?:it|its|they|the|he|she|there)\s+)?(?:is|are|was|were|has|have|had|contains|includes|operates|costs|weighs|serves|stands|offers|provides|[\w]+\s+(?:is|was|are|has))\b',raw_value,re.I):return None
    if re.search(r',\s*(?:is|are|was|were|has|have|costs|weighs|offers|provides)\b',raw_value,re.I):return None
    value=_clean_place(raw_value)
    subject=m.group('subject').strip()
    # Exclude broad referents and possessives; require named subject.
    if len(norm(subject))<4 or not value or len(norm(value))<3:return None
    if norm(subject) in ('it','this','they','he','she','tower','building'):return None
    return {'subject':subject,'value':value,'value_start':claim.find(value)}


# Surface forms of nested geographic descriptions, not a city dictionary.
_GEO_QUALIFIER = re.compile(r"^(?:(?:the|greater|central|western|eastern|northern|southern|northwestern|northeastern|southwestern|southeastern|west|east|north|south|downtown|metropolitan)\s+)+", re.I)
_DISTRICT = re.compile(r"\b(?:arrondissement|district|borough|ward|neighbourhood|neighborhood|quarter|municipality|suburb|region|province|county|state)\s+of\s+(.+)$", re.I)
_LOCAL_ONLY = re.compile(r"\b(?:arrondissement|district|borough|ward|bank|neighbourhood|neighborhood|quarter|street|avenue|square|park|campus|county|province|region)\b", re.I)
_GENERIC = re.compile(r"^(?:the\s+)?(?:world|past|future|area|city|country|region|centre|center|building|air|water|construction|history|height|[0-9].*)$", re.I)
# Do not read relative clauses, historical comparisons, or subject-as-object as a location.
_RELATION_BREAK = re.compile(r"\b(?:which|who|whose|that|where|until|because|although|while|whereas|compared|than|before|after|when|since|built by|built in|designed by|designed in|manufactured in|produced in|was completed|was built|is named|is known)\b",re.I)

def _geo_value(value):
    value=_clean_place(value)
    district=_DISTRICT.search(value)
    if district:value=district.group(1).strip()
    # Preserve directional proper names (North America, South Africa, West Virginia).
    # Lowercase adjective chains are descriptions, not names.
    if not re.match(r'^(?:North|South|East|West)\s+[A-Z][a-z]',value) and norm(value) not in ('north america','south america','south africa','north korea','south korea'):
        value=_GEO_QUALIFIER.sub('',value).strip()
    if not value or _GENERIC.fullmatch(value) or _LOCAL_ONLY.search(value):return None
    if len(norm(value))<3 or len(value)>75:return None
    if not any(c.isupper() for c in value) and norm(value) not in {'africa','asia','europe','north america','south america','antarctica','oceania','australia'}:return None
    # An explicit proper-name value, not an arbitrary phrase or number.
    if re.search(r'\b(?:is|was|were|has|have|held|finished|completed|became|located|stands|situated)\b',value,re.I):return None
    return value


def parse_direct_source(subject,text):
    """Extract exact same-subject location clauses, including nested city descriptors.
    Return all distinct *named* locations from an affirmative direct clause;
    no geography lookup, no inferred location from a comparative mention.
    """
    out=[]
    name=re.sub(r'^the\s+','',subject,flags=re.I)
    if len(norm(name))<4:return out
    pattern=r'(?<![\w])(?:the\s+)?'+re.escape(name).replace(r'\ ',r'\s+')+r'(?![\w])'
    for sentence in SENTENCE.split(text or ''):
        sentence=sentence.strip()
        if not sentence or len(sentence)>1000 or REPLICA.search(sentence) or META.search(sentence):continue
        for m in re.finditer(pattern,sentence,re.I):
            # Subject must be the grammatical subject, not a quoted object/possessive.
            prefix=sentence[:m.start()].strip()
            if prefix and not re.fullmatch(r'(?:[A-Za-z]{3}\s+\d{1,2},\s+\d{4}\s*[·:–-]\s*|(?:[A-Za-z]+\s+){0,3}\d{4}\s*[·:–-]\s*)',prefix):continue
            tail=sentence[m.end():]
            tail=re.sub(r'^\s*\([^)]{0,220}\)\s*',' ',tail)
            # Introductory official names do not change the grammatical subject.
            tail=re.sub(r'^\s*,\s*officially\s+(?:the\s+)?[\w -]{2,90},\s*',' ',tail,flags=re.I)
            tail=re.sub(r'^\s*\([^)]{0,220}\)\s*',' ',tail)
            pred=re.match(r'\s*(?:(?:is|was)\s+|(?:stands|stood|lies|sits)\s+|(?:can\s+be\s+found)\s+)',tail,re.I)
            if not pred:continue
            clause=tail[pred.end():]
            if NEG.search(clause) or re.search(r'\b(?:taller|shorter|higher|older|more|less)\s+than\b',clause,re.I):continue
            clause=_RELATION_BREAK.split(clause,maxsplit=1)[0]
            # Location phrase must follow an explicit locative predicate, or a
            # short nominal description (e.g. "a lattice tower on ... in ...").
            if not re.match(r'(?:(?:located|situated|based|positioned)\s+)?(?:in|at|on|beside|within|near)\b|(?:an?|the)\s+[\w-]+(?:\s+[\w-]+){0,9}\s+(?:in|on|at|within)\b',clause,re.I):continue
            # Split at each geographic preposition rather than greedily selecting
            # the last occurrence in a long sentence. Prefer named city values
            # from "in/within"; street-level descriptions are not competing cities.
            found=[]
            for x in re.finditer(r'\b(?:in|within)\s+(.+?)(?=\s+(?:in|within|on|at|near|beside|and)\s+|[.!?;]|$)',clause,re.I):
                value=_geo_value(x.group(1))
                if value:found.append(value)
            # A source stating a street/park only is not proof of a different city.
            for value in dict.fromkeys(found):out.append({'value':value,'quote':sentence})
            break
    return out


def place_same(a,b):
    a=norm(a);b=norm(b)
    if not a or not b:return False
    # Allow the source to say "Paris, France" while claim says "Paris".
    return a==b or a.startswith(b+' ') or b.startswith(a+' ')


def assess_location(claim,sources):
    """Returns dict verdict/span/evidence or None if the relation cannot be verified.
    Evidence snippets must be *exact* substrings from source texts.
    """
    claim_data=parse_claim(claim)
    if not claim_data:return None
    evidence=[]
    for source in sources:
        raw=source.get('text','')
        for rel in parse_direct_source(claim_data['subject'],raw):
            past=lambda t: bool(re.search(r'\b(?:was|stood|originally|formerly|previously|once)\b',t,re.I))
            if past(claim)!=past(rel['quote']) or re.search(r'\b(?:formerly|previously|originally|once|until|before|after|at the time)\b',rel['quote'],re.I):continue
            evidence.append({'value':rel['value'],'quote':rel['quote'],
                             'document_id':source.get('document_id') or source.get('id'),
                             'title':source.get('title',''),'url':source.get('url','')})
    if not evidence:return None
    # Distinguish continent-level statements from lower-level geographic descriptors.
    # This is a type vocabulary, not a country-to-continent lookup table.
    continents={'africa','asia','europe','north america','south america','antarctica','oceania','australia'}
    comparison_value=re.sub(r'\s+continent$','',claim_data['value'],flags=re.I)
    if norm(comparison_value) in continents:
        same_level=[e for e in evidence if norm(e['value']) in continents]
        if same_level:evidence=same_level
        else:return None
    grouped=defaultdict(list)
    for e in evidence:
        # Group on core city name without hardcoded location dictionary.
        key=norm(e['value'].split(',')[0]);grouped[key].append(e)
    # Conflicting unambiguous places => abstain; could be ambiguous names.
    if len(grouped)>1:return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'Direct sources disagree about the location; human review needed.', 'conflicting_values':list(grouped)}
    # Same city, conflicting explicit country suffixes are still unresolved.
    countries={norm(e['value'].split(',',1)[1]) for e in evidence if ',' in e['value']}
    if len(countries)>1:return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'Sources disagree about the explicit location qualifier.'}
    chosen=max(evidence,key=lambda e: (int(',' in e['value']),int(('wikipedia.org' in (e['url'] or '').lower()) or ('britannica.com' in (e['url'] or '').lower()))))
    support=place_same(comparison_value,chosen['value'])
    # A city/country expression explicitly supports the named country too.
    if ',' in chosen['value'] and norm(claim_data['value'])==norm(chosen['value'].split(',',1)[1]):support=True
    if ',' in claim_data['value'] and ',' not in chosen['value'] and norm(claim_data['value'].split(',')[0])==norm(chosen['value']):
        return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'The source names the city but does not establish the additional claimed qualifier.'}
    value=claim_data['value'];offset=claim.find(value)
    if offset<0:return None
    result={'verdict':'SUPPORTED' if support else 'CONTRADICTED',
            'basis':'Direct, same-entity location statement; source-backed structured relation comparison (not a trained probability)',
            'reason':('The cited source states the same location.' if support else
                      f'The cited source directly locates the subject in {chosen["value"]}, rather than {value}.'),
            'evidence':{'document_id':chosen['document_id'],'quote':chosen['quote'],'url':chosen['url']},
            'relation':{'type':'location','subject':claim_data['subject'],'claimed_value':value,'source_value':chosen['value']}}
    if not support and len(norm(claim_data['subject']).split())==1 and norm(comparison_value) not in continents:
        return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'A bare place/entity name may refer to different entities; disambiguation is required.'}
    if not support:
        result['span']={'start':offset,'end':offset+len(value),'text':value,'replacement':chosen['value'],
                        'basis':'Exact value comparison against direct quoted source text'}
    return result

YEAR_CLAIM = re.compile(
    r'^\s*(?P<subject>(?:the\s+)?[\w][\w\s\-]{2,100}?)\s+'
    r'(?:(?:was|were|is)\s+)?'
    r'(?P<predicate>founded|established|launched|built|created|released|published|completed|discovered|born)'
    r'\s+(?:in|on)\s+(?P<year>(?:1[0-9]|20)[0-9]{2})\s*[.!?]?\s*$',re.I)


def assess_year(claim,sources):
    """Same-entity same-event explicit year comparison; never a probability."""
    m=YEAR_CLAIM.match(claim)
    if not m:return None
    subject=m.group('subject');predicate=m.group('predicate').lower();year=m.group('year')
    if len(norm(subject))<4:return None
    exact=[]
    for source in sources:
        for sentence in SENTENCE.split(source.get('text','')):
            if REPLICA.search(sentence) or META.search(sentence):continue
            sm=re.match(r'^\s*(?:the\s+)?'+re.escape(re.sub(r'^the\s+','',subject,flags=re.I)).replace(r'\ ',r'\s+')+r'(?![\w’\'])',sentence,re.I)
            if not sm:continue
            rest=sentence[sm.end():]
            em=re.match(r'\s+(?:(?:was|were|is)\s+)?'+re.escape(predicate)+r'\s+(?:in|on)\s+((?:1[0-9]|20)[0-9]{2})\b',rest,re.I)
            if not em or NEG.search(rest[:em.end()]):continue
            if not re.fullmatch(r'[\s.!?]*',rest[em.end():]):continue
            # A range, alternative, approximation or era marker is not a single exact CE year.
            tail=rest[em.end():].lstrip()
            if re.match(r'(?:[-–—/]|(?:or|to|through|until|and|rather|possibly|approximately|probably|according to disputed)\b|B\.?C\.?E?\.?\b)',tail,re.I):continue
            exact.append({'value':em.group(1),'quote':sentence.strip(),
                          'document_id':source.get('document_id') or source.get('id'),
                          'url':source.get('url','')})
    if not exact:return None
    values={x['value'] for x in exact}
    if len(values)>1:return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'Conflicting event-year statements in provided sources.'}
    evidence=exact[0];v=evidence['value'];support=(v==year)
    idx=claim.rfind(year)
    result={'verdict':'SUPPORTED' if support else 'CONTRADICTED',
            'basis':'Explicit same-entity event/year comparison (structured evidence; not a trained probability)',
            'reason':f'The cited document gives {predicate} year {v}.',
            'evidence':{'document_id':evidence['document_id'],'quote':evidence['quote'],'url':evidence['url']},
            'relation':{'type':'event_year','subject':subject,'predicate':predicate,'claimed_value':year,'source_value':v}}
    if not support:result['span']={'start':idx,'end':idx+4,'text':year,'replacement':v,'basis':'Same-event direct year comparison'}
    return result


COUNT_CLAIM = re.compile(
    r'^\s*(?P<subject>(?:the\s+)?[\w][\w\s\-]{2,110}?)\s+'
    r'(?P<verb>received|included|had|has|served|attracted|surveyed)\s+'
    r'(?P<value>\d{1,3}(?:,\d{3})*|\d+)\s+'
    r'(?P<unit>visitors|participants|employees|students|users|respondents|people)'
    r'(?:\s+in\s+(?P<year>(?:19|20)\d{2}))?\s*[.!?]?\s*$',re.I)


def assess_count(claim,sources):
    """Exact subject/action/unit/year grounded quantity comparison; no presets."""
    m=COUNT_CLAIM.match(claim)
    if not m:return None
    subject=m.group('subject');verb=m.group('verb');unit=m.group('unit')
    target=int(m.group('value').replace(',','')); year=m.group('year')
    rows=[]
    for source in sources:
        for sentence in SENTENCE.split(source.get('text','')):
            if REPLICA.search(sentence) or META.search(sentence):continue
            exp=(r'^\s*(?:the\s+)?'+re.escape(re.sub(r'^the\s+','',subject,flags=re.I)).replace(r'\ ',r'\s+')+
                 r'\s+'+re.escape(verb)+r'\s+(\d{1,3}(?:,\d{3})*|\d+)\s+'+re.escape(unit)+r'\b')
            found=re.search(exp,sentence,re.I)
            if not found:continue
            # The year must qualify this quantity, not another event elsewhere in the sentence.
            tail=sentence[found.end():].strip()
            date=re.match(r'^in\s+((?:19|20)\d{2})\b',tail,re.I)
            if year and (not date or date.group(1)!=year):continue
            if not year and date:continue  # a dated count does not establish an undated total
            if date:tail=tail[date.end():].strip()
            if tail and not re.fullmatch(r'[.!?]*',tail):continue  # reject ranges, rates, comparisons and qualifications
            if NEG.search(sentence[:found.end()]):continue
            rows.append({'value':int(found.group(1).replace(',','')),'quote':sentence.strip(),
                         'document_id':source.get('document_id') or source.get('id'),
                         'url':source.get('url','')})
    if not rows:return None
    vals={r['value'] for r in rows}
    if len(vals)>1:return {'verdict':'INSUFFICIENT_EVIDENCE','reason':'Conflicting source values for the same numeric relation.'}
    selected=rows[0];value=selected['value'];support=value==target
    match=re.search(r'(?<!\d)'+re.escape(m.group('value'))+r'(?!\d)',claim)
    answer={'verdict':'SUPPORTED' if support else 'CONTRADICTED',
            'basis':'Source-exact subject/action/quantity comparison (structured evidence, not ML probability)',
            'reason':f'The source reports {value:,} {unit} for the same subject and event.',
            'evidence':{'document_id':selected['document_id'],'quote':selected['quote'],'url':selected['url']},
            'relation':{'type':'quantity','subject':subject,'unit':unit,'claimed_value':target,'source_value':value}}
    if not support and match:
        answer['span']={'start':match.start(),'end':match.end(),'text':match.group(),'replacement':f'{value:,}',
                        'basis':'Quoted same-event numeric mismatch'}
    return answer


def assess_direct(claim,sources):
    """Provenance-gated explicit relations; otherwise return None and use NLI/LLM.

    The order is scoped verification only; no model risk or recommendation score
    is built from these comparisons.
    """
    from .capital_relation import assess_capital
    from .scoped_facts import assess as assess_scoped
    return assess_capital(claim,sources) or assess_location(claim,sources) or assess_year(claim,sources) or assess_count(claim,sources) or assess_scoped(claim,sources)
