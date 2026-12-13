"""Conservative source coverage check for explicit exhaustive requests."""
import re

def completeness(question, answer, docs, infer):
    exhaustive = re.search(r'\b(?:list|name|identify|give|provide)\s+(?:me\s+)?(?:all|both|every)\b|\bwhat are (?:all|both)\b|(?:همه|تمام|هر دو)\s+(?:شرایط|موارد|مدارک|الزامات)', question, re.I)
    statement = answer.casefold().strip().rstrip('.!?؟')
    # Report only an explicit conjunctive requirement from a single short source.
    if len(docs) != 1 or len(docs[0].text)>1500:
        return {'status':'unassessed'}
    for sentence in re.split(r'(?<=[.!؟?])\s+|\n+',docs[0].text):
        if not re.search(r'\b(?:requires?|must|needs?|mandatory|required)\b|لازم|نیاز|الزامی|باید',sentence,re.I):continue
        if not re.search(r'\band\b| و ',sentence,re.I):continue
        prefix_omission = statement and sentence.casefold().startswith(statement + ' and ')
        if not exhaustive and not prefix_omission: continue
        if sentence.casefold().strip(' .') in answer.casefold():
            return {'status':'explicit_requirement_covered','document_id':docs[0].id,'quote':sentence}
        # Reverse entailment evaluates whether the answer conveys the complete requirement.
        try:
            score=infer(answer,sentence)
        except Exception:
            score=None
        if score and score.get('scores',{}).get('SUPPORTED',0)>=.85:
            return {'status':'explicit_requirement_covered','document_id':docs[0].id,'quote':sentence}
        return {'status':'coverage_unresolved','document_id':docs[0].id,'quote':sentence,
                'reason':'The answer does not establish coverage of the complete cited requirement.'}
    return {'status':'unassessed'}
