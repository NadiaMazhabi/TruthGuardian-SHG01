"""V10 Phase-0 official challenge input contract: validation only, NO inference.

This adapter does not decide whether content is hallucinated. It merely preserves
all challenge fields so trained evaluators can be integrated safely in future gates.
"""
from __future__ import annotations
from hashlib import sha256
from typing import Any, Literal
import json
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator

class RetrievedDocument(BaseModel):
    model_config = ConfigDict(extra='allow')
    id: str = Field(min_length=1, max_length=150)
    text: str = Field(min_length=1, max_length=100_000)
    title: str = ''
    language: str = 'auto'
    url: str | None = None

class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra='allow')
    text: str = ''
    document_id: str | None = None
    quote: str | None = None

class AgentLogEntry(BaseModel):
    model_config = ConfigDict(extra='allow')
    step_id: str = ''
    action: str = ''
    input: Any = None
    output: Any = None
    used_document_ids: list[str] = Field(default_factory=list)

class ChallengeInput(BaseModel):
    model_config = ConfigDict(extra='allow')
    question: str = ''
    ai_answer: str = Field(min_length=1, max_length=100_000)
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list, max_length=300)
    evidence: list[EvidenceItem] = Field(default_factory=list, max_length=500)
    agent_logs: list[AgentLogEntry] = Field(default_factory=list, max_length=1000)
    language: str = 'auto'
    search_languages: list[str] = Field(default_factory=list)
    search_mode: Literal['auto','supplied_only','supplemental_web'] = 'auto'

    @model_validator(mode='before')
    @classmethod
    def normalize_shapes(cls, value: Any) -> Any:
        if not isinstance(value, dict): return value
        d = dict(value)
        aliases = {
            'Question':'question', 'Retrieved Documents':'retrieved_documents',
            'AI Answer':'ai_answer','Evidence':'evidence','Agent Logs':'agent_logs',
            'answer':'ai_answer', 'documents':'retrieved_documents',
        }
        for old,new in aliases.items():
            if old in d and new not in d: d[new] = d[old]
        docs = d.get('retrieved_documents') or []
        if isinstance(docs, str): docs=[docs]
        if isinstance(docs, list):
            d['retrieved_documents'] = [
                {'id':f'D{i+1}','text':doc} if isinstance(doc,str)
                else {**doc, 'id':str(doc.get('id') or f'D{i+1}'),
                      'text':doc.get('text',doc.get('content',''))}
                if isinstance(doc,dict) else doc
                for i,doc in enumerate(docs)
            ]
        evid=d.get('evidence') or []
        if isinstance(evid, (str,dict)): evid=[evid]
        if isinstance(evid,list):
            d['evidence']=[{'text':item} if isinstance(item,str) else item for item in evid]
        logs=d.get('agent_logs') or []
        if isinstance(logs,dict): logs=[logs]
        if isinstance(logs,list):
            d['agent_logs']=[{'step_id':str(i+1),'output':it} if isinstance(it,str) else it for i,it in enumerate(logs)]
        return d

    @field_validator('retrieved_documents')
    @classmethod
    def unique_doc_ids(cls, docs: list[RetrievedDocument]) -> list[RetrievedDocument]:
        ids=[d.id for d in docs]
        if len(set(ids))!=len(ids):raise ValueError('retrieved_documents must have unique ids')
        if sum(len(d.text) for d in docs)>2_000_000:raise ValueError('Total document text exceeds the 2,000,000-character analysis budget. Split the case into smaller cases.')
        return docs


def validate_challenge(req: ChallengeInput) -> dict[str,Any]:
    """No score, no verdict, no use of outside evidence. Contract check only."""
    available={d.id for d in req.retrieved_documents}
    ref_evid={e.document_id for e in req.evidence if e.document_id}
    ref_log={x for log in req.agent_logs for x in log.used_document_ids}
    unrecognized=sorted((ref_evid | ref_log) - available)
    warnings=[]
    if not req.question.strip():warnings.append('Question is missing; question-context analysis will be limited.')
    if not req.retrieved_documents and not req.evidence:
        warnings.append('No supplied documents or evidence; cannot assess provided-evidence groundedness.')
    if unrecognized:warnings.append('Some evidence / agent references have no matching document: '+', '.join(unrecognized))
    if req.search_mode=='supplemental_web':warnings.append('Web supplementation requested; it is NOT executed by this validation endpoint.')
    canonical = req.model_dump(exclude_none=True,mode='json')
    fingerprint=sha256(json.dumps(canonical,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()
    return {
        'component':'v10-phase0-challenge-contract',
        'implementation_status':'SCHEMA_VALIDATED_ONLY',
        'ready_for_evidence_verification':bool(req.retrieved_documents or req.evidence),
        'input_sha256':fingerprint,
        'document_count':len(req.retrieved_documents),
        'evidence_count':len(req.evidence),
        'agent_step_count':len(req.agent_logs),
        'language':req.language,
        'search_languages':req.search_languages,
        'search_mode':req.search_mode,
        'grounding_policy':'supplied_documents_first',
        'warnings':warnings,
        'normalized_input':canonical,
        'verdict':None,
        'hallucination_risk_probability':None,
        'calibrated_confidence':None,
        'note':'No trained inference was run here; no score or verdict is fabricated.',
    }
