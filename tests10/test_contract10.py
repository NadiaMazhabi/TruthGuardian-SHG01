import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from backend.challenge10 import ChallengeInput,validate_challenge


def test_preserve_official_question_docs_answer_evidence_logs():
    req=ChallengeInput.model_validate({
      'Question':'Is the population 9M?',
      'Retrieved Documents':[{'id':'D1','content':'A survey reports 8M people.','language':'en'}],
      'AI Answer':'The population is 9M.',
      'Evidence':[{'document_id':'D1','quote':'8M people.'}],
      'Agent Logs':[{'step_id':'2','action':'retrieve','used_document_ids':['D1']}],
    })
    x=validate_challenge(req)
    assert x['ready_for_evidence_verification']
    assert x['normalized_input']['retrieved_documents'][0]['text'].startswith('A survey')
    assert x['agent_step_count']==1
    assert x['verdict'] is None and x['hallucination_risk_probability'] is None


def test_multiple_languages_are_preserved_not_silently_translated():
    req=ChallengeInput.model_validate({'question':'این ادعا درست است؟',
      'ai_answer':'La respuesta es incorrecta.',
      'retrieved_documents':[{'id':'FR','text':'La date est 1998.','language':'fr'}],
      'language':'fa','search_languages':['fa','fr','es']})
    x=validate_challenge(req)
    assert x['language']=='fa'
    assert x['search_languages']==['fa','fr','es']
    assert x['normalized_input']['retrieved_documents'][0]['text']=='La date est 1998.'


def test_empty_evidence_must_not_be_called_grounded():
    x=validate_challenge(ChallengeInput(ai_answer='Maybe true.'))
    assert not x['ready_for_evidence_verification']
    assert x['hallucination_risk_probability'] is None
    assert x['warnings']


def test_bad_document_ref_warns_not_hallucinates():
    x=validate_challenge(ChallengeInput(ai_answer='X',retrieved_documents=['Sample data'],
      evidence=[{'document_id':'nope','quote':'X'}]))
    assert 'nope' in str(x['warnings'])
    assert x['verdict'] is None


def test_duplicate_document_id_rejected():
    with pytest.raises(ValidationError):
        ChallengeInput(ai_answer='X',retrieved_documents=[{'id':'a','text':'one'}, {'id':'a','text':'two'}])


def test_reproducible_fingerprint():
    x=ChallengeInput(ai_answer='X',retrieved_documents=['An evidence item.'])
    assert validate_challenge(x)['input_sha256']==validate_challenge(x)['input_sha256']


def test_api_endpoint_separate_from_v9():
    from backend.api import app
    with TestClient(app) as cli:
        response=cli.post('/api/v10/challenge/validate',json={
          'Question':'Q','AI Answer':'A',
          'Retrieved Documents':[{'id':'D1','text':'doc'}]})
    assert response.status_code==200,response.text
    d=response.json()
    assert d['implementation_status']=='SCHEMA_VALIDATED_ONLY'
    assert d['document_count']==1
    assert d['verdict'] is None
