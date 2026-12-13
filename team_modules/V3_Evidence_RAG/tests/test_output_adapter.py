from src.output_adapter import make_integration_record

def test_pending_verdict_is_not_grounded_by_retrieval_alone():
    result = make_integration_record({'sample_id':'S1','retrieval':{'evidence':[]},'input':{}})
    assert result['answer_verdict'] == 'PENDING_NLI'
    assert result['integration_status']['evidence_retrieval_complete'] is True
