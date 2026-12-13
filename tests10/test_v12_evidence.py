from backend.v10.direct_evidence import assess_location
from backend.v10.name_correction import candidate


def test_continent_with_official_alias_and_scope():
    source = {'id':'S', 'text':'Norway, officially the Kingdom of Norway, is a Nordic country in Northern Europe.'}
    for location, verdict in [('Asia continent', 'CONTRADICTED'), ('Europe continent', 'SUPPORTED')]:
        claim = f'Norway is located in {location}.'
        result = assess_location(claim, [source])
        assert result['verdict'] == verdict
        if verdict == 'CONTRADICTED':
            span = result['span']
            assert claim[span['start']:span['end']] == location
            assert span['replacement'] == 'Europe'
    assert not assess_location('Norway is located in Asia continent.', [])
    assert not assess_location('Norway is located in Asia continent.', [{'text':'Norway is a country in Oslo.'}])


def test_reference_candidate_localizes_and_handles_ambiguity():
    claim = 'The director is Alice.'
    proposal = candidate(claim, 'The director is Morgan J. Weston, appointed in June.')
    assert proposal['replacement'] == 'Morgan J. Weston'
    assert claim[proposal['start']:proposal['end']] == 'Alice'
    assert candidate(claim, 'The director is Morgan. The assistant is Robin.') is None
