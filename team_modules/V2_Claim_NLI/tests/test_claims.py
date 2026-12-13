from src.claims import extract_claims

def test_claim_extraction_returns_claims():
    claims = extract_claims("Paris is in France. France is in Europe.")
    assert len(claims) == 2
    assert claims[0].text_english.startswith("Paris")
