import re
from dataclasses import dataclass, asdict
from typing import List

@dataclass
class Claim:
    claim_id: str
    text_original: str
    text_english: str
    source_sentence: str
    extraction_method: str

def _split_sentences(text: str) -> List[str]:
    try:
        import spacy
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return [s.text.strip() for s in nlp(text).sents if s.text.strip()]
    except Exception:
        return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]

def _atomic_candidates(sentence: str):
    sentence = sentence.strip()
    if not sentence:
        return []
    # Conservative splitting: avoid splitting common paired expressions or clauses
    # unless punctuation or a clear independent-clause pattern is present.
    parts = re.split(r"\s*;\s*|\s+(?:and also|but also)\s+", sentence, flags=re.I)
    if len(parts) == 1:
        parts = [sentence]
    return [p.strip(" ,;") for p in parts if len(p.strip(" ,;")) >= 8]

def extract_claims(answer: str, translated_answer: str = None) -> List[Claim]:
    original_sentences = _split_sentences(answer or "")
    english_text = translated_answer if translated_answer is not None else (answer or "")
    english_sentences = _split_sentences(english_text)
    claims = []
    for idx, en_sentence in enumerate(english_sentences, start=1):
        candidates = _atomic_candidates(en_sentence)
        for j, candidate in enumerate(candidates, start=1):
            original = original_sentences[min(idx - 1, len(original_sentences) - 1)] if original_sentences else en_sentence
            claims.append(Claim(
                claim_id=f"C{idx:04d}_{j:02d}",
                text_original=original,
                text_english=candidate,
                source_sentence=en_sentence,
                extraction_method="sentence_plus_conservative_rule_split"
            ))
    return claims
