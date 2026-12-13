from typing import List, Dict
import numpy as np

class EvidenceRetriever:
    def __init__(self, model_name: str, device: str, top_k: int = 5):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.top_k = top_k

    def retrieve(self, claim: str, documents: List[Dict]):
        passages = []
        for doc in documents:
            text = doc.get("text", "")
            doc_id = doc.get("document_id", "unknown")
            for i, sentence in enumerate(self._sentences(text)):
                if sentence.strip():
                    passages.append({
                        "document_id": doc_id,
                        "sentence_id": f"{doc_id}_S{i+1}",
                        "text": sentence.strip()
                    })
        if not passages:
            return []
        texts = [p["text"] for p in passages]
        vectors = self.model.encode(
            [claim] + texts, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False
        )
        scores = np.dot(vectors[1:], vectors[0])
        order = np.argsort(scores)[::-1][:self.top_k]
        return [
            {**passages[i], "retrieval_score": float(scores[i])}
            for i in order
        ]

    @staticmethod
    def _sentences(text):
        try:
            import spacy
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            return [s.text for s in nlp(text).sents]
        except Exception:
            import re
            return re.split(r"(?<=[.!?])\s+", text or "")
