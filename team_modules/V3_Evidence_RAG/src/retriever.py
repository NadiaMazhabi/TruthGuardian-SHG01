import re
import math
from typing import List, Dict, Any, Optional
import numpy as np
from .chunking import chunk_document, normalize_text

def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+|[^\W\d_]+", (text or "").lower(), flags=re.UNICODE)

class HybridEvidenceRetriever:
    """
    Hybrid lexical + dense retriever with Reciprocal Rank Fusion.
    Dense retrieval is optional: BM25 remains operational if the embedding
    package/model is unavailable. This module retrieves evidence; it does not
    decide whether a claim is true.
    """
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str = "cpu", chunk_size_words: int = 180,
                 chunk_overlap_words: int = 35, rrf_k: int = 60):
        self.embedding_model_name = embedding_model
        self.device = device
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.rrf_k = rrf_k
        self.chunks = []
        self.bm25 = None
        self.embeddings = None
        self.model = None
        self.dense_available = False

    def add_documents(self, documents: List[Dict[str, Any]]):
        new_chunks = []
        for i, doc in enumerate(documents):
            doc_id = str(doc.get("document_id", doc.get("id", f"doc_{i:05d}")))
            text = doc.get("english_text") or doc.get("text") or doc.get("content") or ""
            if not text:
                continue
            new_chunks.extend(chunk_document(
                text, doc_id, doc.get("metadata", {}),
                self.chunk_size_words, self.chunk_overlap_words
            ))
        self.chunks = new_chunks
        if not self.chunks:
            self.bm25 = None
            self.embeddings = None
            return self
        corpus = [tokenize(x["text"]) for x in self.chunks]
        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi(corpus)
        except Exception:
            self.bm25 = None
        self._build_dense_index()
        return self

    def _build_dense_index(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.embedding_model_name, device=self.device)
            texts = [x["text"] for x in self.chunks]
            self.embeddings = self.model.encode(
                texts, batch_size=16, show_progress_bar=False,
                convert_to_numpy=True, normalize_embeddings=True
            ).astype("float32")
            self.dense_available = True
        except Exception:
            self.model = None
            self.embeddings = None
            self.dense_available = False

    def _lexical_search(self, query: str, top_k: int):
        if self.bm25 is None:
            terms = set(tokenize(query))
            scores = [sum(t in set(tokenize(c["text"])) for t in terms) for c in self.chunks]
        else:
            scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(np.asarray(scores))[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _semantic_search(self, query: str, top_k: int):
        if not self.dense_available or self.model is None or self.embeddings is None:
            return []
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in order]

    def retrieve(self, query: str, top_k: int = 8, top_k_bm25: int = 12,
                 top_k_semantic: int = 12, semantic_weight: float = 1.0,
                 bm25_weight: float = 1.0) -> List[Dict[str, Any]]:
        if not self.chunks or not normalize_text(query):
            return []
        lexical = self._lexical_search(query, top_k_bm25)
        semantic = self._semantic_search(query, top_k_semantic)
        fused = {}
        raw = {}
        for weight, results, channel in (
            (bm25_weight, lexical, "bm25"),
            (semantic_weight, semantic, "semantic")
        ):
            for rank, (idx, score) in enumerate(results, start=1):
                fused[idx] = fused.get(idx, 0.0) + weight / (self.rrf_k + rank)
                raw.setdefault(idx, {})[channel] = score
        ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]
        output = []
        for rank, idx in enumerate(ranked, start=1):
            item = dict(self.chunks[idx])
            item["retrieval_rank"] = rank
            item["retrieval_score"] = float(fused[idx])
            item["channel_scores"] = raw.get(idx, {})
            item["retrieval_channels"] = list(raw.get(idx, {}).keys())
            output.append(item)
        return output
