from typing import Dict, Any, List
from .retriever import HybridEvidenceRetriever
from .translation import TranslationService, detect_language

class EvidenceRAGPipeline:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.translator = TranslationService(self.config.get("translation_enabled", True))
        self.retriever = HybridEvidenceRetriever(
            embedding_model=self.config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
            device=self.config.get("embedding_device", "cpu"),
            chunk_size_words=self.config.get("chunk_size_words", 180),
            chunk_overlap_words=self.config.get("chunk_overlap_words", 35),
            rrf_k=self.config.get("rrf_k", 60)
        )
        self.document_translation = {}

    def prepare_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        prepared = []
        for i, doc in enumerate(documents):
            doc_id = str(doc.get("document_id", doc.get("id", f"doc_{i:05d}")))
            original = doc.get("text") or doc.get("content") or doc.get("document") or ""
            lang = doc.get("language") or detect_language(original)
            translated = self.translator.to_english(original, lang)
            row = {
                "document_id": doc_id,
                "original_text": original,
                "english_text": translated.get("english_text"),
                "language": translated.get("original_language"),
                "translation_status": translated.get("translation_status"),
                "translation_error": translated.get("translation_error"),
                "metadata": doc.get("metadata", {})
            }
            self.document_translation[doc_id] = row
            if row["english_text"]:
                prepared.append(row)
        return prepared

    def index(self, documents: List[Dict[str, Any]]):
        prepared = self.prepare_documents(documents)
        self.retriever.add_documents(prepared)
        return {
            "documents_received": len(documents),
            "documents_indexed": len(prepared),
            "chunks_indexed": len(self.retriever.chunks),
            "dense_retrieval_available": self.retriever.dense_available,
            "translation_failures": sum(x["translation_status"] == "failed" for x in self.document_translation.values())
        }

    def run(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        question = sample.get("question", "")
        answer = sample.get("answer", sample.get("ai_answer", ""))
        q_translation = self.translator.to_english(question, sample.get("question_language"))
        a_translation = self.translator.to_english(answer, sample.get("answer_language"))
        query = q_translation.get("english_text") or ""
        evidence = self.retriever.retrieve(
            query,
            top_k=self.config.get("top_k_final", 8),
            top_k_bm25=self.config.get("top_k_bm25", 12),
            top_k_semantic=self.config.get("top_k_semantic", 12),
            semantic_weight=self.config.get("semantic_weight", 1.0),
            bm25_weight=self.config.get("bm25_weight", 1.0)
        )
        context = []
        for item in evidence:
            source = self.document_translation.get(item["document_id"], {})
            context.append({
                "evidence_id": item["chunk_id"],
                "document_id": item["document_id"],
                "text": item["text"],
                "original_language": source.get("language", "en"),
                "translation_status": source.get("translation_status", "not_needed"),
                "retrieval_rank": item["retrieval_rank"],
                "retrieval_score": item["retrieval_score"],
                "channel_scores": item["channel_scores"],
                "metadata": item.get("metadata", {})
            })
        return {
            "schema_version": "1.0",
            "sample_id": str(sample.get("sample_id", sample.get("id", "sample_unknown"))),
            "language": {
                "question": q_translation.get("original_language"),
                "answer": a_translation.get("original_language"),
                "processing_language": "en",
                "question_translation_status": q_translation.get("translation_status"),
                "answer_translation_status": a_translation.get("translation_status")
            },
            "input": {
                "question_original": question,
                "question_english": q_translation.get("english_text"),
                "answer_original": answer,
                "answer_english": a_translation.get("english_text")
            },
            "retrieval": {
                "method": "hybrid_bm25_dense_rrf" if self.retriever.dense_available else "bm25_fallback",
                "evidence_count": len(context),
                "evidence": context
            },
            "rag_context": self.build_context(context),
            "integration": {
                "claim_extraction_input": a_translation.get("english_text"),
                "nli_premise_candidates": [x["text"] for x in context],
                "nli_hypothesis_source": "claim_extraction_output",
                "requires_translation_review": (
                    q_translation.get("translation_status") == "failed" or
                    a_translation.get("translation_status") == "failed"
                )
            }
        }

    @staticmethod
    def build_context(evidence: List[Dict[str, Any]]) -> str:
        return "\n\n".join(
            f"[Evidence {i+1} | document_id={x['document_id']} | evidence_id={x['evidence_id']}]\n{x['text']}"
            for i, x in enumerate(evidence)
        )
