from dataclasses import asdict
from .config import SETTINGS
from .language import detect_language, EnglishTranslator
from .claims import extract_claims
from .retrieval import EvidenceRetriever
from .nli import NLIEngine

class TruthGuardianPipeline:
    def __init__(self):
        self.settings = SETTINGS
        self.translator = EnglishTranslator(
            self.settings.translation_model, self.settings.device
        )
        self.retriever = None
        self.nli = None

    def _to_english(self, text, lang):
        if lang == "en":
            return text
        if not self.settings.use_translation:
            raise ValueError("Non-English input encountered while translation is disabled.")
        return self.translator.translate(text, lang)

    def _load_analysis_models(self):
        if self.retriever is None:
            self.retriever = EvidenceRetriever(
                self.settings.embedding_model, self.settings.device,
                self.settings.top_k_evidence
            )
        if self.nli is None:
            self.nli = NLIEngine(
                self.settings.nli_model, self.settings.device,
                self.settings.max_nli_length
            )

    def analyze(self, sample):
        question = sample.get("question", "")
        answer = sample.get("answer", "")
        docs = sample.get("documents", [])
        if not answer.strip():
            raise ValueError("Input answer is empty.")
        if not docs:
            raise ValueError("No retrieved documents supplied.")

        combined = "\n".join([question, answer] + [d.get("text", "") for d in docs])
        language = detect_language(combined)
        answer_lang = detect_language(answer)
        translated_question = self._to_english(question, detect_language(question)) if question else ""
        translated_answer = self._to_english(answer, answer_lang)
        translated_docs = []
        for doc in docs:
            doc_text = doc.get("text", "")
            doc_lang = detect_language(doc_text)
            translated_docs.append({
                "document_id": doc.get("document_id", "unknown"),
                "text": self._to_english(doc_text, doc_lang),
                "original_text": doc_text,
                "detected_language": doc_lang
            })

        self.translator.unload()
        self._load_analysis_models()
        claims = extract_claims(answer, translated_answer)
        results = []
        for claim in claims:
            evidence = self.retriever.retrieve(claim.text_english, translated_docs)
            pair_results = []
            for item in evidence:
                pred = self.nli.predict(item["text"], claim.text_english)
                pair_results.append({**item, **pred})
            best_entail = max(
                [x["nli_scores"]["entailment"] for x in pair_results], default=0.0
            )
            best_contra = max(
                [x["nli_scores"]["contradiction"] for x in pair_results], default=0.0
            )
            if best_entail >= self.settings.entailment_threshold and best_entail >= best_contra:
                verdict = "SUPPORTED"
                confidence = best_entail
            elif best_contra >= self.settings.contradiction_threshold:
                verdict = "CONTRADICTED"
                confidence = best_contra
            else:
                verdict = "NOT_ENOUGH_EVIDENCE"
                confidence = max(best_entail, best_contra)

            results.append({
                **asdict(claim),
                "verdict": verdict,
                "confidence": round(float(confidence), 6),
                "best_entailment_score": round(float(best_entail), 6),
                "best_contradiction_score": round(float(best_contra), 6),
                "evidence": pair_results
            })

        total = len(results)
        supported = sum(x["verdict"] == "SUPPORTED" for x in results)
        contradicted = sum(x["verdict"] == "CONTRADICTED" for x in results)
        unknown = total - supported - contradicted
        risk = (contradicted + 0.5 * unknown) / total if total else 1.0
        if total and supported == total:
            answer_verdict = "GROUNDED"
        elif supported > 0 and (contradicted > 0 or unknown > 0):
            answer_verdict = "PARTIALLY_GROUNDED"
        else:
            answer_verdict = "HALLUCINATED_OR_UNSUPPORTED"

        return {
            "sample_id": sample.get("sample_id", "unknown"),
            "detected_input_language": language,
            "answer_language": answer_lang,
            "question_english": translated_question,
            "answer_original": answer,
            "answer_english": translated_answer,
            "answer_verdict": answer_verdict,
            "hallucination_risk_score": round(float(risk), 6),
            "risk_score_note": "Uncalibrated heuristic; not a calibrated probability.",
            "claim_counts": {
                "total": total, "supported": supported,
                "contradicted": contradicted, "not_enough_evidence": unknown
            },
            "claims": results
        }
