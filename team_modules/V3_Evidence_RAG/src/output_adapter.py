import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd

def make_integration_record(rag_result: Dict[str, Any],
                            claim_results: List[Dict[str, Any]] = None,
                            nli_results: List[Dict[str, Any]] = None,
                            risk_result: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Stable hand-off contract. Upstream/downstream model results are optional,
    allowing this task to run independently before the other team modules exist.
    """
    claims = claim_results or []
    nli = nli_results or []
    risk = risk_result or {}
    return {
        "schema_version": "1.0",
        "sample_id": rag_result.get("sample_id"),
        "processing_language": "en",
        "language": rag_result.get("language", {}),
        "question": rag_result.get("input", {}).get("question_original"),
        "answer": rag_result.get("input", {}).get("answer_original"),
        "answer_english": rag_result.get("input", {}).get("answer_english"),
        "retrieval_method": rag_result.get("retrieval", {}).get("method"),
        "evidence": rag_result.get("retrieval", {}).get("evidence", []),
        "rag_context": rag_result.get("rag_context", ""),
        "claims": claims,
        "nli_results": nli,
        "answer_verdict": risk.get("answer_verdict", "PENDING_NLI"),
        "hallucination_risk": risk.get("hallucination_risk"),
        "risk_probability": risk.get("risk_probability"),
        "explanation": risk.get("explanation", "Evidence retrieved; final verification is pending NLI and claim-level analysis."),
        "integration_status": {
            "evidence_retrieval_complete": True,
            "claim_extraction_complete": bool(claims),
            "nli_complete": bool(nli),
            "risk_assessment_complete": bool(risk)
        }
    }

def save_outputs(records: List[Dict[str, Any]], output_dir: str = "outputs",
                 prefix: str = "truth_guardian"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{prefix}_integration.json"
    csv_path = out / f"{prefix}_integration.csv"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    flat = []
    for r in records:
        flat.append({
            "sample_id": r.get("sample_id"),
            "processing_language": r.get("processing_language"),
            "retrieval_method": r.get("retrieval_method"),
            "evidence_count": len(r.get("evidence", [])),
            "answer_verdict": r.get("answer_verdict"),
            "hallucination_risk": r.get("hallucination_risk"),
            "risk_probability": r.get("risk_probability"),
            "integration_status": json.dumps(r.get("integration_status", {}), ensure_ascii=False),
            "evidence_json": json.dumps(r.get("evidence", []), ensure_ascii=False)
        })
    pd.DataFrame(flat).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return str(json_path), str(csv_path)
