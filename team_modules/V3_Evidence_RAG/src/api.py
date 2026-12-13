from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from .rag_pipeline import EvidenceRAGPipeline
from .output_adapter import make_integration_record

app = FastAPI(title="Truth Guardian Evidence Retrieval API", version="1.0.0")
pipeline = EvidenceRAGPipeline()
indexed = False

class Document(BaseModel):
    document_id: Optional[str] = None
    id: Optional[str] = None
    text: str
    language: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class IndexRequest(BaseModel):
    documents: List[Document]

class AnalyzeRequest(BaseModel):
    sample_id: str = "api_sample"
    question: str
    answer: str
    documents: Optional[List[Document]] = None

@app.get("/health")
def health():
    return {"status": "ok", "indexed": indexed, "service": "truth-guardian-evidence-rag"}

@app.post("/index")
def index_documents(request: IndexRequest):
    global indexed
    try:
        report = pipeline.index([x.model_dump() for x in request.documents])
        indexed = True
        return report
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/retrieve")
def retrieve(request: AnalyzeRequest):
    global indexed
    try:
        if request.documents:
            pipeline.index([x.model_dump() for x in request.documents])
            indexed = True
        if not indexed:
            raise HTTPException(status_code=400, detail="Index documents first or provide documents in this request.")
        result = pipeline.run({
            "sample_id": request.sample_id,
            "question": request.question,
            "answer": request.answer
        })
        return make_integration_record(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
