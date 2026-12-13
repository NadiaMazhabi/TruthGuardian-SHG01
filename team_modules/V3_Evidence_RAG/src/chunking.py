import re
from typing import List, Dict, Any

def normalize_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def chunk_document(text: str, document_id: str, metadata: Dict[str, Any] = None,
                   chunk_size_words: int = 180, overlap_words: int = 35) -> List[Dict[str, Any]]:
    clean = normalize_text(text)
    if not clean:
        return []
    words = clean.split()
    size = max(30, int(chunk_size_words))
    overlap = min(max(0, int(overlap_words)), size - 1)
    stride = size - overlap
    chunks = []
    for start in range(0, len(words), stride):
        part = words[start:start + size]
        if not part:
            break
        chunks.append({
            "chunk_id": f"{document_id}::chunk_{len(chunks):04d}",
            "document_id": str(document_id),
            "text": " ".join(part),
            "start_word": start,
            "end_word": start + len(part),
            "metadata": metadata or {}
        })
        if start + size >= len(words):
            break
    return chunks
