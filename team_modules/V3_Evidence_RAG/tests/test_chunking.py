from src.chunking import chunk_document

def test_chunk_document_keeps_ids():
    chunks = chunk_document(' '.join(['evidence'] * 400), 'D1', chunk_size_words=100, overlap_words=20)
    assert len(chunks) >= 4
    assert all(x['document_id'] == 'D1' for x in chunks)
    assert chunks[0]['chunk_id'].startswith('D1::')
