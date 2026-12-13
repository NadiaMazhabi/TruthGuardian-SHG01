"""Download and verify real multilingual NLI + semantic retrieval model weights.

Explicit command only. Never called as an implicit requirement of startup.
Hugging Face caching preserves downloaded blobs across interrupted transfers.
"""
from __future__ import annotations
import argparse, json, sys, traceback, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.providers import read_env_file
read_env_file(ROOT)
NLI='MoritzLaurer/mDeBERTa-v3-base-mnli-xnli'
EMBED='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

def install_nli():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    dest=Path(os.environ.get('TG_NLI_PATH') or ROOT/'models'/'nli_model').expanduser().resolve();dest.mkdir(parents=True,exist_ok=True)
    print(f'Fetching {NLI}; interrupted files are cached and resumed by the Hugging Face client.',flush=True)
    try:tokenizer=AutoTokenizer.from_pretrained(NLI)
    except Exception:tokenizer=AutoTokenizer.from_pretrained(NLI,use_fast=False)
    network_model=AutoModelForSequenceClassification.from_pretrained(NLI)
    tokenizer.save_pretrained(dest)
    network_model.save_pretrained(dest,safe_serialization=True)
    # Fresh load using ONLY the local directory. Fail rather than misreport readiness.
    try:tokenizer=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    except Exception:tokenizer=AutoTokenizer.from_pretrained(dest,local_files_only=True,use_fast=False)
    model=AutoModelForSequenceClassification.from_pretrained(dest,local_files_only=True).eval()
    with torch.no_grad():
        _=model(**tokenizer('The building is in Paris.','The building is in France.',return_tensors='pt',max_length=64,truncation=True))
    labels=[str(v).lower() for v in model.config.id2label.values()]
    assert any('entail' in x for x in labels) and any('contrad' in x for x in labels) and any('neutral' in x for x in labels),labels
    (dest/'VERIFIED_INSTALL.json').write_text(json.dumps({'model':NLI,'verified_local_inference':True},indent=2),encoding='utf8')
    print('VERIFIED: multilingual NLI model loaded from the local folder and ran one inference.',flush=True)

def install_embedding():
    from sentence_transformers import SentenceTransformer
    dest=Path(os.environ.get('TG_EMBEDDING_PATH') or ROOT/'models'/'multilingual_encoder').expanduser().resolve();dest.mkdir(parents=True,exist_ok=True)
    print(f'Fetching {EMBED}; model cache supports interrupted download recovery.',flush=True)
    model=SentenceTransformer(EMBED,device='cpu')
    model.save(str(dest))
    local=SentenceTransformer(str(dest),device='cpu',local_files_only=True)
    vectors=local.encode(['The Eiffel Tower is located in Paris.','برج ایفل در پاریس است.'],normalize_embeddings=True)
    assert vectors.shape[0]==2 and vectors.shape[1]>100
    (dest/'VERIFIED_INSTALL.json').write_text(json.dumps({'model':EMBED,'verified_local_inference':True},indent=2),encoding='utf8')
    print('VERIFIED: semantic multilingual encoder loaded from the local folder.',flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--nli',action='store_true')
    parser.add_argument('--embedding',action='store_true')
    parser.add_argument('--all',action='store_true')
    args=parser.parse_args()
    if not (args.all or args.nli or args.embedding):parser.error('Explicitly choose --nli, --embedding or --all')
    if args.all or args.nli:install_nli()
    if args.all or args.embedding:install_embedding()
    print('Models installed and locally validated. Restart Truth Guardian.',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('\nFAILED: ',type(exc).__name__,str(exc),flush=True)
        print('The normal app remains usable. No absent model will be reported as installed.',flush=True)
        sys.exit(1)
