"""Local read-only diagnostic. No downloads, remote calls or training."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10 import model_registry,engine
from backend.ollama import OllamaClient
from backend.builtin9 import installed

def main():
    from backend.providers import read_env_file
    read_env_file(ROOT)
    print('TRUTH GUARDIAN 11.0 - AI RUNTIME CHECK',flush=True)
    print('Project root:',ROOT,flush=True)
    print('Python executable:',sys.executable,flush=True)
    from importlib.metadata import version,PackageNotFoundError
    for package in ('torch','transformers','sentence-transformers','sentencepiece','protobuf'):
        try:print(package,version(package),flush=True)
        except PackageNotFoundError:print(package,'MISSING',flush=True)
    for folder in ('nli_model','multilingual_encoder'):
        path=engine.semantic_model_path(folder)
        print('Model folder:',path,'exists:',path.is_dir(),flush=True)
        if path.is_dir():print('Local files:',', '.join(x.name for x in path.iterdir()),flush=True)
    local=model_registry.discover()
    print('Ollama:',local['ollama_state'],flush=True)
    print('Detected local models:',', '.join(x['id'] for x in local['local_models']) or 'none',flush=True)
    print('Qwen GGUF package:', 'present' if installed() else 'not installed',flush=True)
    for label,fn in [('Response ML',engine.get_risk_model),('Span ML',engine.get_span_model),('Error types ML',engine.get_error_type_model),('Multilingual NLI',engine.get_nli),('Multilingual embedding',engine.get_encoder)]:
        try:
            model,note=fn();print(label+': '+('READY' if model is not None else 'UNAVAILABLE')+(f' ({note})' if note else ''),flush=True)
        except Exception as exc:print(label+': ERROR '+type(exc).__name__+': '+str(exc)[:220],flush=True)
    from backend.v10 import truthnet
    print('TruthNet neural weights:', 'READY' if truthnet.load() is not None else 'UNAVAILABLE',flush=True)
    health=truthnet.runtime_health()
    for name,value in health.items():print('TruthNet '+name+':',value,flush=True)
    failed=not all(value.get('available') for value in health.values())
    nli,_=engine.get_nli()
    if nli is not None:
        try:
            from backend.v10.score_reporting import validate_nli
            result=validate_nli(engine.run_nli('The door is closed.','The door is open.'))
            if result is None:raise RuntimeError('No NLI score returned')
            print('Local NLI inference:',result,flush=True)
        except Exception as exc:
            failed=True;print('NLI inference failed:',type(exc).__name__,str(exc)[:200],flush=True)
    encoder,_=engine.get_encoder()
    if encoder is not None:
        try:
            vectors=encoder.encode(['A short sentence.','Une phrase courte.'],normalize_embeddings=True)
            print('Local embedding inference: shape',vectors.shape,flush=True)
        except Exception as exc:
            failed=True;print('Embedding inference failed:',type(exc).__name__,str(exc)[:200],flush=True)
    print('Check finished. Readiness is not a guarantee of accuracy.',flush=True)
    if '--strict' in sys.argv and (nli is None or encoder is None or failed):return 1
    return 0
if __name__=='__main__':sys.exit(main())
