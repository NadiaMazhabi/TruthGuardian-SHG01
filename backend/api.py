"""Truth Guardian 12.0 single-server FastAPI interface."""
from __future__ import annotations
import json, os, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,StreamingResponse,Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .providers import configure,config_status,read_env_file,DEFAULT_ONLINE_MODEL,OnlineUnavailable
from .ollama import OllamaClient,OllamaUnavailable
from .builtin9 import BuiltinUnavailable
from .builtin9 import installed as qwen_installed
from .voice import generate_mp3,spoken_report
from .challenge10 import ChallengeInput,validate_challenge
ROOT=Path(__file__).resolve().parents[1]
FRONT=ROOT/'frontend'
read_env_file(ROOT)
app=FastAPI(title='Truth Guardian · VERITY V10',version='12.0.0',docs_url='/api/docs')
app.mount('/static',StaticFiles(directory=str(FRONT)),name='static')
app.mount('/avatar',StaticFiles(directory=str(ROOT/'assets'/'avatar')),name='avatar')
app.mount('/avatar3d',StaticFiles(directory=str(ROOT/'assets'/'avatar3d')),name='avatar3d')

class AnalyzeRequest(BaseModel):
    answer:str=Field(min_length=1,max_length=18000)
    provider:str='auto'
    model:str='llama3.2:latest'
    online_model:str=DEFAULT_ONLINE_MODEL
    language:str='en'
    search:bool=True
    evidence:str=''
    max_claims:int=Field(default=5,ge=1,le=10)
    challenger_provider:str='none'
    challenger_model:str|None=None
class ProviderSettings(BaseModel):
    api_key:str=Field(default='',max_length=320)
    online_model:str=Field(default=DEFAULT_ONLINE_MODEL,max_length=140)
    clear_key:bool=False
class V10Envelope(BaseModel):
    sample: ChallengeInput
    provider: str = 'auto'
    local_model: str = 'auto'
    online_model: str = DEFAULT_ONLINE_MODEL
    mode: str = 'normal'
    checks: int = Field(default=2,ge=2,le=5)
    web_opt_in: bool = False
    cloud_opt_in: bool = False
    challenger_provider: str = 'none'
    challenger_model: str = 'auto'
    challenger_online_model: str | None = None
    run_id: str | None = Field(default=None, max_length=80)

class SpeechRequest(BaseModel):
    online_voice_opt_in:bool=False
    report:dict
    language:str='en'

@app.get('/')
def home():return FileResponse(FRONT/'index.html',headers={'Cache-Control':'no-store'})
@app.get('/favicon.ico',include_in_schema=False)
def favicon():return Response(status_code=204)
@app.get('/api/v10/models')
@app.get('/api/models')
def models():
    from .v10.model_registry import discover
    return discover()
@app.get('/api/v10/free-models')
def free_models(refresh:bool=False):
    from .providers import free_model_catalog
    return free_model_catalog(refresh=refresh)

@app.get('/api/health')
def health(response:Response):
    response.headers['Cache-Control']='no-store'
    return {'service':'truth-guardian','version':app.version,'status':'ready'}

@app.get('/api/lab')
def lab():
    base=ROOT/'models'
    scores={}
    for label,filename in [('alignment','alignment_neural_v1019_metrics.json'),('ragtruth','v10_ragtruth_validation.json'),('sentence','v10_span_screen_metrics.json'),('error_types','v10_error_types_metrics.json'),('context_claim','v10_context_claim_metrics.json'),('response_ensemble','v10_response_meta_metrics.json'),('context_boost','v108_context_boost_metrics.json'),('evidence_ranker_experiment','v108_evidence_ranker_metrics.json'),('response_fusion_experiment','v108_response_fusion_metrics.json'),('truthnet','truthnet_v1011_metrics.json'),('truthnet_aggregate','truthnet_aggregate_metrics.json'),('truthnet_reranker','truthnet_reranker_metrics.json'),('truthnet_semantic_fusion','truthnet_semantic_fusion_metrics.json'),('truthnet_refine','refine_candidate/truthnet_v1011_metrics.json'),('truthnet_aggregate_refine','aggregate_candidate/truthnet_aggregate_metrics.json'),('truthnet_consensus','truthnet_consensus_metrics.json')]:
        path=base/filename
        if path.exists():
            try:scores[label]=json.loads(path.read_text(encoding='utf-8'))
            except (ValueError,OSError):pass
    for key, name in [('v11_response','training.json'),('v11_external','external_metrics.json'),('verdict_audit','verdict_stats.json')]:
        try:
            scores[key]=json.loads((ROOT/'reports'/'V11'/name).read_text(encoding='utf-8'))
        except (ValueError,OSError):
            pass
    return {'reports':scores,'note':'RAGBench adherence is not a universal hallucination probability. See minority-class F1; accuracy alone is misleading.'}

@app.post('/api/provider')
def set_provider(body:ProviderSettings):
    return configure(key= '' if body.clear_key else (body.api_key or None),model=body.online_model)

@app.post('/api/v10/openrouter/verify')
def verify_openrouter():
    from .providers import verify_api_key
    return verify_api_key()
@app.post('/api/v10/challenge/validate')
def validate_v10_challenge(req:ChallengeInput):
    """Phase 0 only: validate and preserve official challenge fields; no scores."""
    return validate_challenge(req)

@app.get('/api/v10/status')
def v10_status(refresh:bool=False):
    from .v10 import (alignment_neural, context_boost, engine, learned_relation, neural_consensus,
                      neural_ranker, response_meta, semantic_fusion, truthnet, window_neural)
    errors = {}

    def probe(name, load, fallback=None):
        try:
            return load()
        except Exception as exc:
            errors[name] = f'{type(exc).__name__}: {str(exc)[:300]}'
            return fallback

    if refresh:
        # Keep loaded transformer instances, but retry failed/updated local packs immediately.
        with engine._semantic_lock:
            for name,loader in [('nli_model',engine._get_nli_cached),('multilingual_encoder',engine._get_encoder_cached)]:
                if name in engine._semantic_retry:
                    loader.cache_clear()
                    engine._semantic_retry.pop(name,None)
                engine._semantic_stamps.pop(name,None)
        for loader in (engine.get_risk_model, engine.get_span_model, engine.get_error_type_model, truthnet.load,
                       truthnet.load_aggregate, truthnet.runtime_health, context_boost.load, neural_consensus.load,
                       window_neural.load, alignment_neural.load, response_meta.load, learned_relation.load,
                       semantic_fusion.load, neural_ranker.load):
            if hasattr(loader,'cache_clear'):loader.cache_clear()
    neural = probe('TruthNet', truthnet.runtime_health, {})
    boost = probe('Context boosting', context_boost.load)
    consensus = probe('Neural consensus', neural_consensus.load)
    risk, risk_note = probe('Response screener', engine.get_risk_model, (None, 'Load failed'))
    nli, nli_note = probe('NLI', engine.get_nli, (None, 'Load failed'))
    encoder, encoder_note = probe('Embeddings', engine.get_encoder, (None, 'Load failed'))
    return {
        'version':app.version, 'window_neural_research_ready':probe('Window MLP',window_neural.load) is not None,
        'alignment_neural_ready':probe('Alignment MLP',alignment_neural.load) is not None,
        'truthnet_ready':bool(neural.get('response', {}).get('available')),
        'truthnet_aggregate_ready':bool(neural.get('aggregate', {}).get('available')), 'truthnet_runtime_health':neural,
        'truthnet_consensus_ready':consensus is not None,
        'truthnet_consensus_active':bool(probe('Consensus activation',lambda:consensus is not None and consensus['enabled'][0])),
        'neural_reranker_ready':probe('Reranker',neural_ranker.load) is not None,
        'semantic_fusion_ready':probe('Semantic fusion',semantic_fusion.load) is not None,
        'trained_response_risk_ready':risk is not None, 'trained_response_model_error':risk_note,
        'trained_response_ensemble_ready':probe('Response ensemble',response_meta.load) is not None,
        'trained_context_claim_ready':boost is not None or probe('Context relation',learned_relation.load) is not None,
        'context_boost_active':bool(probe('Boost activation',lambda:boost is not None and boost['enabled'][0])),
        'trained_sentence_screen_ready':probe('Sentence screener',engine.get_span_model,(None,None))[0] is not None,
        'trained_error_types_ready':probe('Error types',engine.get_error_type_model,(None,None))[0] is not None,
        'multilingual_nli_ready':nli is not None,'multilingual_nli_note':nli_note,
        'multilingual_embedding_ready':encoder is not None,'multilingual_embedding_note':encoder_note,
        'nli_path':str(probe('NLI path',lambda:engine.semantic_model_path('nli_model'),'')),
        'embedding_path':str(probe('Encoder path',lambda:engine.semantic_model_path('multilingual_encoder'),'')),
        'runtime_root':str(ROOT),'runtime_python':__import__('sys').executable,
        'qwen_installed':bool(probe('Qwen',qwen_installed)), 'diagnostic_errors':errors,
        'note':'Readiness is reported per component. Screening probabilities describe the training task.'
    }

@app.get('/api/v10/avatar/status')
def avatar_status():
    path=ROOT/'assets'/'avatar3d'/'BLENDER_CHIBI.glb'
    viewer=(FRONT/'vendor'/'three.module.js').exists() and (FRONT/'vendor'/'loaders'/'GLTFLoader.js').exists()
    return {'external_ready':path.is_file() and path.stat().st_size>1024,
            'renderer_ready':viewer,'avatar_size':path.stat().st_size if path.exists() else 0,
            'backend_status':'ready' if viewer and path.is_file() else 'procedural_fallback'}

@app.get('/api/v10/scenarios')
def v10_scenarios():
    return json.loads((ROOT/'data'/'team_scenarios.json').read_text(encoding='utf-8'))

@app.get('/api/v10/guide')
def v10_guide():
    return {'colors':{'SUPPORTED':'Evidence-backed; source-quote or NLI evidence, not guaranteed true.',
        'CONTRADICTED':'Evidence contradicts claim; inspect source relation.',
        'INSUFFICIENT_EVIDENCE':'Unverified; not necessarily false.',
        'NOT_EVALUATED':'No verifier ran.'},
        'investigate':'2 to 5 adversarial LLM prompts, with source-quote validation; evidence alone controls groundedness.',
        'web':'With consent, Auto searches the web even if documents are provided; the challenge-documents verdict stays separate. Supplied-only mode skips the web.',
        'scores':'Trained RAGTruth response risk is English benchmark-domain only; Factual Support is a descriptive ratio. No cross-domain calibrated confidence is invented.'}

@app.post('/api/v10/analyze')
def v10_analyze(body:V10Envelope):
    from .v10.engine import analyze
    from .providers import OnlineUnavailable
    try:return analyze(body.sample,provider=body.provider,local_model=body.local_model,
            online_model=body.online_model,mode=body.mode if body.mode in ('normal','investigate') else 'normal',
            checks=body.checks,web_opt_in=body.web_opt_in,challenger_provider=body.challenger_provider,challenger_model=body.challenger_model,challenger_online_model=body.challenger_online_model,cloud_opt_in=body.cloud_opt_in)
    except (ValueError,OnlineUnavailable) as exc:raise HTTPException(400,str(exc)) from exc
    except Exception as exc:raise HTTPException(500,'Analysis failed: '+type(exc).__name__) from exc

@app.post('/api/v10/investigate')
def v10_investigate(body:V10Envelope):
    return v10_analyze(body.model_copy(update={'mode':'investigate'}))

# One streamed run per ID; separate sessions cannot cancel another run accidentally.
_runs = {}
_runs_lock = threading.Lock()

@app.post('/api/v10/cancel/{run_id}')
def cancel_analysis(run_id: str):
    with _runs_lock:
        event = _runs.get(run_id)
        if event is None:
            return {'status': 'not_running'}
        event.set()
    return {'status': 'cancelling'}

@app.post('/api/v10/analyze/stream')
def v10_stream(body:V10Envelope):
    """NDJSON execution trace and cooperative cancellation of the actual worker."""
    from queue import Queue, Empty
    from .v10.engine import analyze
    from .v10.cancellation import AnalysisCancelled, current_cancel, checkpoint
    run_id=body.run_id or uuid.uuid4().hex
    stop=threading.Event()
    q=Queue();started=time.monotonic()
    def emit(stage,message):
        # Also invoked by the retrieval pool; check the shared event directly.
        if stop.is_set(): raise AnalysisCancelled()
        q.put({'type':'event','stage':stage,'message':message,'elapsed':round(time.monotonic()-started,2)})
    def run():
        token=current_cancel.set(stop)
        try:
            checkpoint()
            report=analyze(body.sample,provider=body.provider,local_model=body.local_model,
                online_model=body.online_model,mode=body.mode if body.mode in ('normal','investigate') else 'normal',
                checks=body.checks,web_opt_in=body.web_opt_in,emit=emit,challenger_provider=body.challenger_provider,challenger_model=body.challenger_model,challenger_online_model=body.challenger_online_model,cloud_opt_in=body.cloud_opt_in)
            with _runs_lock:
                checkpoint()
                _runs.pop(run_id,None)
                q.put({'type':'result','report':report})
        except AnalysisCancelled:
            q.put({'type':'cancelled','message':'Analysis stopped; no new verdict generated.'})
        except Exception as exc:
            q.put({'type':'error','message':f'{type(exc).__name__}: {str(exc)[:500]}'})
        finally:
            current_cancel.reset(token)
            with _runs_lock:
                if _runs.get(run_id) is stop:_runs.pop(run_id,None)
            q.put(None)
    def events():
        with _runs_lock:
            duplicate=run_id in _runs
            if not duplicate:_runs[run_id]=stop
        if duplicate:
            yield json.dumps({'type':'error','message':'Analysis ID already running'})+'\n';return
        threading.Thread(target=run,daemon=True).start()
        try:
            yield json.dumps({'type':'started','run_id':run_id})+'\n'
            while True:
                try:item=q.get(timeout=1)
                except Empty:
                    yield json.dumps({'type':'heartbeat','cancelling':stop.is_set()})+'\n';continue
                if item is None:break
                yield json.dumps(item,ensure_ascii=False)+'\n'
        finally:stop.set()
    return StreamingResponse(events(),media_type='application/x-ndjson',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

@app.post('/api/speech')
def speech(req:SpeechRequest):
    if not req.online_voice_opt_in:raise HTTPException(403,'Online voice requires explicit consent; browser local voice is preferred.')
    text=spoken_report(req.report,req.language)
    audio,error=generate_mp3(text,req.language)
    if error:raise HTTPException(503,'Voice server unavailable. Browser voice remains available.')
    return Response(content=audio,media_type='audio/mpeg',headers={'Cache-Control':'no-store, private','Pragma':'no-cache'})

if __name__=='__main__':
    from .local_server import serve
    serve(app)
