"""Discover real local models; no user-typed identifier required."""
from ..ollama import OllamaClient,OllamaUnavailable
from ..builtin9 import BuiltinClient,installed
from ..providers import OpenRouterClient,config_status,free_model_catalog,CloudRateLimited

def discover():
    try: names=OllamaClient().models();state='ready' if names else 'no_models'
    except OllamaUnavailable:names=[];state='unreachable'
    names=list(dict.fromkeys(names));choices=[{'id':x,'provider':'ollama','label':x} for x in names]
    if installed():choices.insert(0,{'id':'qwen3.5-0.8b:included','provider':'builtin','label':'Qwen · built-in GGUF'})
    return {'local_models':choices,'ollama_state':state,'builtin_installed':installed(),'online_ready':config_status()['online_ready'],'default_model':choices[0]['id'] if choices else None,'key_status':config_status().get('key_status','unchecked')}

class AutoReviewClient:
    """Bounded per-request fallback; successful model stays first. No paid fallback.
    Retry a lone model on malformed JSON; timeout failures never spin forever.
    """
    def __init__(self,candidates,max_attempts=4):
        self.candidates=list(candidates);self.active=None;self.errors=[];self.max_attempts=max_attempts
        self.used_models=set();self.request_budget=120;self.requests_made=0;self.budget_exhausted=False
    def exclude(self,identifier):
        self.candidates=[x for x in self.candidates if x[1]!=identifier]
    def exclude_many(self,identifiers):
        self.candidates=[x for x in self.candidates if x[1] not in identifiers]
    def ask(self,model,system,user,temperature=0,num_predict=360):
        from .cancellation import checkpoint
        attempts=0
        cooling=False
        while self.candidates and attempts<self.max_attempts:
            checkpoint(); attempts+=1
            if self.requests_made>=self.request_budget:
                if not self.budget_exhausted:self.errors.append('Per-analysis reviewer request budget reached; unresolved claims require review.')
                self.budget_exhausted=True;break
            client,identifier,provider=self.candidates[0]
            if cooling and provider=='openrouter':
                local=next((x for x in self.candidates if x[2]!='openrouter'),None)
                if local is None:break
                self.candidates.remove(local);self.candidates.insert(0,local);continue
            try:
                self.requests_made+=1
                out=client.ask(identifier,system,user,temperature,num_predict)
                if not isinstance(out,dict) or not out:raise ValueError('empty structured response')
                checkpoint();actual=getattr(client,'last_model',None) or identifier;self.active=provider+': '+actual;self.used_models.add(actual);return out
            except CloudRateLimited as exc:
                self.errors.append('openrouter: rate limited; cloud candidates retained')
                if exc.retry_after<=3 and attempts<self.max_attempts:
                    from .cancellation import current_cancel
                    import time
                    event=current_cancel.get()
                    if event:event.wait(exc.retry_after)
                    else:time.sleep(exc.retry_after)
                    checkpoint();continue
                cooling=True
            except Exception as exc:
                checkpoint();self.errors.append(provider+': '+identifier+' · '+type(exc).__name__)
                if len(self.candidates)==1 and isinstance(exc,ValueError) and attempts<self.max_attempts:continue
                self.candidates.pop(0)
        raise RuntimeError('No configured reviewer completed a request: '+', '.join(self.errors[-8:]))

def resolve(mode,selection,online_model):
    if mode=='off':return None,'disabled'
    reg=discover();choices=reg['local_models'];requested=selection not in ('','auto',None)
    if mode in ('builtin','ollama'):
        preferred=[c for c in choices if c['provider']==mode]
        if requested and not any(c['id']==selection for c in preferred):return None,'Selected model is not installed for this provider.'
        choices=preferred+[c for c in choices if c['provider']!=mode]
    if mode=='openrouter':choices=[]
    if requested and mode!='openrouter':
        selected=[c for c in choices if c['id']==selection]
        if not selected:return None,'Selected local model is not installed or no longer available; refresh model list.'
        choices=selected+[c for c in choices if c['id']!=selection]
    candidates=[]
    # Explicit local modes never transmit input to a cloud provider.
    for c in choices:
        client=BuiltinClient() if c['provider']=='builtin' else OllamaClient(timeout=60 if len(choices)>1 else 150)
        candidates.append((client,c['id'],c['provider']))
    if mode in ('auto','openrouter') and reg['online_ready']:
        remote=OpenRouterClient(model=online_model or 'openrouter/free',timeout=40)
        # Prefer the requested ID; alternate only to currently advertised free models.
        catalog=free_model_catalog()['models']
        free_ids=[x['id'] for x in catalog]
        requested_id=remote.model
        if requested_id!='openrouter/free' and not requested_id.endswith(':free'):
            if mode=='openrouter':return None,'Selected model is not a free model; choose a free model or Auto.'
            requested_id='openrouter/free'
        # Explicit free IDs are preserved even during catalog outage. Never silently substitute.
        ids=list(dict.fromkeys([requested_id]+free_ids+['openrouter/free']))
        candidates.extend((remote,identifier,'openrouter') for identifier in ids)
    if candidates:
        first=candidates[0];return (AutoReviewClient(candidates),first[1]),('auto: ' if mode=='auto' else first[2]+': ')+first[1]
    return None,'No selected LLM available; trained models and search remain available.'
