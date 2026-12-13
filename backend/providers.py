"""Local-first LLM router with explicit OpenRouter fallback.

No API key is logged, returned to frontend or written to project files.
Use OPENROUTER_API_KEY env var, .env on the user's PC, or temporary UI session.
"""
from __future__ import annotations
import json
import os
import re
import threading
import time
from pathlib import Path
import requests
from .ollama import OllamaClient, OllamaUnavailable

DEFAULT_ONLINE_MODEL = 'openrouter/free'
CONFIG_LOCK = threading.RLock()
RUNTIME = {'api_key': '', 'key_status': 'unchecked', 'key_verified_at': 0, 'online_model': os.getenv('OPENROUTER_MODEL',DEFAULT_ONLINE_MODEL)}


def read_env_file(root:Path)->None:
    """Only read our own .env, never overwrite environment-injected secrets."""
    p=root/'.env'
    if not p.exists(): return
    try:
        for raw in p.read_text(encoding='utf-8-sig').splitlines():
            s=raw.strip()
            if not s or s.startswith('#') or '=' not in s: continue
            k,v=s.split('=',1)
            k=k.strip();v=v.strip().strip('"').strip("'")
            if k in ('OPENROUTER_API_KEY','OPENROUTER_MODEL','OLLAMA_HOST','TG_OLLAMA_CONTEXT','TG_NLI_PATH','TG_EMBEDDING_PATH') and v:
                os.environ.setdefault(k,v)
    except OSError:
        pass


def configure(key:str|None=None, model:str|None=None):
    with CONFIG_LOCK:
        if key is not None:
            RUNTIME['api_key'] = key.strip()
            RUNTIME['key_override']=True
            RUNTIME['key_status']='unchecked'; RUNTIME['key_verified_at']=0
        if model and re.fullmatch(r'[\w.\-/:]+',model) and len(model)<=120:
            RUNTIME['online_model'] = model
        return config_status()


def config_status():
    with CONFIG_LOCK:
        return {'online_ready':bool(current_api_key()),
                'online_model':RUNTIME['online_model'] or DEFAULT_ONLINE_MODEL,
                'key_status':RUNTIME['key_status'] if time.monotonic()-RUNTIME['key_verified_at']<300 else 'unchecked'}


def current_api_key():
    with CONFIG_LOCK:
        return RUNTIME['api_key'] if RUNTIME.get('key_override') else RUNTIME['api_key'] or os.getenv('OPENROUTER_API_KEY','')



def _fetch_free_model_catalog():
    """Fetch current public catalog; only text-in/text-out, zero price models.
    No key or user text is transmitted by discovery. Never guess a paid fallback.
    """
    from decimal import Decimal, InvalidOperation
    try:
        response=requests.get('https://openrouter.ai/api/v1/models',timeout=(4,8))
        response.raise_for_status(); result=[]
        for item in response.json().get('data',[]):
            ident=item.get('id',''); pricing=item.get('pricing') or {}; arch=item.get('architecture') or {}
            if not isinstance(ident,str) or not ident.endswith(':free'):continue
            try:
                if any(Decimal(str(pricing[k]))!=0 for k in ('prompt','completion')):continue
                if any(Decimal(str(pricing.get(k,0) or 0))!=0 for k in ('request','image','web_search','internal_reasoning')):continue
            except (KeyError,ValueError,InvalidOperation):continue
            if 'text' not in arch.get('input_modalities',['text']) or 'text' not in arch.get('output_modalities',['text']):continue
            result.append({'id':ident,'label':str(item.get('name') or ident),'context_length':int(item.get('context_length') or 0)})
        return {'models':sorted(result,key=lambda x:(-x['context_length'],x['id'])),'status':'ready'}
    except (requests.RequestException,ValueError,TypeError,AttributeError):
        return {'models':[],'status':'unavailable'}

_catalog_lock=threading.Lock()
_catalog_cache=None
_catalog_until=0.0

def free_model_catalog(refresh=False):
    global _catalog_cache,_catalog_until
    with _catalog_lock:
        now=time.monotonic()
        if refresh or _catalog_cache is None or now>=_catalog_until:
            fresh=_fetch_free_model_catalog()
            if fresh['status']=='ready' or _catalog_cache is None:_catalog_cache=fresh
            else:_catalog_cache={**_catalog_cache,'status':'stale'}
            _catalog_until=now+(300 if fresh['status']=='ready' else 20)
        return _catalog_cache

def verify_api_key():
    """Authenticated metadata check only; no prompts, no completion quota used."""
    key=current_api_key()
    status='missing'; free=None
    if key:
        try:
            r=requests.get('https://openrouter.ai/api/v1/key',headers={'Authorization':'Bearer '+key},timeout=(4,8))
            if r.status_code==200 and isinstance(r.json().get('data'),dict):
                status='verified';free=r.json()['data'].get('is_free_tier')
            elif r.status_code in (401,403):status='rejected'
            elif r.status_code==429:status='rate_limited'
            else:status='unreachable'
        except (requests.RequestException,ValueError,TypeError,AttributeError):status='unreachable'
    with CONFIG_LOCK:
        if key!=current_api_key():return {'key_status':'unchecked'}
        RUNTIME['key_status']=status;RUNTIME['key_verified_at']=time.monotonic()
    return {'key_status':status,'is_free_tier':free,'inference_verified':False}

class OnlineUnavailable(RuntimeError): pass

class CloudRateLimited(OnlineUnavailable):
    def __init__(self,retry_after=2):
        super().__init__('OpenRouter rate limit; wait before retrying.')
        self.retry_after=retry_after

_cloud_cooldown=0.0



def json_object(text):
    if not isinstance(text,str) or not text.strip():raise ValueError('LLM returned an empty response.')
    x=text.strip()
    x=re.sub(r'^```(?:json)?\s*|\s*```$', '',x,flags=re.I).strip()
    try:return json.loads(x)
    except json.JSONDecodeError:
        a=x.find('{');b=x.rfind('}')
        if a<0 or b<=a:raise ValueError('The model did not return a JSON object.')
        return json.loads(x[a:b+1])


class OpenRouterClient:
    def __init__(self,key:str|None=None,model:str|None=None,timeout:int=65):
        self.key=key if key is not None else current_api_key()
        self.model=model or config_status()['online_model']
        self.timeout=timeout
        self.last_model=None

    def ask(self,model,system,user,temperature=.1,num_predict=400):
        global _cloud_cooldown
        if time.monotonic()<_cloud_cooldown:raise CloudRateLimited(_cloud_cooldown-time.monotonic())
        if not self.key:raise OnlineUnavailable('OpenRouter API Key تنظیم نشده؛ آن را در Settings وارد کن.')
        # Avoid logging Authorization or request payload. Return generic, short errors.
        payload={'model':model or self.model,
                 'messages':[{'role':'system','content':system}, {'role':'user','content':user}],
                 'temperature':float(temperature), 'max_tokens':int(num_predict), 'stream':False}
        if payload['model']=='openrouter/free' or payload['model'].endswith(':free'):
            payload['provider']={'max_price':{'prompt':0,'completion':0,'request':0}}
        try:
            from .v10.cancellation import cancellable_post
            r=cancellable_post('https://openrouter.ai/api/v1/chat/completions',json=payload,
                headers={'Authorization':'Bearer '+self.key, 'Content-Type':'application/json',
                         'HTTP-Referer':'http://127.0.0.1:'+os.getenv('VERITY_PORT','7890'), 'X-Title':'Truth Guardian Verity'},
                timeout=self.timeout)
            if r.status_code in (401,403):
                with CONFIG_LOCK:
                    if self.key==current_api_key():RUNTIME['key_status']='rejected';RUNTIME['key_verified_at']=time.monotonic()
                raise OnlineUnavailable('OpenRouter: API Key نامعتبر است یا دسترسی محدود شده.')
            if r.status_code==402:raise OnlineUnavailable('OpenRouter: اعتبار حساب کافی نیست یا مدل نیازمند اعتبار است.')
            if r.status_code==429:
                try:delay=max(1,float(r.headers.get('Retry-After','5')))
                except ValueError:delay=5
                _cloud_cooldown=time.monotonic()+delay
                raise CloudRateLimited(delay)
            r.raise_for_status()
            obj=r.json()
            self.last_model=obj.get('model') if isinstance(obj.get('model'),str) else None
            with CONFIG_LOCK:
                if self.key==current_api_key():RUNTIME['key_status']='verified';RUNTIME['key_verified_at']=time.monotonic()
            msg=obj['choices'][0]['message']['content']
            if isinstance(msg,list):msg=''.join(str(p.get('text','')) for p in msg if isinstance(p,dict))
            parsed=json_object(msg)
            if not isinstance(parsed,dict):raise ValueError('A JSON object was expected.')
            return parsed
        except OnlineUnavailable:raise
        except (requests.RequestException,KeyError,IndexError,TypeError,ValueError) as exc:
            # Do not leak potentially sensitive exception bodies/headers.
            if isinstance(exc,(ValueError,KeyError,IndexError,TypeError)):
                raise ValueError('OpenRouter returned invalid structured output.') from exc
            raise OnlineUnavailable('OpenRouter connection failed. Check network, API key and model.') from exc


class ChatRouter:
    def __init__(self,provider='auto',online_model=None,local_model=None,timeout=72):
        self.provider=provider if provider in ('auto','ollama','openrouter') else 'auto'
        self.online_model=online_model or config_status()['online_model']
        self.local_model=local_model or 'llama3.2:latest'
        # Local inference on small machines can be slow. Auto+cloud uses a short local
        # deadline; without a configured cloud key, don't kill a valid slow response
        # at the old 72-second limit. These are per-request read timeouts.
        online_ready = bool(current_api_key())
        local_timeout = 25 if self.provider == 'auto' and online_ready else max(150, timeout)
        self.local=OllamaClient(timeout=local_timeout)
        self.remote=OpenRouterClient(model=self.online_model,timeout=timeout)
        self._fallback=False
        self._lock=threading.Lock()
        self.actual_provider='unknown'
        self.fallback_reason=''
        self._local_available = None

    def models(self):
        if self.provider=='openrouter':
            if not self.remote.key:raise OllamaUnavailable('برای مدل آنلاین کلید OpenRouter لازم است.')
            self.actual_provider='openrouter'
            return [self.local_model]
        try:
            result=self.local.models()
            if not result:raise OllamaUnavailable('No models installed')
            self._local_available=True
            self.actual_provider='ollama'
            return result
        except OllamaUnavailable:
            self._local_available=False
            if self.provider=='auto' and self.remote.key:
                self._fallback=True
                self.actual_provider='openrouter'
                self.fallback_reason='Ollama unavailable; switched to OpenRouter.'
                return [self.local_model]
            raise

    def ask(self,model,system,user,temperature=.1,num_predict=400):
        if self.provider=='openrouter' or self._fallback:
            self.actual_provider='openrouter'
            return self.remote.ask(self.online_model,system,user,temperature,num_predict)
        try:
            output=self.local.ask(model,system,user,temperature,num_predict)
            self.actual_provider='ollama'
            return output
        except OllamaUnavailable as exc:
            if self.provider!='auto':
                raise
            if not self.remote.key:
                raise OllamaUnavailable(
                    'Ollama به‌موقع پاسخ نداد. برای حالت لوکال، یک ادعای کوتاه آزمایش کن، '
                    'برنامه‌های سنگین را ببند یا از مدل سبک‌تر استفاده کن. '
                    'برای fallback آنلاین، کلید OpenRouter را در تنظیمات وارد کن.'
                ) from exc
            with self._lock:
                self._fallback=True
                self.actual_provider='openrouter'
                self.fallback_reason='Ollama request failed; switched to OpenRouter.'
            return self.remote.ask(self.online_model,system,user,temperature,num_predict)
