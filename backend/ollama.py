"""Small, testable local Ollama gateway; supports both Llama and Qwen."""
from __future__ import annotations
import json, os, re
import requests

def context_length():
    try:return max(2048,min(65536,int(os.getenv('TG_OLLAMA_CONTEXT','8192'))))
    except ValueError:return 8192

class OllamaUnavailable(RuntimeError):
    pass

class OllamaClient:
    def __init__(self, url=None, timeout=130):
        self.base=(url or os.getenv('OLLAMA_HOST') or 'http://127.0.0.1:11434').strip().rstrip('/')
        if not self.base.startswith(('http://','https://')):self.base='http://'+self.base
        self.timeout=timeout

    def models(self):
        try:
            res=requests.get(self.base+'/api/tags',timeout=4)
            res.raise_for_status()
            return [str(x['name']) for x in res.json().get('models',[]) if isinstance(x,dict) and x.get('name')]
        except (requests.RequestException,ValueError,KeyError) as exc:
            raise OllamaUnavailable('Ollama در دسترس نیست. آن را روشن کن؛ مدل جدید لازم نیست دانلود کنی.') from exc

    @staticmethod
    def _parse(text):
        if not text:
            raise ValueError('پاسخ مدل خالی است')
        text=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',str(text).strip())
        try:
            result=json.loads(text)
        except json.JSONDecodeError:
            begin=text.find('{'); end=text.rfind('}')
            if begin<0 or end<=begin:
                raise
            result=json.loads(text[begin:end+1])
        if not isinstance(result,dict):
            raise ValueError('مدل یک JSON object تولید نکرد')
        return result

    def ask(self,model,system,user,temperature=0.1,num_predict=500):
        if not model:
            raise OllamaUnavailable('یک مدل نصب‌شده را انتخاب کن')
        body={'model':model,'messages':[{'role':'system','content':system},{'role':'user','content':user}],
              'stream':False,'format':'json',
              'keep_alive':'15m',
              'options':{'temperature':temperature,'num_predict':num_predict,'num_ctx':context_length()}}
        try:
            from .v10.cancellation import cancellable_post
            resp=cancellable_post(self.base+'/api/chat',json=body,timeout=(6,self.timeout))
            resp.raise_for_status()
            return self._parse(resp.json().get('message',{}).get('content',''))
        except requests.exceptions.ReadTimeout as exc:
            raise OllamaUnavailable(
                f'مدل {model} بعد از {self.timeout} ثانیه پاسخ نداد. '
                'این حالت معمولاً از کندی پردازش محلی یا کمبود RAM/VRAM است.'
            ) from exc
        except requests.RequestException as exc:
            raise OllamaUnavailable(f'ارتباط با Ollama قطع شد: {type(exc).__name__}') from exc
        except (ValueError,TypeError) as exc:
            raise ValueError(f'فرمت JSON مدل معتبر نبود: {str(exc)[:120]}') from exc
