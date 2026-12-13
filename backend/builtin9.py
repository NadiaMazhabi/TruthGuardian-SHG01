"""Optional, user-installed local GGUF LLM via llama.cpp server.
No Ollama or OpenRouter needed after initial user-initiated download.
We do NOT claim the model weights are in the small source ZIP.
"""
from __future__ import annotations
import atexit, json, os, re, socket, subprocess, sys, threading, time, requests
from pathlib import Path
from .providers import json_object
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models'/'Qwen3.5-0.8B-Q4_K_M.gguf'
RUNTIME=ROOT/'runtime'
BIN=RUNTIME/('llama-server.exe' if os.name=='nt' else 'llama-server')
PORT=8099
_lock=threading.Lock()
_proc=None
class BuiltinUnavailable(RuntimeError): pass

def installed():
    try:
        if BIN.stat().st_size<4096 or MODEL.stat().st_size<500000000:return False
        with MODEL.open('rb') as f:
            if f.read(4)!=b'GGUF':return False
        with BIN.open('rb') as f:
            header=f.read(4)
        if os.name=='nt':return header[:2]==b'MZ'
        if sys.platform=='darwin':
            return header.hex() in {'cffaedfe','feedfacf','cafebabe','cafebabf'} and os.access(BIN,os.X_OK)
        return header==b'\x7fELF' and os.access(BIN,os.X_OK)
    except OSError:return False

def ensure_server():
    global _proc, PORT
    if not installed():raise BuiltinUnavailable('Qwen model pack not installed. Run INSTALL_BUILTIN_QWEN.bat once while connected to the internet.')
    with _lock:
        try:
            response=requests.get(f'http://127.0.0.1:{PORT}/health',timeout=.6)
            if _proc is not None and _proc.poll() is None and response.status_code==200:return
        except requests.RequestException:pass
        if _proc is None or _proc.poll() is not None:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                PORT=sock.getsockname()[1]
            _proc=subprocess.Popen([str(BIN),'-m',str(MODEL),'--host','127.0.0.1','--port',str(PORT),'-c','3072','-ngl','0','--parallel','1','-t','4','-tb','4'],
                         cwd=str(RUNTIME),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(300):
        time.sleep(.4)
        try:
            r=requests.get(f'http://127.0.0.1:{PORT}/health',timeout=.8)
            if _proc.poll() is None and r.status_code==200:return
        except requests.RequestException:pass
        if _proc and _proc.poll() is not None:break
    raise BuiltinUnavailable('Bundled Qwen engine could not start; check RAM and runtime files.')

@atexit.register
def stop_server():
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()

class BuiltinClient:
    def models(self):return ['qwen3.5-0.8b:included'] if installed() else []
    def ask(self,model,system,user,temperature=.1,num_predict=400):
        ensure_server()
        payload={'model':MODEL.name,'messages':[{'role':'system','content':system},{'role':'user','content':user}],
                 'chat_template_kwargs':{'enable_thinking':False},'temperature':float(temperature),'max_tokens':int(num_predict),'response_format':{'type':'json_object'},'stream':False}
        try:
            r=requests.post(f'http://127.0.0.1:{PORT}/v1/chat/completions',json=payload,timeout=180)
            r.raise_for_status()
            content=r.json()['choices'][0]['message']['content']
            obj=json_object(content)
            if not isinstance(obj,dict):raise ValueError('Expected JSON object')
            return obj
        except (requests.RequestException,KeyError,IndexError,ValueError) as ex:
            raise BuiltinUnavailable('Bundled Qwen did not return valid structured output') from ex
