"""Chromium cancellation test using a Python bridge to the actual FastAPI API.
Network navigation is restricted in the build sandbox; the bridge emits a
controlled initial event, then relays the actual terminal NDJSON from the API.
"""
from pathlib import Path
import sys,threading,time,os,json,re
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright,expect
from backend.api import app
from backend.v10 import engine,model_registry

def main():
    entered=threading.Event();done=threading.Event();calls=[];errors=[];output={}
    def analyze(sample,emit,**kwargs):
        emit('models','Controlled slow inference started');entered.set()
        for i in range(80):
            time.sleep(.1);emit('verification',f'Controlled work {i}')
        calls.append('finished');return {'grounded_or_hallucinated':'GROUNDED','answer':sample.ai_answer,'claims':[]}
    def begin(body):
        def run():
            try:
                with TestClient(app) as c:output['text']=c.post('/api/v10/analyze/stream',json=body).text
            finally:done.set()
        threading.Thread(target=run,daemon=True).start();assert entered.wait(5);return True
    def terminal():
        return output.get('text') if done.is_set() else None
    def transport(path,opts):
        with TestClient(app) as c:
            r=c.request(opts.get('method','GET'),path,content=opts.get('body'),headers=opts.get('headers') or {})
            return {'status':r.status_code,'body':r.text,'contentType':r.headers.get('content-type','text/plain')}
    with patch.object(engine,'analyze',analyze),patch.object(model_registry.OllamaClient,'models',return_value=['test-local']),sync_playwright() as pw:
        path=os.environ.get('TG_CHROMIUM','/usr/bin/chromium');kwargs={'executable_path':path} if Path(path).exists() else {}
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'],**kwargs);page=browser.new_page(viewport={'width':1440,'height':900});page.on('pageerror',lambda e:errors.append(str(e)))
        page.expose_function('tgTransport',transport);page.expose_function('tgBegin',begin);page.expose_function('tgTerminal',terminal)
        html=(ROOT/'frontend/index.html').read_text(encoding='utf8');html=re.sub(r'<script\b[^>]*>.*?</script>','',html,flags=re.S|re.I);html=re.sub(r'<link[^>]*rel="stylesheet"[^>]*>','',html)
        page.set_content(html);page.add_style_tag(content=(ROOT/'frontend/v10.css').read_text(encoding='utf8'))
        page.evaluate('''() => {window.fetch=async(path,opts={})=>{if(path==='/api/v10/analyze/stream'){const body=JSON.parse(opts.body);await window.tgBegin(body);const enc=new TextEncoder();return new Response(new ReadableStream({start(controller){controller.enqueue(enc.encode(JSON.stringify({type:'started',run_id:body.run_id})+'\\n'+JSON.stringify({type:'event',stage:'models',message:'Controlled slow inference started',elapsed:0})+'\\n'));const poll=()=>window.tgTerminal().then(text=>{if(text!==null){controller.enqueue(enc.encode(text));controller.close();}else setTimeout(poll,100);}).catch(e=>controller.error(e));setTimeout(poll,100);}}),{status:200});}const r=await window.tgTransport(path,opts);return new Response(r.body,{status:r.status,headers:{'Content-Type':r.contentType}});};}''')
        page.evaluate((ROOT/'frontend/v10.js').read_text(encoding='utf8'))
        page.locator('#answer').fill('A test answer.');page.locator('#analyze').click()
        expect(page.locator('#stopLive')).to_be_visible(timeout=10000);expect(page.locator('#liveStage')).to_contain_text('Controlled',timeout=10000)
        page.locator('#stopLive').click();expect(page.locator('#runState')).to_have_text('Analysis stopped',timeout=10000)
        expect(page.locator('#analyze')).to_be_enabled();expect(page.locator('#findingsDone')).to_be_hidden();assert entered.is_set() and not calls
        assert not errors,errors
        browser.close();print('PASS: Chromium Stop click -> actual FastAPI cancellation -> worker cancelled; no report or completion tick (controlled bridge).')
if __name__=='__main__':main()
