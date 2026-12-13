"""Integration check against an actual loopback server and Chromium."""
import os,sys,time,subprocess,tempfile,socket,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parents[1]
with socket.socket() as busy:
    busy.bind(('127.0.0.1',0))
    port=busy.getsockname()[1]
    with tempfile.TemporaryFile(mode='w+') as log:
        proc=subprocess.Popen(['bash','start_linux.sh'],cwd=root,stdout=log,stderr=log,env={**os.environ,'VERITY_VENV':sys.prefix,'VERITY_PORT':str(port),'TG_NO_BROWSER':'1'})
        url=f'http://127.0.0.1:{port+1}'
        try:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(120):
                try:
                    with opener.open(url+'/api/health',timeout=.4) as resp: assert resp.status==200
                    break
                except OSError:time.sleep(.25)
            else:raise RuntimeError('Linux launcher did not serve health on the fallback port')
            with sync_playwright() as pw:
                browser=pw.chromium.launch(executable_path=os.getenv('TG_CHROMIUM'),args=['--no-sandbox','--disable-gpu'])
                page=browser.new_page(viewport={'width':1360,'height':800},reduced_motion='reduce')
                errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.route('**/api/lab',lambda r:r.fulfill(status=200,body='{'))
                page.goto(url);expect(page.locator('#serviceState')).to_contain_text('ready')
                expect(page.locator('#metrics')).to_contain_text('unavailable')
                page.locator('[data-target=results]').click()
                expect(page.locator('.nav[aria-current=location]')).to_have_attribute('data-target','results')
                page.evaluate("window.scrollTo(0,document.documentElement.scrollHeight)")
                expect(page.locator('.nav[aria-current=location]')).to_have_attribute('data-target','lab')
                page.evaluate("window.scrollTo(0,0)")
                expect(page.locator('.nav[aria-current=location]')).to_have_attribute('data-target','investigation')
                page.route('**/api/health',lambda r:r.abort());page.reload()
                expect(page.locator('#retryService')).to_be_visible()
                page.unroute('**/api/health');page.locator('#retryService').click()
                expect(page.locator('#serviceState')).to_contain_text('ready')
                page.locator('#uiLanguage').select_option('fa')
                assert page.locator('html').get_attribute('dir')=='rtl'
                assert page.evaluate("document.fonts.load('16px Vazirmatn','پژوهش').then(x=>x.length)")>0
                page.set_viewport_size({'width':390,'height':844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
                assert not errors, errors
                browser.close()
            print('PASS: Linux launcher, occupied port, real HTTP, lab failure isolation, health loss/recovery, scroll both ways, Persian RTL/offline font and mobile width.')
        finally:
            proc.terminate();proc.wait(timeout=12)
