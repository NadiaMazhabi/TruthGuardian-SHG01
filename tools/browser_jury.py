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
                page.locator('#fillSample').click()
                page.locator('.advanced-controls > summary').click()
                page.locator('#searchMode').select_option('supplied_only')
                page.locator('#provider').select_option('off')
                page.locator('#analyze').click()
                expect(page.locator('.hero-verdict')).to_contain_text('HALLUCINATED',timeout=45000)
                disclosure=page.locator('#modelScoreDetails')
                assert not disclosure.evaluate('(n)=>n.open')
                assert not page.locator('#resultsContent details[open]').count()
                disclosure.locator(':scope > summary').click()
                expect(disclosure.locator('.metric-track').first).to_be_visible()
                disclosure.locator(':scope > summary').click()
                page.locator('#uiLanguage').select_option('en')
                expect(page.locator('.summarygrid-main')).to_contain_text('Hallucination risk')
                assert not disclosure.evaluate('(n)=>n.open')
                expect(page.locator('.summarygrid-main')).to_contain_text('Model confidence')
                expect(page.locator('.summarygrid-main')).not_to_contain_text('Evidence coverage')
                expect(disclosure).to_contain_text('Evidence coverage')
                expect(page.locator('.highlighttext ins').first).to_be_visible()
                page.locator('#investigate').click()
                expect(page.locator('#investigate')).to_be_enabled(timeout=45000)
                expect(page.locator('.hero-verdict')).to_contain_text('HALLUCINATED')
                # With the local NLI weights, exercise the screenshot's inconclusive case.
                if os.environ.get('TG_NLI_PATH'):
                    page.locator('#answer').fill('The festival was attended by exactly 725 musicians.')
                    page.locator('#analyze').click()
                    expect(page.locator('.hero-verdict')).to_contain_text('REVIEW_REQUIRED',timeout=45000)
                    assert not page.locator('#resultsContent details[open]').count()
                    disclosure.locator(':scope > summary').click()
                    pairs=disclosure.locator('details').first
                    assert not pairs.evaluate('(n)=>n.open')
                    pairs.locator('summary').click()
                    expect(pairs.locator('.claimcard').first).to_be_visible()
                if os.environ.get('TG_FINDINGS_CAPTURE'):
                    page.set_viewport_size({'width':1280,'height':900})
                    disclosure.evaluate('(n)=>n.open=false')
                    page.locator('#resultsContent').scroll_into_view_if_needed()
                    page.locator('.summarygrid-main').screenshot(path=os.environ['TG_FINDINGS_CAPTURE'])
                assert not errors, errors
                browser.close()
            print('PASS: Linux launcher, occupied port, real HTTP, lab failure isolation, health loss/recovery, scroll both ways, Persian RTL/offline font and mobile width; real Analyze, closed Findings, disclosure controls and language switch.')
        finally:
            proc.terminate();proc.wait(timeout=12)
