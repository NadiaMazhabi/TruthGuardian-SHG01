"""Interactive, opt-in Windows setup. Never install optional components silently.
Sizes are planning estimates, not measured downloads; check on disk separately.
No API keys are printed or stored by this tool.
"""
from pathlib import Path
import sys, os, subprocess, importlib.util, shutil, getpass, json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.providers import read_env_file, config_status
from backend.builtin9 import installed as qwen_installed

def has(*names):
    try:return all(importlib.util.find_spec(x) is not None for x in names)
    except (ModuleNotFoundError,ImportError,ValueError):return False
def bytes_on_disk(path):
    try:return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.is_dir() else path.stat().st_size
    except OSError:return 0
def model_files(folder,config):
    p=Path(os.environ.get({'nli_model':'TG_NLI_PATH','multilingual_encoder':'TG_EMBEDDING_PATH'}[folder]) or ROOT/'models'/folder).expanduser().resolve()
    return (p/config).exists() and any(x.stat().st_size>1000000 for x in p.rglob('*') if x.is_file() and x.suffix in ('.safetensors','.bin'))
def probe():
    from backend.ollama import OllamaClient
    try:names=OllamaClient(timeout=3).models();ollama='READY: '+', '.join(names) if names else 'NO MODELS: Ollama reachable'
    except Exception:ollama='NOT REACHABLE (optional; install/start Ollama separately)'
    common=has('torch','transformers','sentencepiece','sentence_transformers','google.protobuf','safetensors')
    nli=model_files('nli_model','config.json');emb=model_files('multilingual_encoder','modules.json')
    viewer=all((ROOT/'frontend/vendor'/x).is_file() for x in ['three.core.js','three.module.js','loaders/GLTFLoader.js','utils/BufferGeometryUtils.js'])
    neural=all((ROOT/'models'/x).is_file() for x in ['truthnet_v1011.npz','truthnet_aggregate.npz'])
    classical=all((ROOT/'models'/x).is_file() for x in ['v10_ragtruth_response_portable.npz','v10_span_screen_portable.npz','v10_error_types_portable.npz','v108_context_boost.npz','v10_response_meta.npz'])
    return {'core':has('fastapi','uvicorn','numpy','sklearn','ddgs','langdetect'), 'neural':neural,'classical':classical,'common':common,'nli':nli,'embedding':emb,'qwen':qwen_installed(),'ollama':ollama,'cloud':config_status()['online_ready'],'viewer':viewer,'research':has('notebook','ipykernel','torch','pandas','matplotlib','nbformat')}
def show(s):
    def row(name,ok,detail):print(f" {'[x]' if ok else '[ ]'} {name:<27} {detail}")
    print('\n'+'='*72+'\n TRUTH GUARDIAN 11.0 | INSTALLATION CHECKLIST\n'+'='*72)
    row('Python / core libraries',s['core'],sys.version.split()[0]+' | required; handled by launcher')
    row('TruthNet trained weights',s['neural'],'included; no new download or training')
    row('Classical ML judges',s['classical'],'included; no new download or training')
    row('Semantic AI libraries',s['common'],'optional; ~0.3-2.5 GB download (CPU / platform dependent)')
    row('NLI model files (not inference)',s['nli'] and s['common'],f"~1.1 GB weights; local {bytes_on_disk(Path(os.environ.get('TG_NLI_PATH') or ROOT/'models/nli_model').expanduser())/1e6:.0f} MB; 1 = install")
    row('Embedding files (not inference)',s['embedding'] and s['common'],f"~0.5 GB weights; local {bytes_on_disk(Path(os.environ.get('TG_EMBEDDING_PATH') or ROOT/'models/multilingual_encoder').expanduser())/1e6:.0f} MB; 2 = install")
    row('Built-in Qwen + runtime',s['qwen'],'~0.55-0.8 GB download; 3 = install')
    print(' [i] Ollama                     '+s['ollama'])
    row('OpenRouter API key configured',s['cloud'],'no model download; 4 = configure key for this run')
    row('Blender GLB viewer',s['viewer'],'~2 MB; 5 = install (avatar file itself separate)')
    row('Research / Jupyter',s['research'],'~0.1-2.5 GB depending on installed packages; 6 = install')
    print(' [i] Web research               network required; no account for Wikipedia/DDGS')
    print(' R = repair semantic models/dependencies')
    print(' [i] NLI/embedding ticks are file/dependency checks, not inference verification.')
    print(' [i] Sizes are estimates; package/cache/disk requirements vary. Free disk: %.1f GB'%(shutil.disk_usage(ROOT).free/1e9))
    print(' 7 = run AI inference diagnostics | 8 = both semantic models | 9 = INSTALL ALL MISSING | 0 = launch | Q = quit')
def run(args):return subprocess.call([sys.executable,*args],cwd=ROOT)==0
def install(choice,s):
    if choice in ('1','2','8'):
        if not s['common'] and not run(['-m','pip','install','--prefer-binary','-r','requirements_multilingual_optional.txt']):return False
        return run(['tools/install_optional_models.py',{'1':'--nli','2':'--embedding','8':'--all'}[choice]])
    if choice=='3':return run(['-m','tools.install_qwen_pack'])
    if choice=='5':return run(['tools/install_avatar_viewer.py'])
    if choice=='6':return run(['-m','pip','install','--prefer-binary','-r','requirements_research.txt'])
    if choice=='7':return run(['tools/check_ai_runtime.py'])
    return False
def install_all():
    results=[]
    for choice,key in [('1','nli'),('2','embedding'),('3','qwen'),('5','viewer'),('6','research')]:
        s=probe();ready=s[key] and (s['common'] if key in ('nli','embedding') else True)
        if ready:results.append((key,'files present; skipped'));continue
        print('Installing missing '+key+' ...',flush=True)
        try:ok=install(choice,s)
        except Exception as exc:ok=False;print(type(exc).__name__,flush=True)
        results.append((key,'installer completed' if ok else 'FAILED; see installer output'))
    print('INSTALL ALL SUMMARY')
    for label,result in results:print(' '+label+': '+result)
    ok=run(['tools/check_ai_runtime.py','--strict'])
    print('Semantic inference verified.' if ok else 'Semantic inference incomplete. See diagnostics; R repairs dependencies/models.')
    print('OpenRouter requires your own optional key (4); Ollama installation/model selection is external.')
    return all('FAILED' not in result for _,result in results) and ok

def main():
    read_env_file(ROOT)
    while True:
        state=probe();show(state)
        if not sys.stdin.isatty() or '--skip-menu' in sys.argv:choice='0'
        else:
            try:choice=input('\nSelect item (or Enter to launch): ').strip().lower() or '0'
            except EOFError:choice='0'
        if choice=='q':return 0
        if choice=='0':return subprocess.call([sys.executable,'-u','-m','backend.api'],cwd=ROOT)
        if choice=='4':
            value=getpass.getpass('OpenRouter API key (hidden; Enter leaves unchanged): ').strip()
            if value:os.environ['OPENROUTER_API_KEY']=value
            print('Key configured for this process only; validity checked on actual request.')
        elif choice=='9':
            install_all()
        elif choice=='r':
            print('Repair semantic models and libraries (uses Hugging Face cache where available).')
            if run(['-m','pip','install','--prefer-binary','-r','requirements_multilingual_optional.txt']):run(['tools/install_optional_models.py','--all'])
            run(['tools/check_ai_runtime.py','--strict'])
        elif choice in ('1','2','3','5','6','7','8'):
            # Explicit numbered choice is opt-in. Avoid unnecessary downloads.
            if choice=='1' and state['nli'] and state['common'] or choice=='2' and state['embedding'] and state['common'] or choice=='3' and state['qwen'] or choice=='5' and state['viewer'] or choice=='6' and state['research'] or choice=='8' and state['nli'] and state['embedding'] and state['common']:
                print('Files/dependencies already present. Choose 7 for inference diagnostics.');continue
            print('Starting selected setup. Existing files are retained where installers support it.',flush=True)
            if not install(choice,state):print('Setup failed; see output. You can retry or launch with existing features.')
        else:print('Unknown menu item.')
if __name__=='__main__':raise SystemExit(main())
