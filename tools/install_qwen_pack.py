"""Install an optional local Qwen3.5 GGUF and official llama.cpp Windows CPU engine.

No Ollama, no API key and no third-party Python package required. Downloads occur
only when the user explicitly launches INSTALL_BUILTIN_QWEN.bat.

Safeguards: size/magic checks for GGUF, GitHub release asset size/digest checks,
ZIP integrity and content checks, retries, and no unsafe extraction paths.
"""
from pathlib import Path
import hashlib
import http.client
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models' / 'Qwen3.5-0.8B-Q4_K_M.gguf'
RUNTIME = ROOT / 'runtime'
SERVER = RUNTIME / 'llama-server.exe'
ARCHIVE = RUNTIME / 'llama-windows-cpu.zip'
MODEL_URL = 'https://huggingface.co/axteam/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf'
RELEASES_API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=25'
USER_AGENT = 'TruthGuardian-V10.1-Qwen-Installer/2.0'
MIN_MODEL_BYTES = 500_000_000  # this exact GGUF is published at about 542 MB
MODEL_SHA256 = 'b4e71cb32694733ba40c69e595a0524dfbc2cabe3c28fb7fef99eed4cf8730bf'  # official HF file listing
MIN_ENGINE_BYTES = 500_000
MAX_UNPACKED_BYTES = 2_000_000_000
RETRIES = 3


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_ok(path=MODEL):
    try:
        if path.stat().st_size < MIN_MODEL_BYTES:
            return False
        with path.open('rb') as f:
            if f.read(4) != b'GGUF':
                return False
        return file_sha256(path).lower() == MODEL_SHA256.lower()
    except OSError:
        return False


def engine_ok(path=SERVER):
    try:
        if path.stat().st_size < 4096:
            return False
        with path.open('rb') as f:
            if f.read(2) != b'MZ':return False
            f.seek(60);offset=int.from_bytes(f.read(4),'little');f.seek(offset)
            return f.read(6)==b'PE\x00\x00\x64\x86'
    except OSError:
        return False


def zip_ok(path, expected_size=None, expected_sha256=None):
    try:
        if not path.is_file() or path.stat().st_size < MIN_ENGINE_BYTES:
            return False, 'ZIP is missing or suspiciously small'
        if expected_size and path.stat().st_size != expected_size:
            return False, f'ZIP size mismatch (received {path.stat().st_size:,}, expected {expected_size:,})'
        if expected_sha256:
            if file_sha256(path).lower() != expected_sha256.lower():
                return False, 'ZIP SHA256 checksum mismatch'
        with zipfile.ZipFile(path) as z:
            names = {Path(i.filename).name.lower() for i in z.infolist() if not i.is_dir()}
            if 'llama-server.exe' not in names:
                return False, 'ZIP does not contain llama-server.exe'
            total_size = sum(i.file_size for i in z.infolist())
            if total_size > MAX_UNPACKED_BYTES:
                return False, 'ZIP uncompressed size is unexpectedly large'
            for i in z.infolist():
                if i.file_size > MAX_UNPACKED_BYTES:
                    return False, 'ZIP has an oversized entry'
            damaged = z.testzip()
            if damaged is not None:
                return False, f'ZIP CRC error in {damaged}'
        return True, ''
    except (OSError, EOFError, zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError) as ex:
        return False, f'Invalid ZIP ({type(ex).__name__}: {ex})'


def request(url, *, accept=None):
    headers = {'User-Agent': USER_AGENT, 'Accept-Encoding': 'identity'}
    if accept:
        headers['Accept'] = accept
    return urllib.request.Request(url, headers=headers)


def fetch_json(url):
    with urllib.request.urlopen(request(url, accept='application/vnd.github+json'), timeout=50) as r:
        data = r.read(8_000_000)
        return json.loads(data)


def get_cpu_asset():
    releases = fetch_json(RELEASES_API)
    for release in releases:
        if release.get('draft'):
            continue
        for item in release.get('assets', []):
            filename = str(item.get('name', '')).lower()
            if filename.endswith('bin-win-cpu-x64.zip'):
                url = str(item.get('browser_download_url', ''))
                if not url.startswith('https://github.com/ggml-org/llama.cpp/releases/download/'):
                    continue
                raw_digest = str(item.get('digest') or '')
                sha = raw_digest.split(':', 1)[1] if raw_digest.startswith('sha256:') else None
                expected_size = item.get('size')
                print(f'Selected official llama.cpp release asset: {filename}')
                return url, (expected_size if isinstance(expected_size, int) else None), sha
    raise RuntimeError('Official Windows x64 CPU llama.cpp ZIP not found among recent releases')


def download_checked(url, destination, *, kind, expected_size=None, expected_sha256=None):
    """Resume .part files across attempts and restarts, then check size/hash/CRC."""
    import re
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial=destination.with_name(destination.name+'.part')
    metadata=partial.with_name(partial.name+'.url')
    identity=json.dumps({'url':url,'size':expected_size,'sha256':expected_sha256})
    if not metadata.exists() or metadata.read_text(encoding='utf8')!=identity:
        partial.unlink(missing_ok=True);metadata.write_text(identity,encoding='utf8')
    def verify():
        if kind=='Qwen GGUF':return model_ok(partial)
        return zip_ok(partial,expected_size,expected_sha256)[0]
    last_error=None
    for attempt in range(1,RETRIES+1):
        offset=partial.stat().st_size if partial.exists() else 0
        try:
            if offset and verify():partial.replace(destination);metadata.unlink(missing_ok=True);return
            req=request(url)
            if offset:req.add_header('Range',f'bytes={offset}-')
            print(f'Downloading {kind}: attempt {attempt}/{RETRIES}, resuming from {offset:,} bytes',flush=True)
            with urllib.request.urlopen(req,timeout=120) as response:
                ct=response.headers.get('Content-Type','').lower()
                if 'text/html' in ct or 'application/json' in ct:raise ValueError('Unexpected response content type')
                status=response.getcode(); range_header=response.headers.get('Content-Range','')
                if status==206:
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)',range_header)
                    if not m or int(m.group(1))!=offset:raise ValueError('Invalid Content-Range')
                    total=int(m.group(3)) if m.group(3)!='*' else expected_size
                elif status==200:offset=0;total=expected_size or int(response.headers.get('Content-Length') or 0)
                else:raise ValueError(f'Unexpected HTTP status {status}')
                if expected_size and total and expected_size!=total:raise ValueError('Asset size changed')
                count=offset
                with partial.open('ab' if offset else 'wb') as out:
                    while True:
                        chunk=response.read(256*1024)
                        if not chunk:break
                        out.write(chunk);count+=len(chunk)
                        print(f'\r{count:,} bytes'+(f' / {total:,} ({count/total:.1%})' if total else ''),end='',flush=True)
                print()
            if total and count!=total:raise IOError(f'Incomplete transfer: {count:,}/{total:,}; partial kept')
            if not verify():
                partial.unlink(missing_ok=True)
                raise ValueError('Completed file failed integrity validation; restarting next attempt')
            partial.replace(destination);metadata.unlink(missing_ok=True);return
        except (OSError,ValueError,urllib.error.URLError,http.client.HTTPException,EOFError,zipfile.BadZipFile) as exc:
            last_error=exc
            if isinstance(exc,urllib.error.HTTPError) and exc.code==416:partial.unlink(missing_ok=True)
            print(f'Attempt {attempt} failed: {type(exc).__name__}: {exc}. Partial data retained if valid.',flush=True)
            if attempt<RETRIES:time.sleep(2*attempt)
    raise RuntimeError(f'Could not complete {kind}: {last_error}. Run installer again to resume the partial file.')


def extract_cpu_engine(path=ARCHIVE):
    ok, reason = zip_ok(path)
    if not ok:
        raise RuntimeError(reason)
    # Extract into a staging area first; never partially overwrite a working runtime.
    staging = RUNTIME / '_llama_install_staging'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    extracted = []
    try:
        with zipfile.ZipFile(path) as z:
            for entry in z.infolist():
                if entry.is_dir():
                    continue
                basename = Path(entry.filename).name
                if not basename.lower().endswith(('.exe', '.dll')):
                    continue
                target = staging / basename
                with z.open(entry) as inp, target.open('wb') as out:
                    shutil.copyfileobj(inp, out, length=1024 * 1024)
                extracted.append(target)
        if not engine_ok(staging / 'llama-server.exe'):
            raise RuntimeError('Extracted llama-server.exe is missing or is not a valid Windows executable')
        for target in extracted:
            target.replace(RUNTIME / target.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main():
    if sys.platform != 'win32':
        print('This installer is for Windows x64.'); return 1
    print('Optional local Qwen + official llama.cpp CPU runtime setup (no Ollama/API key).')
    print('Internet is needed for any missing downloads; existing valid model will be reused.')
    if model_ok():
        print(f'Qwen model already present; file size, GGUF header and SHA256 are valid: {MODEL.name}')
    else:
        if MODEL.exists():
            print('Existing Qwen file is incomplete or failed checksum validation; replacing it.')
        download_checked(MODEL_URL, MODEL, kind='Qwen GGUF')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if engine_ok():
        print('Existing llama-server.exe is present and has a valid executable header.')
    else:
        if ARCHIVE.exists():
            valid, reason = zip_ok(ARCHIVE)
            if valid:
                print('Using pre-downloaded official CPU ZIP:', ARCHIVE)
            else:
                print('Existing ZIP is corrupt or incomplete:', reason)
                ARCHIVE.unlink(missing_ok=True)
        if not ARCHIVE.exists():
            url, expected_size, sha256 = get_cpu_asset()
            download_checked(url, ARCHIVE, kind='llama.cpp CPU ZIP',
                             expected_size=expected_size, expected_sha256=sha256)
        extract_cpu_engine(ARCHIVE)
        ARCHIVE.unlink(missing_ok=True)
    if not model_ok() or not engine_ok():
        raise RuntimeError('Verification failed: model or runtime is missing/invalid')
    print('Installation files ready: Qwen GGUF + llama-server.exe (no Ollama needed).')
    print('Next: launch START_WINDOWS.bat, then select the built-in Qwen provider.')
    print('Note: inference was not executed by this installer; test on your Windows PC.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('INSTALL FAILED:', type(exc).__name__, str(exc))
        print('If GitHub downloads are blocked, manually save the official Windows x64 CPU')
        print(f'release ZIP from https://github.com/ggml-org/llama.cpp/releases into: {ARCHIVE}')
        print('Keep the filename llama-windows-cpu.zip and run INSTALL_BUILTIN_QWEN.bat again.')
        sys.exit(1)
