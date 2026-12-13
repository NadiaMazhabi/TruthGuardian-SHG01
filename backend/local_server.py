"""Bind the real loopback socket once and open only the verified application."""
import json
import os
import socket
import threading
import time
import urllib.request
import webbrowser

import uvicorn


def reserve(start, count=10):
    if not 1 <= start <= 65535:
        raise ValueError('VERITY_PORT must be between 1 and 65535')
    for port in range(start, min(start + count, 65536)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(('127.0.0.1', port))
            sock.listen(128)
            return sock
        except OSError:
            sock.close()
    raise OSError(f'All local ports {start} through {min(start+count-1,65535)} are busy. Set VERITY_PORT to another port.')


def open_when_ready(url, version):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(90):
        try:
            with opener.open(url+'api/health', timeout=1) as response:
                health = json.load(response)
            if health.get('service')=='truth-guardian' and health.get('version')==version and health.get('status')=='ready':
                webbrowser.open(url)
                return
        except (OSError,ValueError):
            pass
        time.sleep(.25)


def serve(app):
    with reserve(int(os.environ.get('VERITY_PORT','7890'))) as sock:
        port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}/'
        print('Truth Guardian '+app.version+' · '+url, flush=True)
        if os.environ.get('TG_NO_BROWSER')!='1':
            threading.Thread(target=open_when_ready,args=(url,app.version),daemon=True).start()
        uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port)).run(sockets=[sock])
