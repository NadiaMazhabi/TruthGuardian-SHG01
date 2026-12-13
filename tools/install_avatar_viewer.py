"""One-time vendor installation: pins Three.js locally for an offline, rig-aware GLB viewer."""
from pathlib import Path
from urllib.request import Request,urlopen
import sys
root=Path(__file__).resolve().parents[1]
base='https://cdn.jsdelivr.net/npm/three@0.170.0/'
files={
 'build/three.core.js':'frontend/vendor/three.core.js',
 'build/three.module.js':'frontend/vendor/three.module.js',
 'examples/jsm/loaders/GLTFLoader.js':'frontend/vendor/loaders/GLTFLoader.js',
 'examples/jsm/utils/BufferGeometryUtils.js':'frontend/vendor/utils/BufferGeometryUtils.js',
}
for remote,local in files.items():
    dest=root/local;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size>1000:
        print('Already installed:',local);continue
    print('Downloading:',remote,flush=True)
    req=Request(base+remote,headers={'User-Agent':'TruthGuardianAvatarInstaller/1.0'})
    with urlopen(req,timeout=45) as resp:content=resp.read()
    if len(content)<1000:raise RuntimeError('Incomplete download: '+remote)
    dest.with_suffix(dest.suffix+'.part').write_bytes(content)
    dest.with_suffix(dest.suffix+'.part').replace(dest)
print('Local Three.js viewer is ready; reload the Truth Guardian page.')
