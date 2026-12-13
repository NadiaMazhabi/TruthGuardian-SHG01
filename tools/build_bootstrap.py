"""Build the source archive + private runtime + locked wheels as a Windows PE with appended ZIP."""
import argparse,base64,hashlib,os,subprocess,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser()
 for name in ('source','runtime','wheels','out'):ap.add_argument('--'+name,required=True,type=Path)
 ap.add_argument('--qwen-pack',type=Path)
 args=ap.parse_args()
 expected='K+rP9aUrM+CRnqbAbMzd3Z4kXvVfaemsvbb+LKi3gxtJ1FFUON0rPauNntdy8Q3qg5vv3G0Nv4CRAdPrahEdKQ=='
 assert base64.b64encode(hashlib.sha512(args.runtime.read_bytes()).digest()).decode()==expected
 env={**os.environ,'CGO_ENABLED':'0','GO111MODULE':'off'}
 go=os.environ.get('GO','go');src=ROOT/'installer/bootstrap';out=args.out.resolve()
 subprocess.run([go,'test','.'],cwd=src,env=env,check=True)
 subprocess.run([go,'build','-trimpath','-ldflags=-s -w','-o',str(out),'.'],cwd=src,env={**env,'GOOS':'windows','GOARCH':'amd64'},check=True)
 with zipfile.ZipFile(out,'a',zipfile.ZIP_DEFLATED,compresslevel=3) as z,zipfile.ZipFile(args.source) as source,zipfile.ZipFile(args.runtime) as runtime:
  for n in source.namelist():z.writestr(n.partition('/')[2],source.read(n))
  for n in runtime.namelist():
   if n.startswith('tools/') and not n.endswith('/'):z.writestr('python-runtime/'+n[6:],runtime.read(n))
  lock=(ROOT/'installer/windows-core.lock').read_text()
  for p in sorted(args.wheels.glob('*.whl')):
   assert hashlib.sha256(p.read_bytes()).hexdigest() in lock
   z.write(p,'offline-wheels/'+p.name,compress_type=zipfile.ZIP_STORED)
  if args.qwen_pack:
   for p in args.qwen_pack.glob('runtime/*'):
    if p.is_file() and p.suffix.lower() not in ('.zip','.part'):z.write(p,p.relative_to(args.qwen_pack).as_posix(),compress_type=zipfile.ZIP_STORED)
if __name__=='__main__':main()
