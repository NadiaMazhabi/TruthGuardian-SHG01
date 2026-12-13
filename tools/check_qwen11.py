"""Smoke test of the actual local llama.cpp server and GGUF structured generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import builtin9
if len(sys.argv)==3:
    builtin9.MODEL=Path(sys.argv[1]).resolve();builtin9.RUNTIME=Path(sys.argv[2]).resolve()
    builtin9.BIN=builtin9.RUNTIME/('llama-server.exe' if sys.platform=='win32' else 'llama-server')
assert builtin9.installed()
print(builtin9.BuiltinClient().ask('builtin','Return a JSON object.','Return {"ready":true}.',temperature=0,num_predict=32))
