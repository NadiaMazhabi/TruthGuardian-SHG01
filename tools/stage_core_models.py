"""Copy only the small supervised assets into the offline core bundle."""
from pathlib import Path
import shutil,sys
root=Path(__file__).resolve().parents[1]; dest=root/'build'/'core_models'
if dest.exists():shutil.rmtree(dest)
for p in (root/'models').rglob('*'):
    if p.is_file() and p.suffix.lower() in ('.npz','.json') and not {'nli_model','multilingual_encoder'}&set(p.relative_to(root/'models').parts):
        rel=p.relative_to(root/'models');out=dest/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out)
assert (dest/'truthnet_v1011.npz').is_file() and (dest/'truthnet_consensus.npz').is_file()
print(dest)
