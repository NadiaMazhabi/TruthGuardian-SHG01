"""Blender-only script: export rigged scholar to the local app's GLB slot.
Usage: blender -b MyScholar.blend --python tools/export_blender_avatar.py
The .blend source is never overwritten. No online Blender add-ons required.
"""
from pathlib import Path
import bpy
APP=Path(__file__).resolve().parents[1]
OUT=APP/'assets'/'avatar3d'/'BLENDER_CHIBI.glb'
OUT.parent.mkdir(parents=True,exist_ok=True)
# Export all visible meshes and armatures; shape keys and animation actions are included.
if not any(o.type=='MESH' for o in bpy.data.objects):
    raise RuntimeError('No mesh in Blender file; nothing to export.')
bpy.ops.export_scene.gltf(filepath=str(OUT),export_format='GLB',
    use_visible=True,export_apply=False,export_animations=True,
    export_morph=True,export_skins=True,export_cameras=False,
    export_lights=False,export_extras=True)
assert OUT.stat().st_size>1024,'GLB export is unusually small.'
print('Exported Blender chibi avatar to:',OUT)
print('Rig actions should be named Idle, Thinking, Searching, Reading, Speaking, Skeptical, Dizzy for automatic switching.')
