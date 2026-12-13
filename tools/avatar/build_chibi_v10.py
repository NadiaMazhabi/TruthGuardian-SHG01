"""Generate an original, fully volumetric semi-chibi scholar GLB, no external downloads.

This is an editable procedural 3D mesh with separable face/eye/arm objects for
runtime procedural animation; it does NOT yet contain a Blender armature,
viseme blendshapes, sculpted topology or hand-painted textures. It is clearly
identified as an interim mesh, not the finished Blender character-key rig.

Developer dependency: pip install trimesh (not required by end users).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, trimesh, math

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'assets'/'avatar3d'/'Verity_Chibi_V10_Procedural.glb'
scene=trimesh.Scene()

def rgba(col):
    col=col.lstrip('#');return [int(col[i:i+2],16) for i in (0,2,4)]+[255]
def add(name,mesh,color):
    mesh.visual.vertex_colors=np.tile(rgba(color),(len(mesh.vertices),1))
    scene.add_geometry(mesh,geom_name=name,node_name=name)
    return mesh

def ell(name,center,radius,color,subdiv=3,rotate=None):
    m=trimesh.creation.icosphere(subdivisions=subdiv,radius=1)
    m.vertices*=np.asarray(radius)
    if rotate is not None:
        mat=trimesh.transformations.rotation_matrix(rotate[0],rotate[1]);m.apply_transform(mat)
    m.apply_translation(center)
    return add(name,m,color)

def box(name,center,dims,color):
    mesh=trimesh.creation.box(extents=dims);mesh.apply_translation(center);return add(name,mesh,color)

def ring(name,cx,cy,cz,rx,ry,r,color,num=56):
    centerline=[(cx+rx*math.cos(2*math.pi*i/num),cy+ry*math.sin(2*math.pi*i/num),cz) for i in range(num+1)]
    return tube(name,centerline,r,color,closed=True)

def tube(name,points,radius,color,sides=9,closed=False):
    pts=[np.asarray(x,dtype=float) for x in points]
    verts=[];faces=[]
    for i,p in enumerate(pts):
        prev=pts[i-1] if i>0 else pts[i]
        nxt=pts[i+1] if i<len(pts)-1 else pts[i]
        tangent=nxt-prev
        tangent=tangent/(np.linalg.norm(tangent)+1e-9)
        ref=np.array([0.,0.,1.])
        if abs(np.dot(ref,tangent))>.96:ref=np.array([1.,0.,0.])
        right=np.cross(tangent,ref);right/=np.linalg.norm(right)+1e-9
        up=np.cross(tangent,right)
        width=radius(i/(len(pts)-1)) if callable(radius) else radius
        for j in range(sides):
            theta=2*math.pi*j/sides
            verts.append(p+width*(right*math.cos(theta)+up*math.sin(theta)))
        if i:
            base=(i-1)*sides
            for j in range(sides):
                a=base+j;b=base+(j+1)%sides;c=a+sides;d=b+sides
                faces.extend([[a,b,d],[a,d,c]])
    faces.extend([[0,j+1,j] for j in range(1,sides-1)])
    off=(len(pts)-1)*sides
    faces.extend([[off,off+j,off+j+1] for j in range(1,sides-1)])
    return add(name,trimesh.Trimesh(vertices=np.asarray(verts),faces=np.asarray(faces),process=False),color)

def loft(name,rings,color,segments=48):
    """Rings: (y,cx,cz,rx,rz), gently varying tailoring silhouette."""
    verts=[];faces=[]
    for y,cx,cz,rx,rz in rings:
        for j in range(segments):
            a=math.tau*j/segments
            verts.append([cx+rx*math.cos(a),y,cz+rz*math.sin(a)])
    for i in range(len(rings)-1):
        for j in range(segments):
            a=i*segments+j;b=i*segments+(j+1)%segments;c=a+segments;d=b+segments
            faces.extend([[a,b,d],[a,d,c]])
    faces.extend([[0,j+1,j] for j in range(1,segments-1)])
    off=(len(rings)-1)*segments
    faces.extend([[off,off+j,off+j+1] for j in range(1,segments-1)])
    return add(name,trimesh.Trimesh(vertices=np.asarray(verts),faces=np.asarray(faces),process=False),color)

def limb(name,points,rad,color,sections=16):
    verts=[];faces=[]
    for i,pt in enumerate(points):
        p=np.asarray(pt,dtype=float)
        tangent=np.asarray(points[min(len(points)-1,i+1)],float)-np.asarray(points[max(0,i-1)],float)
        tangent/=np.linalg.norm(tangent)+1e-9
        ref=np.array([0,0,1.]);u=np.cross(tangent,ref);u/=np.linalg.norm(u)+1e-9;v=np.cross(tangent,u)
        for j in range(sections):
            a=math.tau*j/sections
            verts.append(p+rad[i]*(u*math.cos(a)+v*math.sin(a)))
        if i:
            for j in range(sections):
                a=(i-1)*sections+j;b=(i-1)*sections+(j+1)%sections;c=a+sections;d=b+sections
                faces.extend([[a,b,d],[a,d,c]])
    return add(name,trimesh.Trimesh(vertices=np.asarray(verts),faces=np.asarray(faces),process=False),color)

# Tailored high-waist teal/plum academic coat, no royal/political symbolism.
loft('coat_torso',[(.10,0,0,.49,.31),(.35,0,0,.56,.34),(.67,0,0,.64,.37),(.93,0,0,.79,.40),(1.13,0,-.05,.61,.32)],'#4A6474')
loft('coat_left_panel',[(.17,-.19,.285,.28,.10),(.55,-.20,.31,.34,.10),(.87,-.21,.26,.33,.10),(1.09,-.12,.18,.19,.08)],'#3A516A')
loft('coat_right_panel',[(.17,.19,.285,.28,.10),(.55,.20,.31,.34,.10),(.87,.21,.26,.33,.10),(1.09,.12,.18,.19,.08)],'#3A516A')
loft('cream_blouse',[(.34,0,.29,.23,.085),(.81,0,.30,.24,.09),(1.17,0,.19,.18,.07)],'#F2E7D7')
for side in (-1,1):
    limb(f'arm_{"L" if side<0 else "R"}',[(side*.66,1.04,-.01),(side*.79,.76,.035),(side*.72,.42,.18)], [.26,.22,.17],'#536F80')
    ell(f'cuff_{"L" if side<0 else "R"}',(side*.72,.36,.20),(.17,.09,.18),'#D9C8BA',2)
    ell(f'hand_{"L" if side<0 else "R"}',(side*.72,.20,.22),(.12,.21,.115),'#EAC2AA',2)
    for j in range(3):
        ell(f'fingers_{"L" if side<0 else "R"}_{j}',(side*(.65+j*.06),.105,.285),(.034,.07,.035),'#EAC2AA',1)
for yy in [.36,.57,.78]:
    ell('button_'+str(yy),(0,yy,.409),(.043,.044,.03),'#D6B681',2)
# Thin collar and inner shirt folded laps
for s in (-1,1):
    tube('collar_lapel_'+str(s),[(s*.04,1.17,.27),(s*.27,.93,.39),(s*.09,.72,.42)],lambda t:.065*(1-.4*t),'#E6D7C9')
# Scarf bow small, practical scholarly style
ell('scarf_bow_left',(-.10,.98,.45),(.12,.06,.04),'#BFA1C7',2)
ell('scarf_bow_right',(.10,.98,.45),(.12,.06,.04),'#BFA1C7',2)
ell('scarf_knot',(0,.97,.47),(.055,.065,.05),'#8E6A9D',2)
# Neck and head: rounded chibi proportions, soft tapered jaw.
ell('neck',(0,1.23,.015),(.19,.31,.20),'#E4BAA2',3)
# The cheeks/head are volumetric and continuous mesh, not a 2.5D portrait.
head=trimesh.creation.icosphere(subdivisions=5,radius=1)
v=head.vertices;v[:,0]*=.71;v[:,1]*=.78;v[:,2]*=.53
# Taper jaw gracefully and widen mid-cheeks
for k,pt in enumerate(v):
    y=pt[1]/.78
    if y<0: v[k,0]*=(.89+.11*(1+y))
    if -.3<y<.3: v[k,0]*=1.04
v+=np.array([0,1.98,.11]);add('face_head',head,'#EAC4AE')
# Ears visible next to temples
for s in (-1,1):
    ell('ear_'+str(s),(s*.704,1.93,.105),(.12,.19,.085),'#E9BDA9',3)
    ell('inner_ear_'+str(s),(s*.778,1.93,.173),(.06,.104,.022),'#D79E9B',2)
# Rounded back hair cap and side locks
ell('hair_back',(0,2.065,-.16),(.775,.84,.52),'#322C41',4)
# Put face in front; because face fully enclosed, front cap can obscure. cap must be behind face in z
# Crown hair, contour across upper brow
ell('hair_crown',(0,2.57,-.03),(.73,.29,.45),'#393046',3)
for s in (-1,1):
    ell('hair_side_'+str(s),(s*.64,2.04,-.01),(.18,.60,.35),'#383046',3)
    ell('hair_side_shade_'+str(s),(s*.70,1.70,-.075),(.10,.31,.20),'#433750',2)
# Structured asymmetric swoops covering hairline, no helmet seam
ell('hair_fringe_left',(-.31,2.44,.49),(.40,.25,.19),'#3D344C',3,rotate=(.17,[0,0,1]))
ell('hair_fringe_right',(.26,2.42,.48),(.39,.20,.17),'#41374D',3,rotate=(-.14,[0,0,1]))
for i,(s,z) in enumerate([(-1,.54),(1,.56)]):
    tube('hair_lock_glint_'+str(i),[(s*.08,2.66,z-.13),(s*.30,2.62,z),(s*.42,2.46,z-.01)],.013,'#766276')
# Low bun left of rear skull
ell('hair_bun',(.46,1.82,-.42),(.30,.33,.25),'#3B3047',3)
ring('bun_curl',.48,1.85,-.646,.175,.19,.014,'#6A566A')
# Big friendly wide eyes, iris, pupils with highlights; sclera physically offset in front of face.
for s in (-1,1):
    ell('eye_white_'+str(s),(s*.285,2.015,.601),(.203,.239,.080),'#FBF8F3',3)
    ell('eye_iris_'+str(s),(s*.27,2.009,.672),(.100,.149,.048),'#617A8D',3)
    ell('pupil_'+str(s),(s*.269,2.016,.707),(.051,.107,.022),'#25263F',3)
    ell('eye_glint_'+str(s),(s*.299,2.091,.731),(.035,.047,.014),'#FFFFFF',2)
    ell('eye_glint_little_'+str(s),(s*.223,1.976,.728),(.017,.018,.008),'#E6F6F0',2)
    tube('upper_lid_'+str(s),[(s*.12,2.115,.64),(s*.23,2.237,.650),(s*.36,2.222,.633),(s*.46,2.095,.593)],.018,'#473748')
    tube('brow_'+str(s),[(s*.15,2.37,.56),(s*.29,2.408,.55),(s*.46,2.365,.51)],.027,'#4C3950')
    # Delicate makeup, not sharp uncanny lines
    ell('cheek_blush_'+str(s),(s*.46,1.797,.556),(.136,.062,.009),'#E8A9A4',2)
# Nose and friendly smile
ell('nose',(0,1.83,.649),(.061,.085,.085),'#E7B29B',2)
tube('mouth_smile',[(-.145,1.660,.585),(-.09,1.625,.608),(0,1.617,.627),(.095,1.636,.613),(.149,1.667,.586)],.017,'#985E72',10)
ell('lower_lip',(0,1.598,.595),(.092,.020,.016),'#D98E91',2)
# Gold wire glasses around both eyes; raised glasses when reading is procedural at runtime
for s in (-1,1):
    ring('glasses_ring_'+str(s),s*.288,2.015,.735,.249,.288,.018,'#D2AB78')
    tube('glasses_temple_'+str(s),[(s*.53,2.03,.735),(s*.74,2.07,.52)],.024,'#B78E64')
tube('glasses_bridge',[(-.045,2.05,.752),(0,2.08,.765),(.045,2.05,.752)],.023,'#D2AB78')
# Small readable prop, original book with bookmark, held at the side
box('book_cover',(-.72,.39,.425),(.34,.48,.065),'#5C4B83')
box('book_pages',(-.72,.39,.470),(.29,.425,.021),'#EDE5D2')
box('book_spine',(-.89,.39,.48),(.024,.46,.09),'#D1A87B')
for offset in [.27,.47]:
    tube('book_emboss_'+str(offset),[(-.81,offset,.483),(-.62,offset,.483)],.006,'#C9A87C')
# Distinct, not political or royalty iconography.

OUT.parent.mkdir(parents=True,exist_ok=True)
OUT.write_bytes(trimesh.exchange.gltf.export_glb(scene))
print('3D Mesh:',OUT,'bytes',OUT.stat().st_size,'parts',len(scene.geometry),'vertices',sum(len(g.vertices) for g in scene.geometry.values()))
