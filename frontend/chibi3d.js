/* Truth Guardian V10 original volumetric semi-chibi scholar (WebGL2, GLB, offline).
 * Separate meshes support eye movement, blink, glasses, speaking and hand gesture.
 * Not a Blender skeleton/viseme rig. WebGL2 fallback: static SVG remains visible.
 */
(()=>{'use strict';
const vertex=`#version 300 es
precision highp float;
in vec3 aPosition;in vec4 aColor;
uniform mat4 uProjection,uView,uModel;
uniform float uBlink,uSpeak,uLookX,uLookY,uWave,uReading;
uniform int uGroup;
out vec4 vColor;out vec3 vPos;
void main(){vec3 p=aPosition;
 if(uGroup==1 || uGroup==2){p.y=2.015+(p.y-2.015)*(1.0-0.93*uBlink);}
 if(uGroup==2){p.x+=uLookX*0.038;p.y+=uLookY*0.025;}
 if(uGroup==3){p.y=1.646+(p.y-1.646)*(1.+uSpeak*0.78);}
 if(uGroup==4){p.y+=uReading*0.035;}
 if(uGroup==5){p.y+=uWave*0.09;p.x+=uWave*0.025;}
 vec4 q=uModel*vec4(p,1.0);vPos=q.xyz;vColor=aColor;gl_Position=uProjection*uView*q;}`;
const fragment=`#version 300 es
precision highp float;
in vec4 vColor;in vec3 vPos;out vec4 outColor;
void main(){vec3 dx=dFdx(vPos);vec3 dy=dFdy(vPos);vec3 n=normalize(cross(dx,dy));
 float light=clamp(0.77+0.21*abs(dot(n,normalize(vec3(.45,.75,.6)))),.60,1.12);
 outColor=vec4(vColor.rgb*light,vColor.a);}`;
function compile(gl,type,source){let sh=gl.createShader(type);gl.shaderSource(sh,source);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));return sh;}
function createProgram(gl){let program=gl.createProgram();gl.attachShader(program,compile(gl,gl.VERTEX_SHADER,vertex));gl.attachShader(program,compile(gl,gl.FRAGMENT_SHADER,fragment));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));return program;}
function mul(a,b){let x=new Float32Array(16);for(let col=0;col<4;col++)for(let row=0;row<4;row++)for(let k=0;k<4;k++)x[col*4+row]+=a[k*4+row]*b[col*4+k];return x;}
function persp(a,ratio,zmin,zmax){let x=new Float32Array(16),f=1/Math.tan(a/2);x[0]=f/ratio;x[5]=f;x[10]=(zmax+zmin)/(zmin-zmax);x[11]=-1;x[14]=2*zmax*zmin/(zmin-zmax);return x;}
function lookAt(e,t){let norm=a=>{let n=Math.hypot(...a)||1;return a.map(v=>v/n)};let sub=(a,b)=>a.map((v,i)=>v-b[i]);let cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];let z=norm(sub(e,t)),x=norm(cross([0,1,0],z)),y=cross(z,x);return Float32Array.from([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-x.reduce((s,v,i)=>s+v*e[i],0),-y.reduce((s,v,i)=>s+v*e[i],0),-z.reduce((s,v,i)=>s+v*e[i],0),1]);}
function identity(){return Float32Array.from([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);}
function translate(x,y,z){let a=identity();a[12]=x;a[13]=y;a[14]=z;return a;}
function rotY(a){let m=identity(),c=Math.cos(a),s=Math.sin(a);m[0]=c;m[2]=-s;m[8]=s;m[10]=c;return m;}
function rotX(a){let m=identity(),c=Math.cos(a),s=Math.sin(a);m[5]=c;m[6]=s;m[9]=-s;m[10]=c;return m;}
function rotZ(a){let m=identity(),c=Math.cos(a),s=Math.sin(a);m[0]=c;m[1]=s;m[4]=-s;m[5]=c;return m;}
function parse(buf){let d=new DataView(buf),pos=12,j=null,b=null;while(pos<buf.byteLength){let len=d.getUint32(pos,true),type=d.getUint32(pos+4,true),raw=buf.slice(pos+8,pos+8+len);if(type===0x4e4f534a)j=JSON.parse(new TextDecoder().decode(raw));if(type===0x004e4942)b=raw;pos+=len+8;}if(!j||!b)throw Error('Corrupt GLB');return [j,b];}
function accessor(j,bin,index){const a=j.accessors[index],v=j.bufferViews[a.bufferView],offset=(v.byteOffset||0)+(a.byteOffset||0),len=a.count*({VEC3:3,VEC4:4,VEC2:2,SCALAR:1}[a.type]||1),constructor={5121:Uint8Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array}[a.componentType];return new constructor(bin.slice(offset,offset+len*constructor.BYTES_PER_ELEMENT));}
class Scholar3D{
 constructor(canvas){this.canvas=canvas;this.gl=canvas.getContext('webgl2',{alpha:true,antialias:true});if(!this.gl)throw Error('WebGL2 unsupported');this.program=createProgram(this.gl);this.mode='idle';this.start=performance.now();this.yaw=0;this.targetYaw=0;this.targetPitch=0;this.lookX=0;this.lookY=0;this.ready=false;this.alive=true;
  canvas.addEventListener('pointermove',e=>{let r=canvas.getBoundingClientRect();this.targetYaw=Math.max(-.25,Math.min(.25,((e.clientX-r.left)/r.width-.5)*.47));this.targetPitch=((e.clientY-r.top)/r.height-.5)*-.11;this.lookX=((e.clientX-r.left)/r.width-.5);this.lookY=(.5-(e.clientY-r.top)/r.height)});
  canvas.addEventListener('pointerleave',()=>{this.targetYaw=0;this.lookX=0;this.lookY=0});let ro=typeof ResizeObserver!=='undefined'?new ResizeObserver(()=>requestAnimationFrame(()=>{if(this.alive)this.resize()})):null;this.ro=ro;ro?.observe(canvas);
  document.addEventListener('keydown',e=>{if(e.target?.matches?.('textarea,input')){this.typingAt=performance.now();this.setAnimation('reading')}});
 }
 async load(url){const req=await fetch(url);if(!req.ok)throw Error('Could not load V10 GLB');let [j,bin]=parse(await req.arrayBuffer());let gl=this.gl;gl.useProgram(this.program);this.locs={};for(let x of ['aPosition','aColor'])this.locs[x]=gl.getAttribLocation(this.program,x);for(let x of ['uProjection','uView','uModel','uGroup','uBlink','uSpeak','uLookX','uLookY','uWave','uReading'])this.locs[x]=gl.getUniformLocation(this.program,x);
  this.parts=[];for(let mesh of j.meshes||[]){for(let pr of mesh.primitives||[]){let vao=gl.createVertexArray();gl.bindVertexArray(vao);
    for(let [attr,shader,size] of [['POSITION','aPosition',3],['COLOR_0','aColor',4]]){let n=pr.attributes[attr],loc=this.locs[shader];if(n===undefined){gl.disableVertexAttribArray(loc);gl.vertexAttrib4f(loc,1,1,1,1);continue;}let arr=accessor(j,bin,n),info=j.accessors[n];let buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,info.componentType===5121?gl.UNSIGNED_BYTE:gl.FLOAT,!!info.normalized,0,0);}
    let acc=j.accessors[pr.indices],indices=accessor(j,bin,pr.indices),idx=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,idx);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
    let name=mesh.name||'';let group=name.startsWith('eye_white')||name.startsWith('eye_iris')||name.startsWith('eye_glint')?1:name.startsWith('pupil_')?2:name.startsWith('mouth')||name.startsWith('lower_lip')?3:name.startsWith('glasses_')?4:name.startsWith('arm_')||name.startsWith('hand_')||name.startsWith('fingers_')?5:0;
    let head=/^(face_|ear_|inner_ear|hair_|bun_|eye_|pupil_|upper_lid|brow_|cheek_|nose|mouth_|lower_lip|glasses_)/.test(name);
    this.parts.push({vao,count:indices.length,type:acc.componentType===5125?gl.UNSIGNED_INT:gl.UNSIGNED_SHORT,name,group,head});}}
  gl.bindVertexArray(null);this.ready=true;this.resize();this.tick();return this;}
 setAnimation(name){this.mode=name.toLowerCase();this.start=performance.now()}
 resize(){let box=this.canvas.getBoundingClientRect();if(!box.width||!box.height)return;let d=Math.min(window.devicePixelRatio||1,2);let w=Math.round(box.width*d),h=Math.round(box.height*d);if(this.canvas.width!==w)this.canvas.width=w;if(this.canvas.height!==h)this.canvas.height=h;this.gl.viewport(0,0,this.canvas.width,this.canvas.height)}
 tick(){if(!this.alive)return;this.draw();this.raf=requestAnimationFrame(()=>this.tick())}
 draw(){if(!this.ready)return;let gl=this.gl,t=(performance.now()-this.start)/1000,mode=this.mode;gl.viewport(0,0,this.canvas.width,this.canvas.height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.useProgram(this.program);
  this.yaw+=(this.targetYaw-this.yaw)*.06;let pulse=Math.sin(t*1.2)*.008;let tilt=(mode==='thinking'?.085:mode==='skeptical'?-0.06:0)+this.targetPitch;let headTurn=this.yaw+(mode==='dizzy'?Math.sin(t*9)*.16:0);
  let origin=translate(0,1.89,0),reverse=translate(0,-1.89,0);let M=mul(translate(0,pulse,0),rotY(this.yaw*.32));let head=mul(M,mul(origin,mul(rotY(headTurn),mul(rotZ(tilt),mul(rotX(mode==='reading'?.065:0),reverse)))));
  let P=persp(.76,this.canvas.width/Math.max(1,this.canvas.height),.08,40),V=lookAt([0,1.43,4.63],[0,1.46,.06]);gl.uniformMatrix4fv(this.locs.uProjection,false,P);gl.uniformMatrix4fv(this.locs.uView,false,V);
  let blink=(Math.sin((performance.now())/1300)>0.998)?1:0;
  let speak=mode==='speaking'?(.4+.5*Math.abs(Math.sin(t*14))):0;
  gl.uniform1f(this.locs.uBlink,blink);gl.uniform1f(this.locs.uSpeak,speak);gl.uniform1f(this.locs.uLookX,this.lookX);gl.uniform1f(this.locs.uLookY,this.lookY);gl.uniform1f(this.locs.uWave,mode==='speaking'||mode==='thinking'?Math.sin(t*3)*.25:0);gl.uniform1f(this.locs.uReading,mode==='reading'?1:0);
  for(let part of this.parts){gl.uniformMatrix4fv(this.locs.uModel,false,part.head?head:M);gl.uniform1i(this.locs.uGroup,part.group);gl.bindVertexArray(part.vao);gl.drawElements(gl.TRIANGLES,part.count,part.type,0);}gl.bindVertexArray(null);
 }
 destroy(){this.alive=false;cancelAnimationFrame(this.raf);this.ro?.disconnect()}
}
window.VerityScholar3D=Scholar3D;
window.addEventListener('DOMContentLoaded',async()=>{let canvas=document.getElementById('chibiCanvas'),fallback=document.getElementById('mascot');if(!canvas)return;try{if(window.startBlenderAvatar&&await window.startBlenderAvatar(canvas,fallback))return;}catch(e){console.warn('Blender avatar failed, falling back to procedural:',e.message);}try{let avatar=await new Scholar3D(canvas).load('/avatar3d/Verity_Chibi_V10_Procedural.glb');window.verityChibi=avatar;canvas.hidden=false;fallback.style.display='none';}catch(e){console.warn('3D chibi unavailable, showing 2D fallback:',e.message);canvas.hidden=true;fallback.style.display='grid';}});
})();
