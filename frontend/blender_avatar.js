/* Blender animation-capable avatar adapter. Loads only if a real exported GLB and
   vendored Three.js are present; otherwise the original WebGL chibi remains. */
window.startBlenderAvatar = async function(canvas, fallback) {
  const status = await fetch('/api/v10/avatar/status').then(r=>r.ok?r.json():null).catch(()=>null);
  if (!status || !status.external_ready || !status.renderer_ready) return false;
  const THREE = await import('/static/vendor/three.module.js');
  const {GLTFLoader} = await import('/static/vendor/loaders/GLTFLoader.js');
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30,1,.05,100);
  const renderer = new THREE.WebGLRenderer({canvas,alpha:true,antialias:true});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  const ambient = new THREE.HemisphereLight(0xffffff,0x77738d,2.5);scene.add(ambient);
  const key = new THREE.DirectionalLight(0xffeed7,2.7);key.position.set(2,4,5);scene.add(key);
  const fill = new THREE.DirectionalLight(0xa6bdff,1.0);fill.position.set(-3,1,1);scene.add(fill);
  const loaded = await new GLTFLoader().loadAsync('/avatar3d/BLENDER_CHIBI.glb?v='+status.avatar_size);
  scene.add(loaded.scene);
  // Fit any user-created model; Blender artist doesn't need to match hard-coded units.
  const box = new THREE.Box3().setFromObject(loaded.scene),center=box.getCenter(new THREE.Vector3());
  const size=box.getSize(new THREE.Vector3());
  const radius=Math.max(size.x,size.y,size.z,.1);
  loaded.scene.position.sub(center);
  // Friendly portrait framing, slight camera elevation; preserve all arms for gestures.
  camera.position.set(radius*.12,radius*.18,radius*2.3);camera.lookAt(0,0,0);
  camera.near=.01;camera.far=radius*20;camera.updateProjectionMatrix();
  let mixer = new THREE.AnimationMixer(loaded.scene),actions={},mode='idle';
  for(const clip of loaded.animations || [])actions[clip.name.toLowerCase()]=mixer.clipAction(clip);
  const names=Object.keys(actions);
  const clock=new THREE.Clock();let alive=true, gazeX=0,gazeY=0;
  const setAnimation = name => {
    mode=String(name||'idle').toLowerCase();
    const selected = actions[mode] || actions['idle'] || actions[names[0]];
    for(const act of Object.values(actions))if(act!==selected)act.fadeOut(.2);
    if(selected){selected.reset();selected.fadeIn(.2);selected.play();}
  };
  const resize = () => {
    const r=canvas.getBoundingClientRect();if(!r.width||!r.height)return;
    renderer.setSize(r.width,r.height,false);camera.aspect=r.width/r.height;camera.updateProjectionMatrix();
  };
  const ro = new ResizeObserver(()=>requestAnimationFrame(()=>{if(alive)resize()}));ro.observe(canvas);resize();
  const move=e=>{const r=canvas.getBoundingClientRect();gazeX=(e.clientX-r.left)/r.width-.5;gazeY=(e.clientY-r.top)/r.height-.5;};
  canvas.addEventListener('pointermove',move);
  canvas.addEventListener('pointerleave',()=>{gazeX=0;gazeY=0;});
  const animate=()=>{if(!alive)return;requestAnimationFrame(animate);const dt=Math.min(clock.getDelta(),.05);mixer.update(dt);if(!names.length){loaded.scene.rotation.y+=(gazeX*.12-loaded.scene.rotation.y)*.045;loaded.scene.rotation.x+=(gazeY*.045-loaded.scene.rotation.x)*.045;}renderer.render(scene,camera);};
  setAnimation('idle');animate();canvas.hidden=false;fallback.style.display='none';
  window.verityChibi={setAnimation,destroy:()=>{alive=false;ro.disconnect();renderer.dispose()}};
  console.info('Truth Guardian Blender avatar loaded:',names);
  return true;
};
