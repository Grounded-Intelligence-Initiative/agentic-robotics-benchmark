"""Bake a static room-only HDR cubemap with OVRTX for Filament IBL."""
from pathlib import Path
import json,hashlib
import numpy as np,cv2
from pxr import Usd,UsdGeom,UsdRender,Gf,Sdf
import ovrtx,ovstage
import os
P=Path(os.environ.get('SRV_REVIEW_DIR', '/review'))
path=P/'rtx-scene-reset/frames/probe.usda'
s=Usd.Stage.Open(str(P/'rtx-scene-reset/frames/scene.usda'))
# Only the floor contribute; never bake robot/tool self-lighting.
for prim in s.GetPrimAtPath('/World').GetChildren():
 name=prim.GetName()
 if name.startswith('Mesh_Xform_') and not any(name.startswith('Mesh_Xform_'+prefix) for prefix in ['floor_']):
  UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('invisible')
# Native cubemap face order and orientation: +X,-X,+Y,-Y,+Z,-Z.
faces=[('px',(1,0,0),(0,-1,0)),('nx',(-1,0,0),(0,-1,0)),('py',(0,1,0),(0,0,1)),('ny',(0,-1,0),(0,0,-1)),('pz',(0,0,1),(0,-1,0)),('nz',(0,0,-1),(0,-1,0))]
for name,forward,up in faces:
 camera=UsdGeom.Camera.Define(s,'/World/Probe_'+name);camera.CreateFocalLengthAttr(10);camera.CreateHorizontalApertureAttr(20);camera.CreateVerticalApertureAttr(20)
 eye=Gf.Vec3d(.4,0,.6);mat=Gf.Matrix4d().SetLookAt(eye,eye+Gf.Vec3d(*forward),Gf.Vec3d(*up));UsdGeom.Xformable(camera).AddTransformOp().Set(mat.GetInverse())
 product=UsdRender.Product.Define(s,'/Render/Probe_'+name);product.CreateResolutionAttr(Gf.Vec2i(256,256));product.CreateCameraRel().SetTargets([camera.GetPath()])
 var=UsdRender.Var.Define(s,str(product.GetPath())+'/HdrColor');var.CreateSourceNameAttr('HdrColor');var.CreateSourceTypeAttr('raw');var.CreateDataTypeAttr('color4f');product.CreateOrderedVarsRel().SetTargets([var.GetPath()]);product.GetPrim().CreateAttribute('omni:rtx:rendermode',Sdf.ValueTypeNames.Token).Set('PathTracing')
s.Export(str(path));del s
out=P/'baked-light';out.mkdir(exist_ok=True)
r=ovrtx.Renderer();stage=ovstage.Stage('ale.server.roomprobe');r.attach_ovstage(stage)
try:
 print('loading USD',flush=True)
 ovstage.population.open_usd(stage,str(path),ordinal=1);stage.advance_write_floor(1,ovstage.Scope.ALL).wait();print('USD ready',flush=True)
 for i in range(48):
  if i%8==0:print('bake step',i,flush=True)
  products=r.step(render_products={f'/Render/Probe_{f[0]}' for f in faces},delta_time=0,ordinal=1)
  if i==47:
   arrays={}
   for name,product in products.items():
    frame=product.frames[-1];var=frame.render_vars[name+'/HdrColor'].map(device=ovrtx.Device.CPU);view=np.from_dlpack(var);pixels=view.copy();del view;var.unmap();del var
    key=name.rsplit('_',1)[-1];arrays[key]=pixels[...,:3].astype(np.float32);np.save(out/f'{key}.npy',arrays[key])
   del frame,product
  del products
finally:r.detach_ovstage();stage.destroy();r.destroy()
cube=np.concatenate([arrays[name] for name,_,_ in faces],axis=0)
assert np.isfinite(cube).all() and cube.max()>0
cv2.imwrite(str(out/'room-probe.hdr'),cv2.cvtColor(cube,cv2.COLOR_RGB2BGR))
# cmgen 1.81 accepts a horizontal cross, not a six-face strip.
cross=np.zeros((768,1024,3),np.float32)
for key,(x,y) in {'nx':(0,1),'pz':(1,1),'px':(2,1),'nz':(3,1),'py':(1,0),'ny':(1,2)}.items():
 cross[y*256:(y+1)*256,x*256:(x+1)*256]=arrays[key][::-1,::-1]
cv2.imwrite(str(out/'room-probe-cross.hdr'),cv2.cvtColor(cross,cv2.COLOR_RGB2BGR))
(out/'bake-provenance.json').write_text(json.dumps({'renderer':'OVRTX 0.7.0.1794596436','scene':str(path.relative_to(P)),'scope':'floor-only static environment HDR light probe; robot/tool excluded','position':[.4,0,.6],'face_order':[f[0] for f in faces],'face_forward_up':faces,'size':256,'warmup_steps':48,'linear_rgb_range':[float(cube.min()),float(cube.max())],'sha256':hashlib.sha256((out/'room-probe.hdr').read_bytes()).hexdigest()},indent=2)+'\n')
print('HDR light probe saved',flush=True)
