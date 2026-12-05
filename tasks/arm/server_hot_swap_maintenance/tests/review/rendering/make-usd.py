"""Export captured MuJoCo states to static USD for independent RTX visual QA."""
from pathlib import Path
import math,json
import mujoco,numpy as np
from mujoco.usd.exporter import USDExporter
from pxr import Usd,UsdGeom,UsdRender,UsdLux,Sdf,Gf
import os
P=Path(os.environ.get('SRV_REVIEW_DIR', '/review'))
for step in ('reset','scan-c0','scan-c8'):
 m=mujoco.MjModel.from_binary_path(str(P/f'snapshots/{step}.mjb'))
 d=mujoco.MjData(m);s=np.load(P/f'snapshots/{step}.npz')
 for key in ['qpos','qvel','act','ctrl','mocap_pos','mocap_quat']:getattr(d,key)[:]=s[key]
 d.time=float(s['time']);mujoco.mj_forward(m,d)
 ex=USDExporter(m,height=480,width=640,output_directory=f'rtx-scene-{step}',output_directory_root=str(P),camera_names=['overhead','l_wrist','r_wrist'],light_intensity=60000,verbose=False)
 ex.update_scene(d)
 stage=ex.stage;UsdGeom.SetStageMetersPerUnit(stage,1.0)
 for prim in stage.Traverse():
  for attr in prim.GetAttributes():
   ts=attr.GetTimeSamples()
   if ts:
    value=attr.Get(ts[0])
    for t in ts:attr.ClearAtTime(t)
    attr.Set(value)
 # Correct exporter default lens to preserve task intrinsics and 4:3 framing.
 for name in ['overhead','l_wrist','r_wrist']:
  cam=UsdGeom.Camera(stage.GetPrimAtPath(f'/World/Camera_Xform_{name}/Camera_{name}'))
  fovy=float(m.cam_fovy[m.camera(name).id]);vertical=20*math.tan(math.radians(fovy)/2)
  cam.CreateClippingRangeAttr(Gf.Vec2f(float(m.vis.map.znear*m.stat.extent),float(m.vis.map.zfar*m.stat.extent)));cam.GetFocalLengthAttr().Set(10);cam.GetVerticalApertureAttr().Set(vertical);cam.GetHorizontalApertureAttr().Set(vertical*4/3)
 # A separate review camera, not a controller sensor.
 cam=UsdGeom.Camera.Define(stage,'/World/ReviewCamera');cam.CreateFocalLengthAttr(35);cam.CreateHorizontalApertureAttr(36);cam.CreateVerticalApertureAttr(20.25)
 view=Gf.Matrix4d().SetLookAt(Gf.Vec3d(-.85,-1.45,1.4),Gf.Vec3d(.4,0,.30),Gf.Vec3d(0,0,1));UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())
 # Ambient fill and soft key support readable geometry without changing geometry.
 fill=UsdLux.DomeLight.Define(stage,'/World/ReviewFill');fill.CreateIntensityAttr(1000);fill.CreateColorAttr(Gf.Vec3f(.75,.82,1))
 for name in ['overhead','l_wrist','r_wrist','review']:
  product=UsdRender.Product.Define(stage,f'/Render/{name}');product.CreateResolutionAttr(Gf.Vec2i(768,576) if name!='review' else Gf.Vec2i(960,540))
  product.CreateCameraRel().SetTargets([f'/World/Camera_Xform_{name}/Camera_{name}' if name!='review' else '/World/ReviewCamera'])
  var=UsdRender.Var.Define(stage,f'/Render/{name}/LdrColor');var.CreateSourceNameAttr('LdrColor');var.CreateSourceTypeAttr('raw');var.CreateDataTypeAttr('color4f');product.CreateOrderedVarsRel().SetTargets([var.GetPath()])
  product.GetPrim().CreateAttribute('omni:rtx:rendermode',Sdf.ValueTypeNames.Token).Set('PathTracing')
 stage.SetStartTimeCode(0);stage.SetEndTimeCode(0)
 path=Path(ex.frames_directory)/'scene.usda';stage.Export(str(path))
 print(path)
