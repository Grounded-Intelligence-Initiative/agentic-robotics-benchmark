"""LED visibility fixtures; original geometry, independent cameras or real OSC motion.

The fixture knows true geometry/mounts to select viewpoints. It demonstrates
visibility/reachability, not a sensor-only identification policy or ALE score.
"""
import argparse,copy,json,math,sys,time
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image
sys.path[:0]=['/task/tests','/task/solution/oracle']
import srv_env as E
import srv_sim as S
import episode as EP
from oracle import rotvec

ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['free','wrist'],required=True)
ap.add_argument('--units',default='');ap.add_argument('--slots',default='')
ap.add_argument('--roll',type=float,default=180);ap.add_argument('--output',default='')
a=ap.parse_args();out=Path('/review')/(a.output or ('led-'+a.mode));out.mkdir(exist_ok=True)
dev=json.loads(Path('/task/environment/commission_service/dev_units.json').read_text())['units']
allunits=dict(json.loads(Path('/task/tests/units.json').read_text())['units']);allunits.update(dev)
names=a.units.split(',') if a.units else sorted(allunits if a.mode=='free' else dev)
slots=[int(x) for x in a.slots.split(',')] if a.slots else list(range(12))
rows=[];start=time.monotonic()
def delta(ims):
 d=np.max(np.abs(ims[1].astype(int)-ims[0].astype(int)),axis=2)
 return {'changed_pixels':int((d>0).sum()),'pixels_above_10':int((d>10).sum()),'max_channel_delta':int(d.max())}
def capture_sensor(env,slot,cam):
 w=env.w;led=w.led['c'+str(slot)];original=w.set_leds;flicker=copy.deepcopy(w.flicker.bit_generator.state)
 ims=[]
 try:
  for color in ([.05,.05,.05],np.array([1,.55,0])*w.unit['led_gain']):
   def toggle(color=color):
    original();w.m.geom_rgba[led,:3]=color
   w.set_leds=toggle;w.flicker.bit_generator.state=copy.deepcopy(flicker)
   rgb,_=S.render(w,cam,np.random.default_rng(1234),env.renderers);ims.append(rgb)
 finally:w.set_leds=original;w.flicker.bit_generator.state=flicker
 return ims
def move(env,side,p,R,maxn=180):
 for i in range(maxn):
  arm=env.w.arms[side];dp=p-arm.pos();dr=rotvec(R@arm.R().T)
  pe=float(np.linalg.norm(dp));re=float(np.linalg.norm(dr))
  if pe<.004 and re<.045:return True,i,pe,re
  dp*=min(1,.012/max(pe,1e-12));dr*=min(1,.10/max(re,1e-12))
  act=EP.hold_action();act['cams']=0;act[side]=list(dp)+list(dr)+[-1.0]
  env.step(act)
  if env.unstable() or env.w.lost:return False,i+1,pe,re
 return False,maxn,pe,re
for uid in names:
 for slot in slots:
  env=E.SrvEnv(allunits[uid],uid,render=False)
  try:
   env.reset(1);w=env.w;w.set_leds();m,d=w.m,w.d;led=w.led['c'+str(slot)]
   row={'unit':uid,'slot':slot,'near_plane_m':float(m.vis.map.znear*m.stat.extent)}
   if a.mode=='free':
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:]=d.geom_xpos[led];camera.distance=.15;camera.azimuth=0;camera.elevation=-15
    renderer=mujoco.Renderer(m,480,640);ims=[]
    try:
     for color in ([.05,.05,.05],np.array([1,.55,0])*w.unit['led_gain']):
      m.geom_rgba[led,:3]=color;renderer.update_scene(d,camera=camera);ims.append(renderer.render().copy())
    finally:renderer.close()
    row.update(delta(ims));row['diagnostic_camera']=True
   else:
    side='l' if d.geom_xpos[led,1]>0 else 'r';arm=w.arms[side];cam='wrist_'+side;cid=arm.cam
    # True mount is used only by this reviewer fixture to select a reachable view.
    relR=arm.R().T@d.cam_xmat[cid].reshape(3,3)
    relp=arm.R().T@(d.cam_xpos[cid]-arm.pos())
    target=d.geom_xpos[led].copy();rackR=d.xmat[m.body('rack').id].reshape(3,3)
    cam_p=target+rackR@np.array([-.12*math.cos(math.radians(15)),0,.12*math.sin(math.radians(15))])
    z=cam_p-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    # Roll the camera 180 degrees so the hand stays above the low LED.
    roll=math.radians(a.roll)
    cam_R=np.column_stack([math.cos(roll)*x+math.sin(roll)*y,-math.sin(roll)*x+math.cos(roll)*y,z]);tool_R=cam_R@relR.T;tool_p=cam_p-tool_R@relp
    # First raise the hand clear of the server, then align above the target, then descend.
    path=[(np.array([arm.pos()[0],arm.pos()[1],.64]),arm.R().copy()),
          (np.array([tool_p[0],tool_p[1],.64]),tool_R),(tool_p,tool_R)]
    moves=[]
    for p,R in path:
     reached,n,pe,re=move(env,side,p,R);moves.append({'reached':reached,'steps':n,'position_error_m':pe,'rotation_error_rad':re})
     if env.unstable() or w.lost:break
    reached=len(moves)==3 and moves[-1]['reached'] and not env.unstable() and not w.lost
    row.update(side=side,pose_reached=bool(reached),moves=moves,incident=w.lost,unstable=bool(env.unstable()),roll_degrees=a.roll,
               camera_distance_m=float(np.linalg.norm(d.cam_xpos[cid]-d.geom_xpos[led])))
    ims=capture_sensor(env,slot,cam);row.update(delta(ims))
   if (uid==names[0] and slot==slots[0]) or row['pixels_above_10']==0:
    for name,img in zip(['dark','amber'],ims):Image.fromarray(img).save(out/f'{uid}-c{slot}-{name}.png')
   rows.append(row);print(json.dumps(row),flush=True)
  finally:env.close()
 report={'base_commit':'b87856b8d79fabc9f29dc47e2001b9f475daa97e','renderer':'Filament integration under review','mode':a.mode,
  'scope':'Independent diagnostic. Color toggles only at unchanged physical state. Wrist views reached through original operational-space actions; fixture uses true mounts/positions. Not an ALE score or proof of autonomous identification.',
  'rows':rows,'views':len(rows),'visible_at_least_3_pixels':sum(r['pixels_above_10']>=3 for r in rows),
  'reachable_visible':sum(r.get('pose_reached',False) and r['pixels_above_10']>=3 for r in rows),
  'elapsed_seconds':time.monotonic()-start}
 (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
