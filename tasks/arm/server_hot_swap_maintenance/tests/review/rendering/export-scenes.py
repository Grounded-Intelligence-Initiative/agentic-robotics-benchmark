"""Capture public d1 states, without modifying physics or source cameras."""
import sys,json,math
from pathlib import Path
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
sys.path[:0]=['/task/tests','/task/solution/oracle']
import srv_env as E
import srv_sim as S
import episode as EP
from oracle import rotvec
P=Path('/review');out=P/'snapshots';out.mkdir(exist_ok=True)
u=json.loads(Path('/task/environment/commission_service/dev_units.json').read_text())['units']['d1']
e=E.SrvEnv(u,'d1',render=False);e.reset(1)
def save(name):
 e.w.set_leds();mujoco.mj_saveModel(e.w.m,str(out/(name+'.mjb')),None)
 np.savez(out/(name+'.npz'),**{k:getattr(e.w.d,k).copy() for k in ['qpos','qvel','act','ctrl','mocap_pos','mocap_quat']},time=e.w.d.time)
 print(name,flush=True)
def move(side,p,R):
 for i in range(180):
  arm=e.w.arms[side];dp=p-arm.pos();dr=rotvec(R@arm.R().T)
  pe=np.linalg.norm(dp);re=np.linalg.norm(dr)
  if pe<.004 and re<.045:break
  dp*=min(1,.012/max(pe,1e-12));dr*=min(1,.10/max(re,1e-12));a=EP.hold_action();a['cams']=0;a[side]=list(dp)+list(dr)+[-1.];e.step(a)
  assert not e.unstable() and not e.w.lost
save('reset')
for slot in [0,8]:
 e.reset(1);w=e.w;d=w.d;m=w.m;led=w.led['c'+str(slot)];side='l' if d.geom_xpos[led,1]>0 else 'r';arm=w.arms[side];cid=arm.cam
 relR=arm.R().T@d.cam_xmat[cid].reshape(3,3);relp=arm.R().T@(d.cam_xpos[cid]-arm.pos());target=d.geom_xpos[led].copy();rackR=d.xmat[m.body('rack').id].reshape(3,3)
 cam_p=target+rackR@np.array([-.12*math.cos(math.radians(15)),0,.12*math.sin(math.radians(15))]);z=cam_p-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.column_stack([-x,-y,z])@relR.T;p=cam_p-R@relp
 move(side,np.array([arm.pos()[0],arm.pos()[1],.64]),arm.R().copy());move(side,np.array([p[0],p[1],.64]),R);move(side,p,R)
 save('scan-c'+str(slot))
e.close()
