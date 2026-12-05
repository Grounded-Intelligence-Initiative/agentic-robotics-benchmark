"""Read-only public-state renderer check, with original MuJoCo depth and physics."""
import sys,time,json,hashlib,copy
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
sys.path.insert(0,'/task/tests')
import srv_env as E
import srv_sim as S
P=Path('/review');out=P/'filament';out.mkdir(exist_ok=True)
u=json.loads(Path('/task/environment/commission_service/dev_units.json').read_text())['units']
rows=[]
for uid in ['d1','d2','d1']:
 e=E.SrvEnv(u[uid],uid,render=False);e.reset(1);m=e.w.m;d=e.w.d
 before={k:getattr(m,k).copy() for k in ['body_mass','body_inertia','geom_pos','geom_size','geom_contype','geom_conaffinity','cam_pos','cam_quat','cam_fovy']};qb=d.qpos.copy()
 for cam in ['overhead','wrist_l','wrist_r']:
  state=copy.deepcopy(e.w.flicker.bit_generator.state)
  start=time.monotonic();a,z=S.render(e.w,cam,np.random.default_rng(123),e.renderers);elapsed=time.monotonic()-start
  e.w.flicker.bit_generator.state=copy.deepcopy(state)
  start=time.monotonic();b,zz=S.render(e.w,cam,np.random.default_rng(123),e.renderers);repeat_s=time.monotonic()-start
  same=np.array_equal(a,b) and np.array_equal(z,zz)
  row={'unit':uid,'camera':cam,'same_repeated_bytes':same,'different_rgb_pixels':int(np.any(a!=b,axis=2).sum()),'initial_seconds':elapsed,'repeat_seconds':repeat_s,'mean':float(a.mean()),'sha256':hashlib.sha256(a.tobytes()).hexdigest()};rows.append(row);print(json.dumps(row),flush=True)
  Image.fromarray(a).save(out/f'{uid}-{cam}.png')
  np.save(out/f'{uid}-{cam}-depth.npy',z)
 assert all(np.array_equal(getattr(m,k),v) for k,v in before.items()) and np.array_equal(qb,d.qpos)
 e.close()
(P/'runtime-check.json').write_text(json.dumps({'rows':rows,'physics_camera_arrays_unchanged':True,'all_repeat_exact':all(r['same_repeated_bytes'] for r in rows)},indent=2)+'\n')
