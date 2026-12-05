"""Compare LED occlusion and metric depth against the original RGB renderer."""
import copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/task/tests')
import srv_env as E
import srv_sim as S
spec=importlib.util.spec_from_file_location('original_srv_sim','/original/tests/srv_sim.py')
O=importlib.util.module_from_spec(spec);spec.loader.exec_module(O)
dev=json.loads(Path('/task/environment/commission_service/dev_units.json').read_text())['units']
rows=[];depth=[];raw={}
for label,module in [('original',O),('filament',S)]:
 fn=module.depth_sensor
 def capture(dep,rgb,rng,label=label,fn=fn):
  raw[label]=dep.copy();return fn(dep,rgb,rng)
 module.depth_sensor=capture
for uid,unit in dev.items():
 e=E.SrvEnv(unit,uid,render=False);e.reset(1);w=e.w;oldcache={}
 try:
  for slot in range(12):
   lid=w.led['c'+str(slot)];fn=w.set_leds;state=copy.deepcopy(w.flicker.bit_generator.state)
   arrays={}
   for label,module,cache in [('original',O,oldcache),('filament',S,e.renderers)]:
    ims=[]
    for color in ([.05,.05,.05],np.array([1,.55,0])*unit['led_gain']):
     def toggle(color=color):fn();w.m.geom_rgba[lid,:3]=color
     w.set_leds=toggle;w.flicker.bit_generator.state=copy.deepcopy(state)
     rgb,z=module.render(w,'overhead',np.random.default_rng(1234),cache);ims.append(rgb)
    arrays[label]=ims
   w.set_leds=fn;w.flicker.bit_generator.state=state
   row={'unit':uid,'slot':slot}
   for label,ims in arrays.items():
    dif=np.max(np.abs(ims[0].astype(int)-ims[1].astype(int)),axis=2)
    row[label+'_pixels_above_10']=int((dif>10).sum())
   rows.append(row)
  for cam in ['overhead','wrist_l','wrist_r']:
   state=copy.deepcopy(w.flicker.bit_generator.state)
   _,a=O.render(w,cam,np.random.default_rng(1234),oldcache)
   w.flicker.bit_generator.state=state
   _,b=S.render(w,cam,np.random.default_rng(1234),e.renderers)
   common=(a>0)&(b>0)
   depth.append({'unit':uid,'camera':cam,'raw_metric_depth_equal':raw['original'].tobytes()==raw['filament'].tobytes(),'common_valid_values_equal':np.array_equal(a[common],b[common]),'changed_hole_pixels':int(((a==0)!=(b==0)).sum()),'depth_bytes_equal':a.tobytes()==b.tobytes()})
  print(uid,'done',flush=True)
 finally:
  O.close_renderers(oldcache);e.close()
report={'scope':'Public reset states only; matched LED toggles and sensor RNG; independent diagnostic, not score.', 'occlusion':rows,'depth':depth,'all_raw_depth_equal':all(x['raw_metric_depth_equal'] for x in depth),'all_common_valid_equal':all(x['common_valid_values_equal'] for x in depth),'sensor_note':'Original depth_sensor uses RGB luminance for dark-surface dropout. New lighting changes holes; raw geometry depth and common-valid millimeters must match.','newly_visible_overhead':[(x['unit'],x['slot']) for x in rows if x['original_pixels_above_10']<3 and x['filament_pixels_above_10']>=3]}
Path('/review/occlusion-depth.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['occlusion','depth']}))
