"""Render public-practice static USD snapshots with NVIDIA OVRTX (visual QA only)."""
from pathlib import Path
import json,time
import numpy as np
import ovrtx,ovstage
from PIL import Image
import os
P=Path(os.environ.get('SRV_REVIEW_DIR', '/review'))
out=P/'ovrtx';out.mkdir(exist_ok=True)
renderer=ovrtx.Renderer();report=[]
try:
 for step in ('reset','scan-c0','scan-c8'):
  stage=ovstage.Stage(f'ale.server.review.{step}');renderer.attach_ovstage(stage)
  try:
   path=P/f'rtx-scene-{step}/frames/scene.usda'
   ovstage.population.open_usd(stage,str(path),ordinal=1)
   stage.advance_write_floor(1,ovstage.Scope.ALL).wait()
   begin=time.monotonic()
   for i in range(32):
    products=renderer.step(render_products={'/Render/overhead','/Render/l_wrist','/Render/r_wrist','/Render/review'},delta_time=0,ordinal=1)
    if i==31:
     for name,product in products.items():
      for frame in product.frames:
       var=frame.render_vars[name+'/LdrColor'].map(device=ovrtx.Device.CPU)
       view=np.from_dlpack(var);pixels=view.copy();del view;var.unmap();del var
       Image.fromarray(pixels).save(out/f"step-{step}-{name.rsplit('/',1)[-1]}.png")
       report.append({'step':step,'product':name,'shape':list(pixels.shape),'mean':float(pixels.mean()),'std':float(pixels.std())})
      del frame,product
    del products
   print(json.dumps({'step':step,'seconds':time.monotonic()-begin}),flush=True)
  finally:renderer.detach_ovstage();stage.destroy()
finally:renderer.destroy()
(out/'report.json').write_text(json.dumps({'scope':'Offline visual QA on public practice snapshots. Original agent renderer/physics unchanged; not post-migration difficulty evaluation.','renderer':'NVIDIA OVRTX','warmup_steps':32,'images':report},indent=2)+'\n')
