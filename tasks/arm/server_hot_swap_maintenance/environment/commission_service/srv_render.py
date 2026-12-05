"""CPU Filament RGB cameras; original MuJoCo geometry, cameras and sensor noise.

The physics model/data are read-only. A drawn copy holds PBR light settings.
A process-wide worker owns Filament (thread-bound); it keeps one live model and
releases model resources before switching units. The fixed HDR image light was
baked with OVRTX from static floor and lighting, without robot/server/LEDs.
Depth remains the original MuJoCo metric depth in srv_sim.render. No fallback:
renderer failures are environmental errors, never evidence of task difficulty.
"""
import atexit,copy,ctypes,gc,json,os,queue,struct,sys,threading
from pathlib import Path
import mujoco
import numpy as np

LOOK=json.loads(Path(__file__).with_name('srv_look.json').read_text())

class RenderError(RuntimeError):
    pass

class Quiet:
    def __enter__(self):
        sys.stdout.flush();self.lib=ctypes.CDLL(None);self.lib.fflush(None)
        self.saved=os.dup(1);os.dup2(2,1)
    def __exit__(self,*args):
        self.lib.fflush(None);os.dup2(self.saved,1);os.close(self.saved)

class View:
    def __init__(self,model):
        self.model=model;self.closed=False
    def render(self,data,cam,width,height):
        if self.closed:raise RenderError('closed render view')
        return worker().call('draw',self.model,data,cam,width,height)
    def close(self):
        self.closed=True

def open_view(model):return View(model)

_WORKER=None
_LOCK=threading.Lock()
def worker():
    global _WORKER
    with _LOCK:
        if _WORKER is None or _WORKER.pid!=os.getpid():_WORKER=Worker()
    return _WORKER

class Worker:
    def __init__(self):
        self.pid=os.getpid();self.jobs=queue.Queue();self.failed=None;self.ctx=None
        self.thread=threading.Thread(target=self.loop,daemon=True,name='srv-filament');self.thread.start()
    def call(self,name,*args):
        if self.failed:raise RenderError(self.failed)
        reply=queue.Queue(1);self.jobs.put((name,args,reply))
        try:ok,value=reply.get(timeout=300)
        except queue.Empty:
            self.failed='Filament render timed out';raise RenderError(self.failed)
        if not ok:raise RenderError(value)
        return value
    def loop(self):
        while True:
            name,args,reply=self.jobs.get()
            try:
                with Quiet():
                    if name=='stop':self.stop();reply.put((True,None));return
                    if self.ctx is None:self.start()
                    value=getattr(self,name)(*args)
                reply.put((True,value))
            except Exception as e:
                self.failed='Filament: %s: %s'%(type(e).__name__,e)
                try:
                    with Quiet():self.stop()
                except Exception:pass
                reply.put((False,self.failed))
    def start(self):
        # Only this renderer is CPU Vulkan; classic depth continues to use OSMesa.
        os.environ.setdefault('LP_NUM_THREADS',str(LOOK['lavapipe_threads']))
        ctypes.CDLL(None).mallopt(-8,2)
        import mujoco._render_filament as F
        from mujoco.experimental.studio import window  # register resource providers
        self.F=F;self.source=None;self.rends=None;self.lights=None;self.resources=None
        self.drawn=None;self.view=None;self.targets={};self.leds=[]
        self.ctx=F.Context(F.ContextConfig(graphics_api=F.GraphicsApi.GRAPHICS_API_VULKAN))
        self.scn=self.ctx.create_scene(F.SceneParams())
        raw=(Path(__file__).with_name('render_assets')/'ibl.ktx').read_bytes()
        tc=F.TextureConfig();tc.width=len(raw);tc.height=0;tc.format=F.PixelFormat.PIXEL_FORMAT_KTX
        tc.sampler_type=F.SamplerType.TEXTURE_CUBE;tc.color_space=F.ColorSpace.COLORSPACE_LINEAR
        self.tex=self.ctx.create_texture(tc);td=F.TextureData();td.set_image(raw);self.tex.upload(td)
        lp=F.LightParams();lp.type=F.LightType.LIGHT_IMAGE;lp.texture=self.tex;lp.color=[1.,1.,1.];lp.intensity=10000
        self.ibl=self.ctx.create_light(lp);self.scn.add_light(self.ibl)
    def activate(self,m):
        if self.source is m:return
        self.rends=None;self.lights=None;self.resources=None;self.leds=[];gc.collect()
        self.source=m;self.drawn=copy.copy(m);dm=self.drawn;F=self.F
        dm.light_intensity[:]=np.mean(dm.light_diffuse,axis=1)*LOOK['direct_light_scale']
        dm.light_castshadow[:]=1;dm.light_bulbradius[:]=LOOK['light_bulb_radius']
        # Material-only changes on the drawn copy, not masses/contacts/geometry.
        dm.mat_roughness[:]=np.maximum(dm.mat_roughness,LOOK['minimum_roughness'])
        dm.mat_metallic[:]=0.0  # Painted robot shells; replace the legacy -1 sentinel explicitly.
        self.scn.remove_light(self.ibl)
        self.scn.configure_from_model(dm)
        self.resources=F.ModelResources(self.ctx,dm)
        self.lights=F.ModelLights(self.scn,self.resources);self.rends=F.ModelRenderables(self.scn,self.resources)
        self.rends.set_options(mujoco.MjvOption())
        self.scn.add_light(self.ibl)
        self.ibl.set_intensity(LOOK['ibl_intensity']*float(np.mean(m.light_diffuse[0]))/.55)
        self.camera=mujoco.MjvCamera();self.mjscene=mujoco.MjvScene(m,maxgeom=1)
    def draw(self,m,d,cam,width,height):
        self.activate(m);F=self.F
        self.rends.update(d);self.lights.update(d)
        if not self.leds:
            for i in range(m.ngeom):
                if (m.geom(i).name or '').endswith('_led'):
                    r=self.rends.get_renderable(mujoco.mjtObj.mjOBJ_GEOM,i)
                    if r is not None:self.leds.append((i,r))
        for i,r in self.leds:
            r.set_material(F.Material(color=np.asarray(m.geom_rgba[i],np.float32),decor=True))
        self.camera.type=mujoco.mjtCamera.mjCAMERA_FIXED;self.camera.fixedcamid=m.camera(cam).id
        mujoco.mjv_updateCamera(m,d,self.camera,self.mjscene)
        a,b=self.mjscene.camera;pos=(np.asarray(a.pos)+np.asarray(b.pos))/2
        fw=float(a.frustum_width)
        if fw<=0:fw=(a.frustum_top-a.frustum_bottom)/2*width/height
        camera=F.Camera(pos=pos,forward=np.asarray(a.forward),up=np.asarray(a.up),frustum_center=float(a.frustum_center),frustum_width=fw,frustum_bottom=float(a.frustum_bottom),frustum_top=float(a.frustum_top),frustum_near=float(a.frustum_near),frustum_far=float(a.frustum_far))
        key=(width,height)
        if key not in self.targets:
            target=self.ctx.create_render_target(F.RenderTargetConfig(color_format=F.PixelFormat.PIXEL_FORMAT_RGB8));target.resize(width,height)
            buf=np.zeros((height,width,3),np.uint8);rd=F.ReadRequest();rd.target=target;rd.set_buffer(buf);self.targets[key]=(target,rd,buf)
        target,rd,buf=self.targets[key]
        rq=F.RenderRequest(scene=self.scn,camera=camera,target=target,draw_mode=F.DrawMode.DRAW_MODE_DEFAULT,post_processing=True,shadows=True,reflections=False)
        rq.viewport.left=0;rq.viewport.bottom=0;rq.viewport.width=width;rq.viewport.height=height
        self.ctx.wait_for_frame(self.ctx.render([rq],[rd]))
        if self.view is None:
            self._undither(width,height,True,True);self.ctx.wait_for_frame(self.ctx.render([rq],[rd]))
        return buf.copy()

    VIEW_SET_DITHERING = "_ZN8filament4View12setDitheringENS_9DitheringE"
    VIEW_GET_DITHERING = "_ZNK8filament4View12getDitheringEv"

    def _undither(self, width, height, shadows, post):
        lib = ctypes.CDLL(self.F.__file__)
        try:
            setd, getd = getattr(lib, self.VIEW_SET_DITHERING), getattr(lib, self.VIEW_GET_DITHERING)
        except AttributeError as exc:
            raise RenderError("renderer: MuJoCo's Filament module exports no View::setDithering: %s" % exc)
        setd.restype, setd.argtypes = None, [ctypes.c_void_p, ctypes.c_uint8]
        getd.restype, getd.argtypes = ctypes.c_uint8, [ctypes.c_void_p]
        want = (0, 0, width, height, 1, 1, int(shadows), 1, int(post))
        found, seen = set(), set()
        libc = ctypes.CDLL(None, use_errno=True)
        libc.write.restype, libc.write.argtypes = ctypes.c_ssize_t, [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        rfd, wfd = os.pipe()

        def read(addr, n):                             # write(2) from an unreadable address fails (EFAULT)
            k = libc.write(wfd, addr, n)
            return os.read(rfd, k) if k > 0 else None

        # Every pointer within three steps of the Scene object, breadth first: the pointers in the object's first 64
        # bytes, then the ones in the 512 bytes each of those points at, then once more. (A depth-first walk with one
        # set of visited pointers for all depths can miss the view: a block that it meets first at its last level,
        # through some other pointer, is then never read at the level where its own pointers still count. Seen once
        # in about a hundred process starts here, as a RenderError at the process's first image, and in
        # keyed_nut_peg_assembly, where the breadth-first search then found the view in 200 of 200 starts.)
        try:
            level = [(id(self.scn), 64)]
            for _depth in range(3):
                nxt = []
                for addr, n in level:
                    b = read(addr, n)
                    for (p,) in struct.iter_unpack("<Q", b[:len(b) // 8 * 8] if b else b""):
                        if p in seen or p < 0x10000 or p > 0x7fffffffffff or p % 8:
                            continue
                        seen.add(p)
                        v = None if p % 16 else read(p + 0x268, 0x4e)
                        if v and len(v) == 0x4e and struct.unpack_from("<iiII5B", v[:16] + v[0x49:0x4e]) == want:
                            found.add(p)
                        nxt.append((p, 512))
                level = nxt
        finally:
            os.close(rfd)
            os.close(wfd)
        if len(found) != 1:
            raise RenderError("renderer: cannot find the Filament view to switch its dithering off (%d candidates)"
                              % len(found))
        self.view = found.pop()
        setd(self.view, 0)                             # filament::View::Dithering::NONE
        if getd(self.view) != 0:
            raise RenderError("renderer: Filament's dithering did not switch off")

    def stop(self):
        if self.ctx is None:return
        self.rends=None;self.lights=None;self.resources=None;self.leds=[]
        self.targets.clear();self.scn.remove_light(self.ibl);self.ibl=None;self.tex=None
        self.scn=None;self.drawn=None;self.source=None;gc.collect();self.ctx=None

def _stop():
    if _WORKER is not None and _WORKER.pid==os.getpid() and not _WORKER.failed:
        try:_WORKER.call('stop')
        except Exception:pass
atexit.register(_stop)
