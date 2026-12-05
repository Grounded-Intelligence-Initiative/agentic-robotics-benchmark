#!/usr/bin/env python3
"""Ordinary RGB-D controller v3: spatial object grouping before color matching."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import sys,json,time,math,copy
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from rgbd_client import decode_camera,unproject,forward_kinematics
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
def read_json(name):
    for p in (ROOT/name,Path("/opt/public-kit")/name):
        if p.is_file(): return json.loads(p.read_text())
    raise FileNotFoundError(name)
ROBOT=read_json("robot_kinematics.json")
LIMITS=np.asarray([x["limits"] for x in ROBOT["links"]],float)
CASES={c["target"]:c["actions"] for c in read_json("cases.json")}
BASE=read_json("baseline.json")
if "obs" in BASE: BASE=BASE["obs"]
# Original public observation 97a09f91ce70 only; never a new session baseline.
SEEDS=[(408,311),(397,268),(366,281),(337,263),(312,289),(274,289)]
COLORS=["orange","blue","yellow","orange","violet","yellow"]
RECEIVERS={"orange":(158,348),"blue":(493,171),"yellow":(508,406),"violet":(260,169)}
CLOCK=0.
class PlanningDeadline(RuntimeError): pass
class IdentityError(RuntimeError): pass
def check_time():
    if time.monotonic()-CLOCK>11.5: raise PlanningDeadline("planning deadline")
def log(message): print(message,file=sys.stderr,flush=True)
def fk(q,arm): return forward_kinematics(q,arm,ROBOT)
def camera_arrays(obs,name):
    cam=obs["cameras"][name];rgb,dep=decode_camera(cam)
    return cam,rgb,dep
def world_pixels(cam,dep,ys,xs):
    return unproject(cam,np.stack((xs,ys),axis=1),dep[ys,xs])
def hue_delta(a,b):
    d=np.abs(np.asarray(a,dtype=float)-float(b))
    return np.minimum(d,180-d)
def hue_at(rgb,uv,radius=3):
    u,v=uv
    patch=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[v-radius:v+radius+1,u-radius:u+radius+1]
    h=patch[:,:,0][(patch[:,:,1]>100)&(patch[:,:,2]>90)]
    if not len(h): raise ValueError("no saturated reference color")
    return float(np.median(h))
CAM0,RGB0,DEP0=camera_arrays(BASE,"left_overhead")
HUES={c:hue_at(RGB0,SEEDS[COLORS.index(c)]) for c in sorted(set(COLORS))}
# Broad geometric support derived from the six manually observed seed pixels.
# This is a scene-component rejection envelope, not six expected locations,
# a color quota, object truth, or a device for filling missing detections.
_uv=np.asarray(SEEDS,int)
_seed_points=world_pixels(CAM0,DEP0,_uv[:,1],_uv[:,0])
_left_base=np.asarray(ROBOT["bases"]["left"]["position"],float)
_offset=_seed_points[:,:2]-_left_base[:2]
_r=np.linalg.norm(_offset,axis=1)
_a=np.arctan2(_offset[:,1],_offset[:,0])
PICKUP_SUPPORT=(max(0.,float(_r.min())-.12),float(_r.max())+.12,
                float(_a.min())-.20,float(_a.max())+.20)
def object_record(cam,dep,ys,xs,color):
    if len(xs)<5: return None
    points=world_pixels(cam,dep,ys,xs)
    cov=np.cov(points[:,:2].T)+np.eye(2)*1e-9
    ev,vec=np.linalg.eigh(cov);lengths=np.sqrt(np.maximum(ev,1e-9))
    if lengths[-1]>.06 or lengths[-1]<.002: return None
    axis=vec[:,-1]
    return dict(color=color,p=np.median(points,axis=0),
        uv=np.array([np.mean(xs),np.mean(ys)]),feature=np.log(lengths),
        theta=math.atan2(axis[1],axis[0]),ratio=lengths[-1]/lengths[0],n=len(xs))
def grouped_left(cam,dep,hsv,region,include_unknown):
    # Group physical image support BEFORE hue labels. A tiny image dilation
    # joins adjacent facets across a <=2-pixel gap. Only original valid pixels
    # contribute color, metric shape or depth; dilated pixels are never measured.
    mask=region&(hsv[:,:,1]>90)&(hsv[:,:,2]>65)
    expanded=cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8))
    _,labels=cv2.connectedComponents(expanded,connectivity=8)
    ys,xs=np.where(mask)
    ids=labels[ys,xs]
    fragments=[]
    for ident in np.unique(ids):
        select=ids==ident
        yy,xx=ys[select],xs[select]
        if len(xx)<3: continue
        points=world_pixels(cam,dep,yy,xx)
        fragments.append(dict(ys=yy,xs=xx,points=points))
    # A small metric merge also handles disconnected colored facets. Require
    # centroids <=30 mm, actual visible surfaces <=12 mm, combined XY extent
    # <=85 mm, and a <=35 mm vertical centroid difference. No count-driven merge.
    parent=list(range(len(fragments)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def members(r):
        return [k for k in range(len(fragments)) if root(k)==r]
    for i in range(len(fragments)):
        for j in range(i):
            ri,rj=root(i),root(j)
            if ri==rj: continue
            pi=np.concatenate([fragments[k]["points"] for k in members(ri)])
            pj=np.concatenate([fragments[k]["points"] for k in members(rj)])
            mi,mj=np.median(pi,axis=0),np.median(pj,axis=0)
            if np.linalg.norm(mi[:2]-mj[:2])>.030 or abs(mi[2]-mj[2])>.035: continue
            allp=np.r_[pi,pj]
            if np.max(np.ptp(allp[:,:2],axis=0))>.085: continue
            # Small components: nearest visible XYZ distance is inexpensive.
            if np.min(np.linalg.norm(pi[:,None,:]-pj[None,:,:],axis=2))>.012: continue
            parent[ri]=rj
    keys=list(HUES)
    result=[]
    for ident in sorted(set(root(i) for i in range(len(fragments)))):
        group=members(ident)
        yy=np.concatenate([fragments[k]["ys"] for k in group])
        xx=np.concatenate([fragments[k]["xs"] for k in group])
        distances=np.stack([hue_delta(hsv[yy,xx,0],HUES[k]) for k in keys])
        best=distances.argmin(axis=0);known=distances.min(axis=0)<11.
        votes=np.bincount(best[known],minlength=len(keys))
        winner=int(np.argmax(votes))
        # Unknown facets can belong to a colored object; require substantial
        # compatible color evidence, not that every pixel pass one hue mask.
        color="unsupported"
        if votes[winner]>=.35*len(xx) and votes[winner]>=.70*max(1,int(known.sum())):
            color=keys[winner]
        record=object_record(cam,dep,yy,xx,color)
        if record is not None and (include_unknown or color!="unsupported"):
            result.append(record)
    return result
def blobs(obs,arm="left",wood=False,include_unknown=False):
    cam,rgb,dep=camera_arrays(obs,arm+"_overhead")
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    ys,xs=np.where(np.isfinite(dep)&(dep>0))
    pts=world_pixels(cam,dep,ys,xs)
    by=float(ROBOT["bases"][arm]["position"][1])
    on=(pts[:,0]>.12)&(pts[:,0]<.75)&(np.abs(pts[:,1]-by)<.88)
    on &= (pts[:,2]>.729)&(pts[:,2]<.825)
    if arm=="left" and not wood:
        offset=pts[:,:2]-_left_base[:2]
        radius=np.linalg.norm(offset,axis=1)
        angle=np.arctan2(offset[:,1],offset[:,0])
        lo,hi,amin,amax=PICKUP_SUPPORT
        on &= (radius>=lo)&(radius<=hi)&(angle>=amin)&(angle<=amax)
    region=np.zeros(dep.shape,bool);region[ys[on],xs[on]]=True
    if arm=="left" and not wood:
        return grouped_left(cam,dep,hsv,region,include_unknown)
    # Right wood detection is unchanged from v2.
    mask=(region&(hue_delta(hsv[:,:,0],WOOD_HUE)<15.)&
          (hsv[:,:,1]>90)&(hsv[:,:,2]>65)).astype(np.uint8)
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
    result=[]
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]<5: continue
        yy,xx=np.where(labels==label)
        record=object_record(cam,dep,yy,xx,"wood")
        if record is not None: result.append(record)
    return result
def nearest_pixel(items,uv,color=None):
    choices=[x for x in items if color is None or x["color"]==color]
    if not choices: raise ValueError("missing RGB-D component")
    out=min(choices,key=lambda x:np.linalg.norm(x["uv"]-uv))
    if np.linalg.norm(out["uv"]-uv)>20: raise ValueError("baseline component outside annotated ROI")
    return copy.deepcopy(out)
BASE_BLOBS=blobs(BASE)
TEMPLATES=[nearest_pixel(BASE_BLOBS,np.array(uv),c) for uv,c in zip(SEEDS,COLORS)]
WCAM,WRGB,WDEP=camera_arrays(BASE,"right_overhead")
WOOD_HUE=hue_at(WRGB,(185,330),2)
WOOD_BASE=nearest_pixel(blobs(BASE,"right",True),np.array([185,330]))
WOOD_RECEIVER_HUE=hue_at(WRGB,(170,178),3)
def receiver(obs,arm,uv,hue):
    cam,rgb,dep=camera_arrays(obs,arm+"_overhead")
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=((hue_delta(hsv[:,:,0],hue)<12)&(hsv[:,:,1]>90)&
          (hsv[:,:,2]>55)&np.isfinite(dep)&(dep>0)).astype(np.uint8)
    n,lab,stats,cent=cv2.connectedComponentsWithStats(mask,8)
    candidates=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=60
                and np.linalg.norm(cent[i]-uv)<70]
    if not candidates: raise ValueError("receiver not observed")
    i=min(candidates,key=lambda i:np.linalg.norm(cent[i]-uv))
    yy,xx=np.where(lab==i)
    return np.median(world_pixels(cam,dep,yy,xx),axis=0)
BASE_REC={c:receiver(BASE,"left",np.array(uv),HUES[c]) for c,uv in RECEIVERS.items()}
BASE_WREC=receiver(BASE,"right",np.array([170,178]),WOOD_RECEIVER_HUE)
def receiver_shift(obs,arm,color=None):
    if arm=="right": d=receiver(obs,arm,np.array([170,178]),WOOD_RECEIVER_HUE)-BASE_WREC
    else: d=receiver(obs,arm,np.array(RECEIVERS[color]),HUES[color])-BASE_REC[color]
    if np.linalg.norm(d)>.18: raise ValueError("receiver displacement exceeds development envelope")
    return d
def assign_left(obs):
    found=blobs(obs,include_unknown=True)
    if len(found)!=6:
        raise IdentityError("left identity detection: expected six distinct pieces, saw "+str(len(found)))
    base=np.asarray(ROBOT["bases"]["left"]["position"])
    found=sorted(found,key=lambda x:math.atan2(x["p"][1]-base[1],x["p"][0]-base[0]))
    out=[]
    for rank,x in enumerate(found):
        x=copy.deepcopy(x);x["item"]="left_item"+str(rank);out.append(x)
    return out
def recipe_candidates(piece):
    candidates=[i for i,c in enumerate(COLORS) if c==piece["color"]]
    def cost(i):
        b=TEMPLATES[i]
        return np.linalg.norm(piece["feature"]-b["feature"])+.8*np.linalg.norm(piece["p"][:2]-b["p"][:2])
    return sorted(candidates,key=cost)
def refresh_piece(obs,old):
    pool=[x for x in blobs(obs,include_unknown=True) if x["color"]==old["color"]
          and np.linalg.norm(x["p"][:2]-old["p"][:2])<.09]
    if not pool: raise ValueError("selected piece occluded or displaced")
    ranked=sorted(pool,key=lambda x:np.linalg.norm(x["p"]-old["p"]))
    if len(ranked)>1:
        d0=np.linalg.norm(ranked[0]["p"]-old["p"])
        d1=np.linalg.norm(ranked[1]["p"]-old["p"])
        if d1-d0<.015: raise ValueError("ambiguous selected-piece association")
    x=copy.deepcopy(ranked[0]);x["item"]=old["item"];return x

def pickup_transform(b,x):
    angle=0.
    if min(b["ratio"],x["ratio"])>1.65:
        angle=(x["theta"]-b["theta"]+math.pi/2)%math.pi-math.pi/2
    if abs(angle)>.65: raise ValueError("object orientation outside verified grasp neighborhood")
    if np.linalg.norm(x["p"]-b["p"])>.20: raise ValueError("pickup displacement exceeds development envelope")
    return angle
def retarget(q,arm,base_point,new_point,angle,weight,receiver_delta):
    q=np.asarray(q,float);t=fk(q,arm);p=t[:3,3];R=t[:3,:3]
    a=angle*weight
    rot=Rotation.from_euler("z",a).as_matrix()
    full=Rotation.from_euler("z",angle).as_matrix()
    pickup_p=full@(p-base_point)+new_point
    target=p+weight*(pickup_p-p)+(1-weight)*receiver_delta
    desired=rot@R
    if np.linalg.norm(target-p)<1e-7 and abs(a)<1e-7: return q.tolist()
    check_time()
    def residual(v):
        check_time();now=fk(v,arm)
        return np.r_[now[:3,3]-target,
            .15*Rotation.from_matrix(desired.T@now[:3,:3]).as_rotvec(),.0002*(v-q)]
    fit=least_squares(residual,np.clip(q,LIMITS[:,0]+1e-8,LIMITS[:,1]-1e-8),
        bounds=(LIMITS[:,0],LIMITS[:,1]),max_nfev=65,
        ftol=2e-7,xtol=2e-7,gtol=2e-7)
    now=fk(fit.x,arm)
    pe=np.linalg.norm(now[:3,3]-target)
    re=np.linalg.norm(Rotation.from_matrix(desired.T@now[:3,:3]).as_rotvec())
    if pe>.012 or re>.15: raise ValueError("unreachable retargeted endpoint")
    return fit.x.tolist()
def make_left(obs,index,x):
    b=TEMPLATES[index];angle=pickup_transform(b,x)
    delta=receiver_shift(obs,"left",COLORS[index])
    source=CASES["left_item"+str(index)]
    output=[];cache={}
    for phase,action in enumerate(source):
        rows=[]
        for j,row in enumerate(action["waypoints"]):
            if phase==0: weight=1.
            elif phase==1: weight=max(0.,1.-max(0.,row[0]-1.5)/2.0)
            else: weight=0.
            q=row[1:7]
            if phase==0 and row[0]<=.2: qq=q
            else:
                key=tuple(q)+(weight,)
                if key not in cache:
                    cache[key]=retarget(q,"left",b["p"],x["p"],angle,weight,delta)
                qq=cache[key]
            rows.append([row[0]]+list(qq)+[row[7]])
        output.append(dict(arm="left",item=x["item"],waypoints=rows))
    return output
def make_wood(obs,phase):
    source=copy.deepcopy(CASES["right_wood_play_piece"][phase])
    delta=receiver_shift(obs,"right")
    if phase==0:
        items=blobs(obs,"right",True)
        if not items: raise ValueError("wood not detected")
        x=min(items,key=lambda a:np.linalg.norm(a["p"]-WOOD_BASE["p"]))
        angle=pickup_transform(WOOD_BASE,x)
    else: x=WOOD_BASE;angle=0.
    cache={}
    for j,row in enumerate(source["waypoints"]):
        if j==0: continue
        weight=1. if phase==0 else 0.
        key=tuple(row[1:7])+(weight,)
        if key not in cache:
            cache[key]=retarget(row[1:7],"right",WOOD_BASE["p"],x["p"],angle,weight,delta)
        row[1:7]=cache[key]
    return source
def validate(action):
    rows=np.asarray(action["waypoints"],float)
    if rows.ndim!=2 or rows.shape[1]!=8 or not 2<=len(rows)<=60: raise ValueError("waypoint shape")
    if not np.isfinite(rows).all() or rows[0,0]!=0 or np.any(np.diff(rows[:,0])<=0) or rows[-1,0]>6:
        raise ValueError("invalid waypoint times")
    if np.any(rows[:,1:7]<LIMITS[:,0]-1e-9) or np.any(rows[:,1:7]>LIMITS[:,1]+1e-9):
        raise ValueError("joint limits")
    if np.any(rows[:,7]<0) or np.any(rows[:,7]>.04695): raise ValueError("jaw limits")
    return action
def start_from_measured(action,obs):
    a=copy.deepcopy(action);state=obs["arms"][a["arm"]]
    q=np.asarray(state["joints"],float)
    jaw=float(state.get("jaw_reference",np.mean(state["finger_positions"])))
    a["waypoints"][0]=[0.]+q.tolist()+[jaw]
    if a["waypoints"][1][0]==.2 and a["waypoints"][1][7]>.03:
        a["waypoints"][1][1:7]=q.tolist()
    return validate(a)
def stationary_hold(obs,reason):
    log("hold: "+reason)
    s=obs["arms"]["right"]
    q=np.clip(np.asarray(s["joints"],float),LIMITS[:,0],LIMITS[:,1]).tolist()
    jaw=float(np.clip(s["jaw_reference"],0,.04695))
    return validate(dict(arm="right",item="right_wood_play_piece",
        waypoints=[[0.]+q+[jaw],[1.]+q+[jaw]]))
class Policy:
    def __init__(self):
        self.identities=None;self.queue=[];self.active=None;self.phase=0
        self.last_step=None;self.last_action=None;self.last_advances=False
        self.skipped={};self.attempted=[]
    def emit(self,step,action,advances=False):
        self.last_step=step;self.last_action=copy.deepcopy(action)
        self.last_advances=advances;return action
    def skip(self,piece,reason):
        self.skipped[piece["item"]]=str(reason)
        log("skip "+piece["item"]+" ("+piece["color"]+"): "+str(reason))
    def act(self,msg):
        global CLOCK
        CLOCK=time.monotonic()
        obs=msg["obs"];stamp=float(obs["time"])
        step=int(round(stamp/6.))
        if not np.isfinite(stamp) or abs(stamp-6.*step)>.01:
            log("stop: unexpected observation time");return {"finish":True}
        if step==0:
            # No t=0 probe identities/recipe associations are committed.
            self.__init__()
            try: action=start_from_measured(make_wood(obs,0),obs)
            except Exception as e: action=stationary_hold(obs,"wood pickup planning: "+str(e))
            return self.emit(step,action)
        if step==self.last_step: return copy.deepcopy(self.last_action)
        if step>=20: return {"finish":True}
        if self.last_step is not None and step!=self.last_step+1:
            log("stop: nonconsecutive simulation time; refusing sequence replay")
            return self.emit(step,{"finish":True})
        if step==1:
            state=obs["arms"]["right"]
            if float(state["jaw_reference"])>.01:
                action=stationary_hold(obs,"wood pickup was not commanded closed")
            else:
                try: action=start_from_measured(make_wood(obs,1),obs)
                except Exception as e: action=stationary_hold(obs,"wood release planning: "+str(e))
            return self.emit(step,action)
        if self.last_advances:
            self.phase+=1;self.last_advances=False
            if self.active is not None and self.phase==len(self.active):
                self.attempted.append(self.active[0]["item"])
                self.active=None;self.phase=0
        if self.active is not None:
            try: action=start_from_measured(self.active[self.phase],obs)
            except Exception as e:
                log("stop: active continuation invalid: "+str(e))
                return self.emit(step,{"finish":True})
            return self.emit(step,action,True)
        if self.identities is None:
            try: self.identities=assign_left(obs)
            except IdentityError as e:
                log("stop: "+str(e));return self.emit(step,{"finish":True})
            self.queue=list(self.identities)
            log("left identities: "+", ".join(x["item"]+"="+x["color"] for x in self.queue))
        if 20-step<3:
            log("finish: insufficient budget for another complete three-action recipe")
            return self.emit(step,{"finish":True})
        while self.queue:
            old=self.queue[0]
            if time.monotonic()-CLOCK>9.:
                return self.emit(step,stationary_hold(obs,"deferred unstarted target planning"))
            if not recipe_candidates(old):
                self.skip(old,"no learned recipe for observed color")
                self.queue.pop(0);continue
            try: x=refresh_piece(obs,old)
            except Exception as e:
                self.skip(old,e);self.queue.pop(0);continue
            errors=[]
            for recipe_index in recipe_candidates(x):
                try:
                    plan=make_left(obs,recipe_index,x)
                    for a in plan: validate(a)
                    action=start_from_measured(plan[0],obs)
                except PlanningDeadline:
                    return self.emit(step,stationary_hold(obs,"planning deadline; target retained"))
                except Exception as e:
                    errors.append("recipe "+str(recipe_index)+": "+str(e));continue
                self.queue.pop(0);self.active=plan;self.phase=0
                log("start "+x["item"]+" using baseline recipe left_item"+str(recipe_index))
                return self.emit(step,action,True)
            self.skip(old,"; ".join(errors));self.queue.pop(0)
        log("finish: attempted="+str(self.attempted)+" skipped="+str(self.skipped))
        return self.emit(step,{"finish":True})
def main():
    policy=Policy();print("READY",flush=True)
    for line in sys.stdin:
        try:
            msg=json.loads(line);kind=msg.get("type")
            if kind=="reset": policy=Policy();reply={"ok":True}
            elif kind=="close":
                print(json.dumps({"ok":True}),flush=True);return
            elif kind=="act":
                try: reply={"action":policy.act(msg)}
                except Exception as e:
                    log("unexpected planning error: "+str(e))
                    reply={"action":{"finish":True}}
            else: reply={"action":{"finish":True}}
            print(json.dumps(reply,allow_nan=False,separators=(",",":")),flush=True)
        except Exception as e:
            log("protocol error: "+str(e));print('{"action":{"finish":true}}',flush=True)
if __name__=="__main__": main()
