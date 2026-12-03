from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from fr3_ik import IKError, pose_matrix

class ManipulationError(RuntimeError):
    """The observed object or contact did not reach the requested configuration."""


UP=np.array([0.,0.,1.])
SIDES=('left','right')
SL={'left':slice(4,11),'right':slice(12,19)}
JAW={'left':11,'right':19}
def unit(v):return v/max(np.linalg.norm(v),1e-9)
def ease(x):return .5-.5*np.cos(np.pi*np.clip(x,0.,1.))
def rot(fromvec,tovec):
    a,b=unit(fromvec),unit(tovec);v=np.cross(a,b)
    return Rotation.from_rotvec(unit(v)*np.arctan2(np.linalg.norm(v),np.dot(a,b))).as_matrix()
def interp(a,b,f):
    out=a.copy();out[:3,3]+=f*(b[:3,3]-a[:3,3]);out[:3,:3]=Rotation.from_rotvec(f*Rotation.from_matrix(b[:3,:3]@a[:3,:3].T).as_rotvec()).as_matrix()@a[:3,:3]
    return out
def shift(p,xyz):
    g=p.copy();g[:3,3]+=xyz;return g
def rot2(yaw):
    c,s=np.cos(yaw),np.sin(yaw);return np.array([[c,-s],[s,c]])

class CurtainFrame:
    """Map floor manipulation into the curtain's observed initial horizontal frame."""

    def __init__(self, nominal_centers, observed_centers):
        nominal = np.asarray(nominal_centers)
        observed = np.asarray(observed_centers)
        a = nominal[0, :2] - nominal[-1, :2]
        b = observed[0, :2] - observed[-1, :2]
        self.yaw = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
        self.rotation = np.eye(3)
        self.rotation[:2, :2] = rot2(self.yaw)
        self.translation = observed.mean(axis=0) - self.rotation @ nominal.mean(axis=0)
        self.translation[2] = 0.
        self.from_world = pose_matrix(-self.rotation.T @ self.translation, self.rotation.T)

    def points(self, value):
        return (np.asarray(value) - self.translation) @ self.rotation

    def observation(self, obs):
        state = np.asarray(obs["robot_state"]).copy()
        state[:2] = self.rotation[:2, :2].T @ (state[:2] - self.translation[:2])
        state[2] = np.arctan2(np.sin(state[2] - self.yaw), np.cos(state[2] - self.yaw))
        objects = obs["privileged"]
        eyelets = objects["eyelets"]
        local_objects = {
            "rod": {"endpoints_world_m": self.points(objects["rod"]["endpoints_world_m"])},
            "eyelets": {"centers_world_m": self.points(eyelets["centers_world_m"]),
                        "normals_world": np.asarray(eyelets["normals_world"]) @ self.rotation},
            "cloth_hem": [{**patch, "points_world_m": self.points(patch["points_world_m"])}
                         for patch in objects["cloth_hem"]],
        }
        head = obs["cameras"]["head"]
        return {**obs, "robot_state": state, "privileged": local_objects,
                "cameras": {"head": {**head, "T_world_camera": self.from_world @ head["T_world_camera"]}}}

class Manipulate:
    def __init__(self,ik,reference,action,obs,floor_frame=None):
        self.floor_frame=floor_frame
        self.cadence=1.65 if floor_frame is not None else 1.
        self.anchors={};self.ik=ik;self.ref=reference;self.a=np.array(action).copy();self.update(obs)
        self.q={s:self.fb[sl].copy() for s,sl in SL.items()}
        self.i={s:self.a[sl]-self.q[s] for s,sl in SL.items()}
        self.bore_radius=.02032
        self.phase='begin'
        self.servos={}
        self.reference_step=None
    def update(self,obs):
        self.world_observation=obs
        if self.floor_frame is not None:
            obs=self.floor_frame.observation(obs)
        self.obs=obs;self.ik.observe(obs);self.fb=np.asarray(obs['robot_state'])
        p=obs['privileged'];self.rod=np.asarray(p['rod']['endpoints_world_m']);self.eyes=np.asarray(p['eyelets']['centers_world_m']);self.normals=np.asarray(p['eyelets']['normals_world'])
    def threaded_prefix(self):
        """Count consecutive alternating bores crossed by the measured finite shaft."""
        span = self.rod[1] - self.rod[0]
        length = np.linalg.norm(span)
        axis = span / length
        facing = self.normals @ axis
        offsets = np.einsum("ij,ij->i", self.eyes - self.rod[0], self.normals)
        travel = np.divide(offsets, facing, out=np.zeros_like(offsets), where=abs(facing) >= .2)
        miss = np.linalg.norm(self.rod[0] + travel[:, None] * axis - self.eyes, axis=1)
        valid = (abs(facing) >= .2) & (travel > 0.) & (travel < length) & (miss < self.bore_radius)
        ordered = np.flatnonzero(valid)
        ordered = ordered[np.argsort(travel[ordered])]
        count = 0
        for ring in ordered:
            if ring != count or (count and facing[ring] * facing[ring - 1] >= 0.):
                break
            count += 1
        return count

    def placement_center(self, axis_rotation):
        """Place all six rings inside the supports while leaving both rod ends overhanging."""
        goal = self.seats.mean(axis=0)
        lo, hi = np.sort(self.seats[:, 1])
        center = self.rod.mean(axis=0)
        rod = ((self.rod[:, :2] - center[:2]) @ axis_rotation.T)[:, 1] + goal[1]
        rings = ((self.eyes[:, :2] - center[:2]) @ axis_rotation.T)[:, 1] + goal[1]
        margin = .016
        min_shift = max(lo + margin - rings.min(), hi + margin - rod.max())
        max_shift = min(hi - margin - rings.max(), lo - margin - rod.min())
        if min_shift <= max_shift:
            shift = np.clip(0., min_shift, max_shift)
            goal[1] += shift
        return goal

    def seat_errors(self):
        """Return the shaft offset at the two support planes in world coordinates."""
        axis = self.rod[1] - self.rod[0]
        if abs(axis[1]) < .2:
            return np.full((2, 3), np.inf)
        fractions = (self.seats[:, 1] - self.rod[0, 1]) / axis[1]
        if np.any((fractions <= 0.) | (fractions >= 1.)):
            return np.full((2, 3), np.inf)
        return self.rod[0] + fractions[:, None] * axis - (self.seats + .006 * UP)

    def seated(self):
        error = self.seat_errors()
        return np.all(abs(error[:, 0]) < .009) and np.all(abs(error[:, 2]) < .003)

    def confirm_pair(self, first):
        for ring in (first, first + 1):
            if self.threaded_prefix() >= ring + 1:
                continue
            if self.threaded_prefix() < first:
                raise ManipulationError(f"A previously threaded ring slipped before ring {ring + 1}")
            yield from self.feed_eye(ring, .046 if ring % 2 else .023)
            if self.threaded_prefix() < ring + 1:
                raise ManipulationError(f"Ring {ring + 1} missed the shaft after realignment")

    def samples(self, count):
        """Sample nominal waypoints at the approach, contact, or settling cadence."""
        if self.cadence == 1.:
            return range(count)
        speed = self.cadence
        if ("wedge" in self.phase or "close" in self.phase
                or ("lower" in self.phase and self.phase.startswith(("one ", "two ", "five ")))):
            speed = 1.
        if self.phase.startswith(("thread ring", "insert")):
            speed = min(speed, 1.32)
        if any(word in self.phase for word in ("pause", "settle", "hold")):
            speed = 2.6
        size = max(1, round(count / speed))
        return (min(count - 1, int((i + 1) * count / size) - 1) for i in range(size))

    def together(self, right, left):
        """Advance both independent arm plans once per physical control step."""
        plans = [left, right]
        phases = ["", ""]
        while any(plan is not None for plan in plans):
            for i, plan in enumerate(plans):
                if plan is None:
                    continue
                self.phase = phases[i]
                if next(plan, None) is None:
                    plans[i] = None
                else:
                    phases[i] = self.phase
            if any(plan is not None for plan in plans):
                self.phase = phases[1] if plans[1] is not None else phases[0]
                yield self.a

    def tcp(self,s):return self.ik.tcp_pose(s)
    def servo(self,s,g=None,q=None,seed=None,restart=False,position_tol=.0045,rotation_tol=.108):
        if g is not None and s in self.anchors:self.anchors[s]=g.copy()
        if q is None:q=self.ik.solve(s,g,seed=self.q[s] if seed is None else seed,restart=restart,position_tol=position_tol,rotation_tol_rad=rotation_tol)
        self.q[s]=q.copy();sl=SL[s];err=q-self.fb[sl]
        self.servos[s]=(q.copy(),self.i[s].copy(),self.a[sl].copy())
        self.i[s]=np.clip(self.i[s]+np.where(abs(err)<.13,.13*err,0),-.14,.14)
        self.a[sl]+=np.clip(q+self.i[s]-self.a[sl],-.085,.085)
    def travel(self,name,side,g,steps,width=None,joint=False,seed=None):
        self.phase=name;start=self.tcp(side);w0=self.a[JAW[side]]
        if joint:
            qstart=self.fb[SL[side]].copy();qt=self.ik.solve(side,g,seed=self.q[side] if seed is None else seed,restart=True,position_tol=.002,rotation_tol_rad=.045)
        for k in self.samples(steps):
            f=ease((k+1)/steps)
            if joint:self.servo(side,q=qstart+f*(qt-qstart))
            else:self.servo(side,interp(start,g,f))
            if width is not None:self.a[JAW[side]]=w0+f*(width-w0)
            yield self.a
    def chassis(self,name,goal,steps):
        self.phase=name;start=self.fb[:3].copy()
        for k in self.samples(steps+90):
            f=ease((k+1)/(.78*steps));err=start+f*(goal-start)-self.fb[:3]
            self.a[:2]=rot2(-self.fb[2])@np.clip(2.8*err[:2],-.26,.26);self.a[2]=np.clip(2.8*err[2],-.42,.42)
            if k>=steps and np.linalg.norm(err[:2])<.003 and abs(err[2])<.011:break
            yield self.a
        self.a[:3]=0.
    def ready1(self):
        # Lift the open jaws before the lateral move so the bevel cannot push the parked rod.
        self.phase='clear the parked shaft'
        self.a[[11,19]]=.085;self.a[3]=.13
        for k in self.samples(20):yield self.a
        park=np.array([1.224,1.163,.053,-2.160,.318,3.732,-.972])
        q0=self.fb[4:11].copy()
        self.phase='park the left hand'
        for k in self.samples(36):
            self.a[4:11]=q0+ease((k+1)/36)*(park-q0)
            yield self.a
        yield from self.chassis('orient toward the hem',np.array([-.045,-.074,-1.334]),55)
        self.phase='lower carriage for scooping'
        for k in self.samples(23):
            self.a[3]=.13*(1-ease((k+1)/21));yield self.a
        self.q['left']=self.fb[4:11].copy();self.i['left']=self.a[4:11]-self.q['left']
    def fold(self,key,idx,resume=None,*,edge_depth=.014,track_rim=False):
        pair=key in ('one','two');anchor=self.eyes[idx:idx+(2 if pair else 1)].mean(0)
        template='one' if key=='two' else key
        pfx=template+'_lower'
        refidx={'one':0,'two':0,'five':4,'six':5}[key]
        refeyes=self.ref[pfx+'_rings'][0];x=refeyes[refidx:refidx+(2 if pair else 1)].mean(0)
        offset=anchor-x;offset[2]=0
        if key=='two':
            offset[0]-=.04
            hem=np.array(self.obs['privileged']['cloth_hem'][1]['points_world_m'])
            near=hem[np.abs(hem[:,0]-(anchor[0]-.02))<.019]
            if len(near):offset[1]=near[:,1].max()+.720-edge_depth
        targets=self.ref[pfx+'_right']
        seed=self.ref[key+'_lower_q'][-1,12:19]
        ab=shift(targets[-1],offset+[0,0,.125])
        aperture=.085 if template=='one' else .026
        if resume:
            pass
        elif pair:
            yield from self.travel('clear before scooping','right',shift(self.tcp('right'),.14*UP),29,.085)
        elif self.tcp('right')[2,3]<.095:
            self.phase='clear before scooping'
            self.a[19]=.085
            yield self.a
        if not resume:yield from self.travel(key+' approach','right',ab,74,aperture,True,seed)
        # Jaw closure follows the retreat of the lower pad as the linkage closes.
        phases=['lower','pause','wedge','close','settle']
        if pair:phases+=['lift','level-hold']
        if key=='one':phases+=['turn','turn-hold','slide','hold']
        bias=0.
        if resume:phases=phases[phases.index(resume):]
        for phase in phases:
            self.phase=key+' '+phase
            poses=self.ref[template+'_'+phase+'_right'];L=len(poses)
            if key=='two' and phase in ('lift','level-hold','turn','turn-hold'):
                # Reflect the demonstrated fold about the vertical plane through the grasp.
                S=np.diag([-1.,1.,1.]);origin=self.ref['one_settle_right'][-1];poses=poses.copy()
                for g in poses:
                    g[:3,3]=origin[:3,3]+S@(g[:3,3]-origin[:3,3])
                    g[:3,:3]=S@(g[:3,:3]@origin[:3,:3].T)@S@origin[:3,:3]
            if phase=='lower':
                g=shift(poses[-1],offset)
                yield from self.travel(self.phase,'right',g,36,aperture)
                continue
            n={'pause':32,'wedge':66,'close':34,'settle':12,'lift':36,'level-hold':9,'turn':58,'turn-hold':10,'slide':24,'hold':12}[phase]
            for k in self.samples(n):
                j=min(L-1,int((k+1)*L/n))
                g=shift(poses[j],offset)
                if not pair and phase in ('wedge','close','settle'):
                    delta=self.eyes[idx]-self.ref[template+'_'+phase+'_rings'][j,refidx]
                    g[:2,3]+=np.clip(delta[:2]-offset[:2],-.012,.012)
                if phase in ('pause','wedge'):
                    actual=self.tcp('right')
                    verts=self.ref['pad_vertices'][int(np.clip(round(self.fb[19]*1000),0,85))]
                    toe=(verts@actual[:3,:3].T)[:,2].min()+actual[2,3]
                    ahead=g[1,3]-actual[1,3]
                    gap=.00015+np.clip((-ahead-.003)*.06,0,.0014)
                    bias=np.clip(bias+np.clip(.65*(gap-toe),-.0004,.00055),-.005,.014)
                    g[2,3]+=bias
                if phase in ('close','settle'):
                    lift=.007 if template=='one' else .0007
                    g[2,3]+=lift+(bias-lift)*max(0.,1-3*(k+1)/n) if phase=='close' else lift
                if key=='six':
                    if phase=='wedge':
                        g[1,3]-=.005*ease((k+1)/n)
                    if phase in ('close','settle'):
                        normal=self.normals[idx];out=np.array([-.08,1.,0.]);out=unit(out-normal*(out@normal))
                        contact=self.eyes[idx]+.0235*out+.0005*normal
                        center=contact-g[:3,:3]@np.array([.0016,.0011,.0438])
                        weight=ease((k/n-.18)/.65) if phase=='close' else 1.
                        g[:3,3]+=weight*np.clip(center-g[:3,3],-.022,.022)
                if track_rim and phase in ('wedge','close','settle'):
                    normal=self.normals[idx]
                    forward=-g[:3,2]
                    edge=unit(forward-normal*(normal@forward))
                    pinch=self.eyes[idx]+.022*edge
                    wanted=pinch-g[:3,:3]@np.array([0.,.0015,.041])
                    correction=np.clip(wanted-g[:3,3],-.050,.050)
                    weight=1.
                    if phase=='wedge':
                        weight=.80*ease((k/n-.22)/.68)
                        correction[2]=np.clip(correction[2],-.002,.004)
                    g[:3,3]+=weight*correction
                self.servo('right',g)
                self.a[19]=aperture*(1-ease((k+1)/n)) if phase=='close' else aperture if phase in ('pause','wedge') else 0.
                yield self.a
    def grasp(self,frac=.5,height=.041,tilt=0):
        def target():
            a,b=self.rod;u=unit(b-a);down=-UP;y=unit(np.cross(UP,u))
            R=Rotation.from_rotvec(u*np.deg2rad(tilt)).as_matrix()@np.column_stack((np.cross(y,down),y,down))
            return pose_matrix(a+(b-a)*frac-height*R[:,2],R)
        seed=np.array([.06,1.17,.42,-2.35,2.49,2.25,-.93])
        yield from self.travel('left approaches shaft','left',shift(target(),.12*UP),55,.062,True,seed)
        self.phase='left descends onto shaft';start=self.tcp('left')
        for k in self.samples(47):
            g=target();f=ease((k+1)/34);self.servo('left',interp(start,g,f));self.a[11]=.062;yield self.a
        self.phase='left closes on shaft'
        for k in self.samples(40):
            self.servo('left',target());self.a[11]=.062*(1-ease((k+1)/30));yield self.a
        self.anchors['left']=self.tcp('left')
        if self.fb[11]<.003:
            raise ManipulationError('shaft escaped the left jaw while closing')
    def first_feed(self):
        self.anchors['right']=self.tcp('right')
        yield from self.grasp()
        g=self.tcp('left')
        yield from self.travel('lift unthreaded rod','left',shift(g,.09*UP),38,0.)
        return (yield from self.feed_pair(0))
    def feed_pair(self,idx):
        start=self.tcp('left');initial=self.rod.copy();R=start[:3,:3].copy()
        tip_local=R.T@(initial[1]-start[:3,3]);u_local=R.T@unit(initial[1]-initial[0])
        for phase,n in [('line up shaft',62),('thread both eyelets',78),('hold threaded shaft',12)]:
            self.phase=phase
            for k in self.samples(n):
                centers=self.eyes[idx:idx+2].copy();normals=self.normals[idx:idx+2]
                vy=UP[None,:]-normals*normals[:,2,None]
                vy/=np.maximum(np.linalg.norm(vy,axis=1)[:,None],1e-6)
                dz=centers[1,2]-centers[0,2]+.04*np.linalg.norm(centers[1,:2]-centers[0,:2])
                rise=np.clip(dz/max(.1,vy[:,2].sum()),-.010,.010)
                centers+=np.array([rise,-rise])[:,None]*vy
                u=unit(centers[1]-centers[0]);entry=centers[0]-.026*u
                f=ease((k+1)/(.90*n));tip=initial[1]*(1-f)+entry*f if phase=='line up shaft' else entry*(1-f)+(centers[1]+.045*u)*f if phase=='thread both eyelets' else centers[1]+.045*u
                axis=unit(unit(initial[1]-initial[0])*(1-f)+u*f) if phase=='line up shaft' else u
                h=self.tcp('left');meas=unit(self.rod[1]-self.rod[0]);tip_local=.92*tip_local+.08*(h[:3,:3].T@(self.rod[1]-h[:3,3]));u_local=unit(.92*u_local+.08*(h[:3,:3].T@meas))
                desired=rot(start[:3,:3]@u_local,axis)@start[:3,:3];v=Rotation.from_matrix(desired@R.T).as_rotvec();R=Rotation.from_rotvec(v*min(.48,.024/max(1e-7,np.linalg.norm(v)))).as_matrix()@R
                self.servo('left',pose_matrix(tip-R@tip_local,R))
                yield self.a
    def first(self):
        yield from self.ready1()
        yield from self.together(self.fold('one',0), self.grasp())
        self.anchors['right']=self.tcp('right')
        goal=shift(self.tcp('left'),.09*UP)
        yield from self.travel('lift unthreaded rod','left',goal,32,0.)
        if self.eyes[1,2]-self.eyes[0,2]>.012:
            yield from self.level_first_bores()
        yield from self.feed_pair(0)
        yield from self.confirm_pair(0)
    def release_hand(self,side,clear,steps=20):
        self.anchors.pop(side,None)
        g=self.tcp(side)
        yield from self.travel(side+' opens',side,g,15,.085)
        yield from self.travel(side+' withdraws',side,shift(g,np.asarray(clear)),steps,.085)
    def withdraw_middle_jaw(self):
        """Clear the ring strip before spreading the left fingers during handover."""
        self.anchors['right'] = self.tcp('right')
        self.anchors.pop('left', None)
        start = self.tcp('left')
        shaft = unit(self.rod[0] - self.rod[1])
        jaw = self.fb[11]
        self.phase = 'withdraw the left jaw from the threaded shaft'
        for k in range(44):
            open_fraction = ease((k + 1) / 12)
            retreat = ease((k - 3) / 35)
            self.a[11] = jaw + (.032 - jaw) * open_fraction
            target = shift(start, retreat * (.018 * shaft - .067 * start[:3, 2]))
            self.servo('left', target, position_tol=.008, rotation_tol=.12)
            yield self.a
        yield from self.release_hand('left', [.015, 0., .048], 18)

    def lay(self):
        yield from self.release_hand('right',[0,.03,.08])
        h=self.tcp('left');ends=self.rod.copy();u=unit(ends[1]-ends[0]);flat=unit(np.r_[u[:2],0])
        turn=Rotation.from_matrix(rot(u,flat)).as_rotvec();mid=ends.mean(0)
        self.phase='lower and level the threaded rod'
        for k in self.samples(62):
            f=ease((k+1)/54);R=Rotation.from_rotvec(f*turn).as_matrix();center=mid.copy();center[2]+=(.0105-mid[2])*f
            g=pose_matrix(center+R@(h[:3,3]-mid),R@h[:3,:3]);self.servo('left',g);yield self.a
        yield from self.release_hand('left',[0,0,.105])
    def reference_command(self,obs,k):
        # Nominal actuator feedforward plus tracking of the measured base and arm positions.
        target=self.ref['middle_positions'][k]
        measured=np.asarray(obs['robot_state'][:20])
        error=target-measured
        cmd=self.ref['middle_actions'][k].copy()
        cmd[:2]+=rot2(-measured[2])@np.clip(2.2*error[:2],-.17,.17)
        cmd[2]+=np.clip(2.2*np.arctan2(np.sin(error[2]),np.cos(error[2])),-.24,.24)
        cmd[3]+=.5*error[3]
        for side in SIDES:cmd[SL[side]]+=np.clip(.65*error[SL[side]],-.11,.11)
        return cmd
    def nominal_middle(self):
        self.anchors.clear()
        for k,phase in enumerate(self.ref['middle_phases'][:-1]):
            self.reference_step=k;self.phase=str(phase);self.a=self.reference_command(self.obs,k)
            yield self.a
        self.reference_step=None
        self.a=self.ref['middle_actions'][-1].copy()
        self.q={side:self.fb[sl].copy() for side,sl in SL.items()}
        self.i={side:self.a[sl]-self.q[side] for side,sl in SL.items()}
    def mid(self):
        yield from self.lay()
        goal=self.ref['two_pause_q'][0,:3].copy()
        goal[:2]+=self.eyes[2:4,:2].mean(0)-self.ref['two_pause_rings'][0,2:4,:2].mean(0)
        yield from self.chassis('move to second pair',goal,54)
        yield from self.together(self.fold('two',2),self.grasp(.48,.043,0))
        for depth in (.008, .003):
            if self.eyes[2:4,2].min() >= .024:
                break
            self.anchors['left']=self.tcp('left')
            yield from self.release_hand('right',[0,.065,.050],25)
            yield from self.fold('two',2,edge_depth=depth)
        if self.eyes[2:4,2].min() < .024:
            raise ManipulationError('The middle hem stayed on the floor after three scoops')
        yield from self.half_under()
        yield from self.confirm_pair(2)
    def present(self,key,steps=('lift','turn')):
        for step in steps:
            tag=key+'up_'+step;poses=self.ref[tag+'_right']
            start=self.tcp('right');inv=np.linalg.inv(poses[0]);self.phase='present '+key+' '+step
            n=26 if step=='lift' else 58
            for k in self.samples(n):
                g=start@inv@poses[min(len(poses)-1,(k+1)*len(poses)//n)]
                self.servo('right',g);yield self.a
    def support_reach(self):
        # Follow a held object with the chassis. Both wrists stay in world coordinates.
        h=self.tcp('left');u=unit(self.rod[1]-self.rod[0]);base=self.fb[:3].copy()
        for side in SIDES:self.anchors[side]=self.tcp(side)
        along=(base[:2]-h[:2,3])@u[:2]
        base[:2]+=np.clip(.095-along,0,.145)*u[:2]
        base[1]-=np.clip((base[1]-h[1,3])-.67,0,.048)
        yield from self.chassis('bring chassis under both wrists',base,30)
    def feed_eye(self,idx,depth):
        if idx>=4:yield from self.support_reach()
        h=self.tcp('left');initial=self.rod.copy();u0=unit(initial[1]-initial[0])
        R0=h[:3,:3].copy();R=R0.copy();local=R.T@(initial[1]-h[:3,3]);axis_local=R.T@u0
        for phase,n in [('aim',48)]:
            self.phase=f'{phase} ring {idx+1}';tip0=self.rod[1].copy()
            for k in self.samples(n):
                c=self.eyes[idx];f=ease((k+1)/(.80*n))
                zaxis=np.clip((c[2]-.012)/.781,-.05,.14)
                axis=unit(np.r_[unit(u0[:2]),zaxis])
                if phase=='aim':axis=unit((1-f)*u0+f*axis)
                des=(1-f)*tip0+f*(c+(-.026 if phase=='aim' else depth)*axis)
                hand=self.tcp('left');u=unit(self.rod[1]-self.rod[0])
                local=.94*local+.06*(hand[:3,:3].T@(self.rod[1]-hand[:3,3]))
                axis_local=unit(.94*axis_local+.06*(hand[:3,:3].T@u))
                want=rot(R0@axis_local,axis)@R0
                dv=Rotation.from_matrix(want@R.T).as_rotvec()
                R=Rotation.from_rotvec(dv*min(.45,.009/max(np.linalg.norm(dv),1e-8))).as_matrix()@R
                self.servo('left',pose_matrix(des-R@local,R));yield self.a
                bore=self.normals[idx];u=unit(self.rod[1]-self.rod[0]);cos=bore@u
                if phase=='pass' and abs(cos)>.22:
                    beyond=(self.rod[1]-self.eyes[idx])@bore/cos
                    radial=np.linalg.norm(self.rod[1]-beyond*u-self.eyes[idx])
                    if beyond>=depth-.004 and radial<.014:break
        # Guide the tip through the measured ring plane, advancing only while centered.
        self.phase=f'insert through ring {idx+1}'
        L=self.tcp('left');H=self.tcp('right');g=L.copy();right=H.copy();axis0=unit(self.rod[1]-self.rod[0])
        for k in self.samples(148):
            u=unit(self.rod[1]-self.rod[0]);v=self.eyes[idx]-self.rod[1];N=self.normals[idx];cs=N@u
            if abs(cs)<.18:raise ManipulationError(f'ring {idx+1} too flat, cosine {cs:.3f}')
            gap=v@N/cs;lat=v-u*(u@v);miss=np.linalg.norm(v-u*gap)
            if -gap>=depth-.004 and miss<.011:break
            speed=np.clip(.15*(gap+depth),-.0006,.0016*min(1,(k+1)/6))
            if gap>0 and miss>.005:speed=0.
            # Share the short final stroke between the shaft and the held end ring.
            share=.70 if idx==5 else .40 if idx>=4 or getattr(self,'direct',False) else 0.
            correction=np.clip(.22*lat,-.0008,.0008)
            g[:3,3]+=(1-share)*(speed*axis0+correction)
            self.servo('left',g)
            if share:
                right[:3,3]-=share*(speed*axis0+correction)
                self.servo('right',right)
            yield self.a
        else:raise ManipulationError(f'ring {idx+1} insertion stalled at gap {gap:.4f}, miss {miss:.4f}')
    def fifth(self):
        yield from self.together(self.release_hand('right',[0,.035,.077]),self.release_hand('left',[0,0,.095]))
        target=self.ref['five_pause_q'][0,:3].copy();a,b=self.rod;u=unit(b-a);c=.54*self.eyes[1]+.46*self.eyes[2]
        point=a+np.dot(c-a,u)*u
        target[:2]=point[:2]+.070*u[:2]+[0.,.663]
        yield from self.chassis('move to fifth ring',target,76)
        a,b=self.rod;u=unit(b-a);c=self.eyes[1]*.54+self.eyes[2]*.46;frac=np.clip((c-a)@u/np.linalg.norm(b-a),.19,.77)
        yield from self.together(self.fold('five',4),self.grasp(frac,.041,0))
        for attempt in range(3):
            if self.fb[19]>=.0015:
                yield from self.present('five', ('lift',))
                wrist=self.tcp('right')
                local=wrist[:3,:3].T@(self.eyes[4]-wrist[:3,3])
                if self.fb[19]>=.0015 and np.linalg.norm(local-[0.,.008,.060])<.022:
                    break
            if attempt==2:
                raise ManipulationError('Right jaw did not capture the fifth steel rim')
            if self.eyes[4, 2] > .026:
                # A lifted rim is already clear of the floor. A second floor scoop can
                # strike the loaded shaft and pull the preceding rings off.
                yield from self.recover_ring(4)
                return
            self.anchors['left']=self.tcp('left')
            yield from self.release_hand('right',[0,.060,.055],25)
            yield from self.fold('five',4,track_rim=True)
        self.cadence=1.4
        yield from self.support_reach()
        yield from self.thread_held_rim(4)
    def relax_last_fold(self):
        """Lower the held fifth rim toward its neighbor before pitching the shaft."""
        if self.eyes[4, 2] - self.eyes[5, 2] < .018:
            return
        self.phase = 'level the last two bores while retaining ring five'
        left, right = self.tcp('left'), self.tcp('right')
        heel, tip = self.rod.copy()
        shaft = unit(tip - heel)
        axis = unit(np.cross(shaft, UP))
        height = np.clip(self.eyes[5, 2] - self.eyes[4, 2], -.075, 0.)
        angle = height / np.linalg.norm(tip - heel)
        fifth = self.eyes[4].copy()
        for k in range(65):
            f = ease((k + 1) / 45)
            turn = Rotation.from_rotvec(axis * angle * f).as_matrix()
            goal = pose_matrix(heel + turn @ (left[:3, 3] - heel), turn @ left[:3, :3])
            self.servo('left', goal, position_tol=.012, rotation_tol=.17)
            self.servo('right', shift(right, heel + turn @ (fifth - heel) - fifth),
                       position_tol=.010, rotation_tol=.17)
            yield self.a
            if k >= 20 and abs(self.eyes[4, 2] - self.eyes[5, 2]) < .010:
                break

    def sixth(self):
        self.cadence=1.28
        # When the last bore hangs well below its neighbor, steering through both would
        # require a steep downward pitch. Take the exposed rim while the shaft is stable.
        if self.eyes[5, 2] > .047 and self.eyes[4, 2] - self.eyes[5, 2] > 1.5 * self.bore_radius:
            yield from self.recover_ring(5)
            return
        yield from self.stage_last_pitch()
        yield from self.advance_free_six()
        if self.threaded_prefix() == 5:
            yield from self.final_ring()
        if self.threaded_prefix() != 6:
            raise ManipulationError("The shaft has not passed all six alternating eyelets before handover")
    def last_grasp(self):
        self.anchors['right']=self.tcp('right')
        along=unit(self.rod[1]-self.rod[0]);base=self.fb[:3].copy();base[:2]+=.062*along[:2]
        yield from self.chassis('make room for the last regrasp',base,26)
        a,b=self.rod;u=unit(b-a);c=.64*self.eyes[2]+.36*self.eyes[3]
        frac=np.clip((c-a)@u/np.linalg.norm(b-a),.25,.78)
        yield from self.grasp(frac,.04,0)
        yield from self.release_hand('right',[0,.018,.036],14)
        yield from self.final_ring()
    def final_ring(self):
        self.anchors['left']=self.tcp('left')
        yield from self.fold('six',5)
        yield from self.present('six')
        yield from self.stand_six()
        yield from self.feed_eye(5,.050)
    def tip_up_for_handover(self):
        """Use both wrists to make gravity draw the rings away from the open shaft tip."""
        self.phase = 'tilt the threaded shaft up before opening the right jaw'
        initial = unit(self.rod[1] - self.rod[0])
        pitch = np.arcsin(np.clip(initial[2], -1., 1.))
        if pitch >= .080:
            return
        tip = self.rod[1].copy()
        rotation_axis = unit(np.cross(initial, UP))
        wrists = {side: self.tcp(side) for side in SIDES}
        lift = max(0., .115 - tip[2])
        pad = wrists['right'][:3, 3] + .042 * wrists['right'][:3, 2]
        held_rim = min(self.eyes[4:], key=lambda c: np.linalg.norm(c - pad)).copy()
        trim = 0.
        stable = 0
        for k in range(155):
            f = ease((k + 1) / 78)
            measured = unit(self.rod[1] - self.rod[0])
            expected_pitch = pitch + f * (.105 - pitch)
            error = expected_pitch - np.arcsin(np.clip(measured[2], -1., 1.))
            trim = np.clip(trim + np.clip(.12 * error, -.003, .003), -.15, .15)
            tilt = Rotation.from_rotvec(rotation_axis * (expected_pitch - pitch + trim)).as_matrix()
            for side in SIDES:
                wrist = wrists[side]
                goal = pose_matrix(tip + f * lift * UP + tilt @ (wrist[:3, 3] - tip),
                                   tilt @ wrist[:3, :3])
                if side == 'right':
                    # The right jaw grips steel on the shaft. It can keep its wrist roll as the shaft pitches.
                    goal[:3, 3] = tip + f * lift * UP + tilt @ (held_rim - tip) + wrist[:3, 3] - held_rim
                    goal[:3, :3] = wrist[:3, :3]
                try:
                    self.servo(side, goal, position_tol=.013, rotation_tol=.24)
                except IKError:
                    self.servo(side, interp(self.tcp(side), goal, .40), position_tol=.013, rotation_tol=.24)
            yield self.a
            stable = stable + 1 if measured[2] >= .060 and self.threaded_prefix() == 6 else 0
            if stable >= 8:
                return
        raise ManipulationError("The tip could not hold an upward pitch with six rings before handover")

    def close_exposed_end(self, side):
        reference=self.ref['rise_vertical_rod'][0]
        ref_axis=unit(reference[1]-reference[0]);ref_yaw=np.arctan2(ref_axis[1],ref_axis[0])
        def grasp_pose(height):
            axis=unit(self.rod[1]-self.rod[0]);yaw=np.arctan2(axis[1],axis[0])-ref_yaw
            A=Rotation.from_euler('z',yaw).as_matrix()
            i=SIDES.index(side);R=A@self.ref['top_stage-both_'+side][-1,:3,:3]
            return pose_matrix(self.rod[i]+(.020 if i==0 else -.018)*axis+height*UP,R)
        target=grasp_pose(.145);seed=self.ref['top_topdown-ready_q'][-1,SL[side]]
        yield from self.travel(side+' approaches the exposed shaft',side,target,60,.066,True,seed)
        H=self.tcp(side);self.phase=side+' descends to the exposed shaft'
        for k in range(46):
            g=grasp_pose(.042)
            self.servo(side,interp(H,g,ease((k+1)/37)),position_tol=.009,rotation_tol=.21)
            yield self.a
        self.phase=side+' closes on the exposed shaft'
        for k in range(28):
            self.servo(side,grasp_pose(.042),position_tol=.009,rotation_tol=.21)
            self.a[JAW[side]]=.066*(1-ease((k+1)/20));yield self.a
        tool = self.tcp(side)
        pad = tool[:3, 3] + .042 * tool[:3, 2]
        axis = unit(self.rod[1] - self.rod[0])
        projection = np.clip((pad - self.rod[0]) @ axis, 0., np.linalg.norm(self.rod[1] - self.rod[0]))
        if self.fb[JAW[side]] < .004 or np.linalg.norm(pad - self.rod[0] - projection * axis) > .014:
            raise ManipulationError(side+' missed the shaft during the handover')
        self.anchors[side]=self.tcp(side)

    def pickup(self):
        """Transfer support to the bare tip before changing the left grasp."""
        yield from self.tip_up_for_handover()
        self.anchors['left']=self.tcp('left')
        yield from self.release_hand('right',[0,.04,.09],25)
        # Transferring from a pinched rim to a bare shaft changes the contact loads.
        # Seed the new grasp from the measured posture and the current joint targets.
        self.cadence = 1.65
        for side, joints in SL.items():
            self.q[side] = self.fb[joints].copy()
            self.i[side] = np.clip(self.a[joints] - self.q[side], -.14, .14)
        self.anchors['left'] = self.tcp('left')
        yield from self.close_exposed_end('right')
        yield from self.withdraw_middle_jaw()
        yield from self.center_curtain()
        yield from self.grasp_other_end()

    def grasp_other_end(self):
        self.anchors['right'] = self.tcp('right')
        reference=self.ref['rise_vertical_rod'][0]
        ref_axis=unit(reference[1]-reference[0]);ref_yaw=np.arctan2(ref_axis[1],ref_axis[0])
        u=unit(self.rod[1]-self.rod[0]);yaw=np.arctan2(u[1],u[0])-ref_yaw
        b0=self.ref['rise_vertical_q'][0,:3];center=self.rod.mean(0)
        goal=np.r_[center[:2]+rot2(yaw)@(b0[:2]-reference.mean(0)[:2]),np.arctan2(np.sin(b0[2]+yaw),np.cos(b0[2]+yaw))]
        yield from self.chassis('position chassis between the two exposed ends',goal,95)
        yield from self.close_exposed_end('left')
        self.anchors.clear()
        self.phase='level the two shaft ends before raising the curtain'
        H=[self.tcp(s) for s in SIDES];ends=self.rod.copy()
        for k in range(38):
            for i,side in enumerate(SIDES):
                self.servo(side,shift(H[i],(.060-ends[i,2])*ease((k+1)/32)*UP),position_tol=.010,rotation_tol=.20)
            yield self.a
    def lift(self):
        """Move both measured grasp poses with a single rigid shaft transform."""
        base_pose = pose_matrix(np.r_[self.fb[:2], 0.], Rotation.from_euler('z', self.fb[2]).as_matrix())
        left = self.tcp('left')
        shaft_axis = unit(self.rod[1] - self.rod[0])
        jaw_axis = unit(left[:3, 2] - shaft_axis * (shaft_axis @ left[:3, 2]))
        shaft = pose_matrix(self.rod.mean(0), np.column_stack((np.cross(shaft_axis, jaw_axis), shaft_axis, jaw_axis)))
        actual = np.linalg.inv(base_pose) @ shaft
        nominal = self.ref['rise_vertical_shaft_in_base'][0]
        grasp = {side: np.linalg.inv(shaft) @ self.tcp(side) for side in SIDES}
        align = actual[:3, :3] @ nominal[:3, :3].T
        a, b = actual[:2, 1], nominal[:2, 1]
        yaw = np.arctan2(b[0] * a[1] - b[1] * a[0], b @ a)
        horizontal = Rotation.from_euler('z', yaw).as_matrix()
        self.anchors.clear()
        lost_contact = 0
        extension = 0.
        spans = [('rise_vertical', 55), ('out_forward', 66), ('turn_roll', 220), ('up_rise', 63), ('up_hold', 16)]
        for phase, steps in spans:
            self.phase = 'lift with the rod as a rigid body ' + phase
            encoders = self.ref[phase + '_q']
            poses = self.ref[phase + '_shaft_in_base']
            if phase == 'turn_roll':
                # Extending the load slightly before the turnover can keep joint six
                # off its stop. Check both real grasp transforms at the tight poses.
                self.a[:3] = 0.
                options = []
                for reach in (0., .055, .095, .13):
                    margin = np.inf
                    deviation = 0.
                    try:
                        for fraction in (.24, .35, .48, .60):
                            j = round(fraction * (len(poses) - 1))
                            center = actual[:3, 3] + horizontal @ (poses[j, :3, 3] - nominal[:3, 3])
                            probe = pose_matrix(center + [reach, 0., 0.], align @ poses[j, :3, :3])
                            for side in SIDES:
                                reference = encoders[j, SL[side]]
                                q = self.ik.solve(side, probe @ grasp[side], frame='base', seed=reference,
                                                  position_tol=.006, rotation_tol_rad=.09)
                                margin = min(margin, self.ik._bounds[side][1][5] - q[5])
                                deviation = max(deviation, np.max(abs(q - reference)))
                    except IKError:
                        pass
                    else:
                        options.append((min(.15, margin) - .12 * deviation - .1 * reach, reach))
                    yield self.a
                if not options:
                    raise ManipulationError('No reachable two-handed turnover for the measured grasps')
                extension = max(options)[1]
            previous = 0
            for k in range(steps):
                j = min(len(poses) - 1, (k + 1) * len(poses) // steps)
                sample = encoders[j]
                center = actual[:3, 3] + horizontal @ (poses[j, :3, 3] - nominal[:3, 3])
                # Track the measured carriage while it takes up the load of both arms.
                center[2] += np.clip(self.fb[3] - sample[3], -.035, .035)
                target = pose_matrix(center, align @ poses[j, :3, :3])
                self.a[3] = np.clip(sample[3] + .004, 0., .81)
                if phase in ('out_forward', 'turn_roll'):
                    velocity = (sample[:2] - encoders[previous, :2]) / .05
                    self.a[:2] = rot2(-sample[2]) @ velocity
                else:
                    self.a[:3] = 0.
                if phase == 'turn_roll':
                    fraction = (k + 1) / steps
                    target[0, 3] += extension * ease(fraction / .18) * ease((1. - fraction) / .28)
                joints = {s: self.ik.solve(s, target @ grasp[s], frame='base', seed=self.q[s],
                                           position_tol=.013, rotation_tol_rad=.20) for s in SIDES}
                span = self.rod[1] - self.rod[0]
                length = np.linalg.norm(span)
                axis = span / length
                distances = []
                for side in SIDES:
                    tool = self.tcp(side)
                    pad = tool[:3, 3] + .042 * tool[:3, 2]
                    along = np.clip((pad - self.rod[0]) @ axis, 0., length)
                    distances.append(float(np.linalg.norm(pad - self.rod[0] - along * axis)))
                lost_contact = lost_contact + 1 if max(distances) > .030 else 0
                if lost_contact >= 5:
                    raise ManipulationError(f"A jaw lost the shaft during the lift, distances {distances}")
                for side in SIDES:
                    self.servo(side, q=joints[side])
                yield self.a
                previous = j
    def install(self):
        self.floor_frame=None
        self.anchors.clear()
        self.update(self.world_observation)
        initial=self.fb[:3].copy();a,b=self.rod;v=unit(a-b)
        yaw=initial[2]+np.pi/2-np.arctan2(v[1],v[0]);yaw=initial[2]+np.arctan2(np.sin(yaw-initial[2]),np.cos(yaw-initial[2]))
        turn = rot2(yaw - initial[2])
        placement = self.placement_center(turn)
        offset = turn @ (self.rod.mean(0)[:2] - initial[:2])
        goal = np.r_[np.array([.045, placement[1]]) - offset, yaw]
        yield from self.chassis('turn to the window',goal,175)
        self.phase='raise above the bracket lips'
        poses={s:self.ik.tcp_pose(s,frame='base') for s in SIDES}
        dh=2.181-self.rod[:,2].mean()
        for k in self.samples(110):
            f=ease((k+1)/92)
            for s in SIDES:
                g=shift(poses[s],np.array([.11,0,dh])*f)
                qt=self.ik.solve(s,g,frame='base',seed=self.q[s],position_tol=.002,rotation_tol_rad=.04);self.servo(s,q=qt)
            yield self.a
        self.phase = 'align over both brackets'
        start = self.rod.mean(axis=0)
        for k in range(220):
            axis = unit(self.rod[0] - self.rod[1])
            target = start[:2] + ease((k + 1) / 85) * (placement[:2] - start[:2])
            error = target - self.rod.mean(axis=0)[:2]
            yaw = np.arctan2(axis[0], axis[1])
            self.a[:2] = rot2(-self.fb[2]) @ np.clip(2. * error, -.22, .22)
            self.a[2] = np.clip(1.7 * yaw, -.17, .17)
            yield self.a
            if k >= 85 and np.linalg.norm(error) < .008 and abs(yaw) < .020:
                break

        self.a[:3] = 0.
        self.phase = 'lower into the bracket seats'
        start = self.rod.mean(axis=0)
        poses = {side: self.tcp(side) for side in SIDES}
        offsets = {side: np.zeros(3) for side in SIDES}
        seated_center = placement + .006 * UP
        settled = 0
        for k in range(200):
            target = start + ease((k + 1) / 65) * (seated_center - start)
            for side in SIDES:
                end = self.rod[np.argmin(abs(self.rod[:, 1] - poses[side][1, 3]))]
                error = target - end
                error[1] = target[1] - self.rod.mean(axis=0)[1]
                offsets[side] = np.clip(offsets[side] + np.clip(.16 * error, -.00065, .00065), -.035, .035)
                self.servo(side, shift(poses[side], target - start + offsets[side]),
                           position_tol=.010, rotation_tol=.18)
            yield self.a
            settled = settled + 1 if self.seated() else 0
            if settled >= 8:
                break
        else:
            raise ManipulationError(f"Rod failed to seat over both supports, errors in metres {self.seat_errors().tolist()}")
        yield from self.leave_brackets()
    def leave_brackets(self):
        self.phase='open both grippers and retreat'
        self.anchors.clear()
        base=self.fb[:2].copy();q=self.fb[:20].copy()
        for k in self.samples(115):
            self.a[[11,19]] = .033 * ease((k + 1) / 14) + .052 * ease((k - 38) / 23)
            self.a[3] = q[3] - .12 * ease((k - 9) / 35)
            for side in SIDES:self.servo(side,q=q[SL[side]])
            target=base+ease((k-26)/67)*np.array([-.34,.31]);self.a[:2]=rot2(-self.fb[2])@np.clip(2*(target-self.fb[:2]),-.23,.23)
            yield self.a
        self.a[:3]=0.

    def foldmid(self):
        yield from self.fold('two',2)
        yield from self.half_under()
    def foldfirst(self):
        yield from self.fold('one',0)
        yield from self.first_feed()

    def hold_other_hand(self):
        for side, goal in list(self.anchors.items()):
            if side not in self.servos:
                self.servo(side, g=goal, position_tol=0.009, rotation_tol=0.2)

    def repeat(self,obs):
        if self.floor_frame is not None:
            obs=self.floor_frame.observation(obs)
        if self.reference_step is not None:
            return self.reference_command(obs,self.reference_step)
        # Sample the same planned setpoints against the newest encoder readings.
        action=self.a.copy()
        fb=np.asarray(obs['robot_state'])
        for side,(target,previous_integral,previous_command) in self.servos.items():
            sl=SL[side];err=target-fb[sl]
            integral=np.clip(previous_integral+np.where(abs(err)<.13,.13*err,0),-.14,.14)
            action[sl]=previous_command+np.clip(target+integral-previous_command,-.085,.085)
        return action
    def make_room_for_open_wrist(self, ring):
        """Move the base with the left jaw supporting the shaft when the open wrist is at its limit."""
        left, right = (self.tcp(side) for side in SIDES)
        above = right.copy()
        above[2, 3] = max(right[2, 3] + .045, self.rod[:, 2].max() + .10, self.eyes[ring, 2] + .10)
        options = []
        self.phase = 'find clearance to regrasp the rim'
        for dy in (-.06, .0, .06):
            for dx in (-.09, -.045, .0, .045, .09):
                if dx == dy == 0.:
                    continue
                delta = np.array([dx, dy, 0.])
                margin = 1.
                try:
                    for side, pose in (('right', above), ('right', right), ('left', left)):
                        joints = self.ik.solve(side, shift(pose, -delta), seed=self.q[side],
                                               position_tol=.007, rotation_tol_rad=.13)
                        lo, hi = self.ik._bounds[side]
                        margin = min(margin, np.min(np.minimum(joints - lo, hi - joints) / (hi - lo)))
                except IKError:
                    continue
                options.append((min(margin, .08) - .20 * np.linalg.norm(delta), dx, dy))
            yield self.a
        if not options:
            raise ManipulationError(f"No base position gives the open wrist clearance at ring {ring + 1}")
        _, dx, dy = max(options)
        self.anchors.update(left=left, right=right)
        goal = self.fb[:3].copy()
        goal[:2] += [dx, dy]
        yield from self.chassis('give the open wrist room while supporting the shaft', goal, 35)
        self.anchors.pop('right')

    def pinch_raised_rim(self, ring):
        """Approach exposed steel radially and close across the measured rim plane."""
        normal = unit(self.normals[ring])
        shaft = self.rod[1] - self.rod[0]
        axis = unit(shaft)
        lift = max(self.tcp('right')[2, 3] + .045, self.rod[:, 2].max() + .10, self.eyes[ring, 2] + .10)
        above = self.tcp('right')
        above[2, 3] = lift
        yield from self.travel('clear the shaft before approaching the raised rim', 'right', above, 34, .040)
        pair = ring // 2
        hem = np.mean(self.obs['privileged']['cloth_hem'][pair]['points_world_m'], axis=0)
        centers = self.eyes[2 * pair:2 * pair + 2].mean(axis=0)
        exterior = unit(np.r_[hem[:2] - centers[:2], 0.])
        options = []
        for outward in (exterior + .5 * UP, axis + .5 * UP, axis + UP, axis + [0., 1., .2],
                        [0., 1., .4], [0., 1., 1.], [0., .3, 1.], [1., .8, .5], [-1., .8, .5]):
            outward = np.asarray(outward)
            direction = unit(outward - normal * (normal @ outward))
            if direction @ exterior < .12:
                continue
            for side in (-1., 1.):
                y, z = side * normal, -direction
                rotation = np.column_stack((np.cross(y, z), y, z))
                point = self.eyes[ring] - .064 * z
                before = pose_matrix(point - .036 * z, rotation)
                try:
                    q = self.ik.solve('right', before, seed=self.q['right'], position_tol=.004, rotation_tol_rad=.08)
                    self.ik.solve('right', pose_matrix(point, rotation), seed=q,
                                  position_tol=.004, rotation_tol_rad=.08)
                except IKError:
                    continue
                clearance = np.inf
                floor_clearance = np.inf
                for distance in (.100, .080, .064):
                    tcp = self.eyes[ring] - distance * z
                    vertices = self.ref['wrist_hull'] @ rotation.T + tcp
                    floor_clearance = min(floor_clearance, vertices[:, 2].min())
                    axial = np.clip((vertices - self.rod[0]) @ axis, 0., np.linalg.norm(shaft))
                    along_rod = self.rod[0] + axial[:, None] * axis
                    clearance = min(clearance, np.linalg.norm(vertices - along_rod, axis=1).min())
                if clearance < .012 or floor_clearance < .002:
                    continue
                cost = np.linalg.norm(q - self.q['right']) + 45. * max(0., .045 - clearance)
                options.append((cost, rotation))
        if not options:
            raise ManipulationError(f"No side approach can reach the exposed rim of ring {ring + 1}")
        rotation = min(options, key=lambda item: item[0])[1]
        normal_sign = np.sign(rotation[:, 1] @ self.normals[ring])
        self.anchors.pop('right', None)
        above = pose_matrix(self.eyes[ring] - .100 * rotation[:, 2], rotation)
        above[2, 3] = max(above[2, 3], lift)
        yield from self.travel('orient beyond the bare shaft tip', 'right', above, 46, .039)
        for phase, count, distance, opening in (('approach', 36, .100, .039),
                                                ('straddle', 38, .064, .030),
                                                ('close', 32, .064, 0.)):
            self.phase = f'{phase} the exposed edge of ring {ring + 1}'
            start = self.tcp('right')
            width = self.fb[19]
            for k in range(count):
                f = ease((k + 1) / (.8 * count))
                # Once the fifth rim is released, the last fold can rotate during approach.
                # Keep the open fingers on either side of the current steel plane.
                normal = normal_sign * unit(self.normals[ring])
                if self.fb[19] > .010 and rotation[:, 1] @ normal < np.cos(.12):
                    turn = Rotation.from_matrix(rot(rotation[:, 1], normal)).as_rotvec()
                    rotation = Rotation.from_rotvec(turn * min(1., .033 / max(1e-9, np.linalg.norm(turn)))).as_matrix() @ rotation
                target = pose_matrix(self.eyes[ring] - distance * rotation[:, 2], rotation)
                self.servo('right', interp(start, target, f), position_tol=.007, rotation_tol=.12)
                self.a[19] = width + f * (opening - width)
                yield self.a
    def confirm_rim_grasp(self, ring):
        self.phase = f'check that ring {ring + 1} moves with the closed jaw'
        wrist = self.tcp('right')
        center = self.eyes[ring].copy()
        for k in range(27):
            self.servo('right', shift(wrist, .006 * ease((k + 1) / 20) * UP),
                       position_tol=.005, rotation_tol=.12)
            yield self.a
        moved = self.tcp('right')[:3, 3] - wrist[:3, 3]
        ring_travel = self.eyes[ring] - center
        if moved[2] < .003 or ring_travel[2] < .55 * moved[2] or np.linalg.norm(moved - ring_travel) > .004:
            raise ManipulationError(f"Ring {ring + 1} did not follow the closed right jaw")
        self.anchors['right'] = self.tcp('right')

    def recover_ring(self, ring):
        """Keep the rod in the left jaw and present one measured steel rim again."""
        axis = unit(self.rod[1] - self.rod[0])
        tip = self.rod[1].copy()
        clearance = (self.eyes[ring] - tip) @ axis
        if clearance < .025:
            back = .030 - clearance
            if ring:
                retained = (tip - self.eyes[ring - 1]) @ axis - .022
                back = np.clip(back, 0., max(0., retained))
            self.anchors['right'] = self.tcp('right')
            start = self.tcp('left')
            self.phase = f'clear the shaft tip before reorienting ring {ring + 1}'
            for k in range(40):
                self.servo('left', shift(start, -back * ease((k + 1) / 34) * axis),
                           position_tol=.009, rotation_tol=.14)
                yield self.a
        self.anchors['left'] = self.tcp('left')
        try:
            yield from self.release_hand('right', [0., .035, .065], 25)
        except IKError:
            if self.fb[19] < .060:
                raise
            yield from self.make_room_for_open_wrist(ring)
        if self.fb[11] < .003:
            a, b = self.rod
            point = self.eyes[max(0, ring - 2)]
            fraction = np.clip((point - a) @ (b - a) / np.dot(b - a, b - a), .20, .70)
            yield from self.grasp(fraction, .041)
        key = 'six' if ring % 2 else 'five'
        raised = self.eyes[ring, 2] > .026
        if raised:
            yield from self.pinch_raised_rim(ring)
        else:
            yield from self.fold(key, ring, track_rim=True)
        yield from self.confirm_rim_grasp(ring)
        if not raised:
            yield from self.present(key)
        if key == 'six' and not raised:
            yield from self.stand_six(ring)
        self.anchors['right'] = self.tcp('right')
        if ring % 2 and not raised:
            yield from self.feed_eye(ring, .052)
        else:
            yield from self.thread_held_rim(ring)

    def sequence(self):
        for target, stage in ((2, self.first), (4, self.mid), (5, self.fifth), (6, self.sixth)):
            try:
                yield from stage()
            except (ManipulationError, IKError) as error:
                failure = str(error)
            else:
                failure = "the shaft slipped out of the measured bore"
            attempts = {}
            while True:
                first_missing = self.threaded_prefix()
                if first_missing >= target:
                    break
                tries = attempts.get(first_missing, 0)
                if tries >= 2:
                    raise ManipulationError(f"Could not retain ring {first_missing + 1}: {failure}")
                attempts[first_missing] = tries + 1
                try:
                    yield from self.recover_ring(first_missing)
                except (ManipulationError, IKError) as error:
                    failure = str(error)
        yield from self.pickup()
        yield from self.lift()
        yield from self.install()
        self.phase = 'settle on both supports'
        stable = 0
        for _ in range(140):
            yield self.a
            between = np.all((self.eyes[:, 1] > self.seats[:, 1].min() + .005) &
                             (self.eyes[:, 1] < self.seats[:, 1].max() - .005))
            clear = self.fb[11] > .065 and self.fb[19] > .065
            complete = clear and between and self.seated() and self.threaded_prefix() == 6
            stable = stable + 1 if complete else 0
            if stable == 40:
                break
        else:
            raise ManipulationError(f"Released rod did not settle with six rings between the supports "
                                    f"(threaded={self.threaded_prefix()}, seated={self.seated()}, between={between})")
        self.phase = 'installed'
        while True:
            yield self.a

    def midgrip(self):
        yield from self.grasp(.48,.043,0)
        yield from self.foldmid()
    def foldfive(self):
        yield from self.fold('five',4)
        yield from self.present('five')
        yield from self.feed_eye(4,.029)

    def center_curtain(self):
        """Slide the bare shaft with the right hand after the left jaw clears the ring strip."""
        self.phase = 'center the curtain on the shaft'
        axis = unit(self.rod[1] - self.rod[0])
        flat = unit(np.r_[axis[:2], 0.])
        tip = self.rod[1].copy()
        wrist = self.tcp('right')
        arm_to_tip = wrist[:3, :3].T @ (tip - wrist[:3, 3])
        clearance = .5 * (np.linalg.norm(self.rod[1] - self.rod[0]) - np.ptp(self.seats[:, 1])) + .034
        travel = 0.
        good = 0
        for k in range(145):
            u = unit(self.rod[1] - self.rod[0])
            exposed = (self.rod[1] - self.eyes[5]) @ u
            good = good + 1 if exposed >= clearance and self.threaded_prefix() == 6 else 0
            if good >= 5:
                return
            if k >= 12:
                travel = np.clip(travel + np.clip(.12 * (clearance + .005 - exposed), -.0006, .0012), -.012, .125)
            raise_by = .022 * ease((k + 1) / 30)
            rotation = Rotation.from_rotvec(unit(np.cross(flat, UP)) * raise_by / .78).as_matrix() @ wrist[:3, :3]
            target = tip + travel * flat + raise_by * UP - rotation @ arm_to_tip
            self.servo('right', pose_matrix(target, rotation), position_tol=.011, rotation_tol=.18)
            yield self.a
        # The preferred overhang gives room for transport. A shorter overhang
        # also works when a lateral placement keeps every rim inside both seats.
        axis = unit(self.rod[1] - self.rod[0])
        length = np.linalg.norm(self.rod[1] - self.rod[0])
        span = np.ptp(self.seats[:, 1])
        along = (self.rod[1] - self.eyes) @ axis
        margin = .016
        low = max(margin, along.max() - span + margin)
        high = min(along.min() - margin, length - span - margin)
        if self.threaded_prefix() == 6 and high - low >= .008:
            return
        raise ManipulationError(f"Ring six has only {exposed:.3f} m of shaft available at the end grasp")

    def finishfive(self):
        self.anchors['right']=self.tcp('right')
        yield from self.feed_eye(4,.029)

    def stand_six(self,idx=5):
        self.phase='align the sixth bore with the shaft'
        C=self.eyes[idx].copy();N=self.normals[idx].copy();H=self.tcp('right');u=unit(self.rod[1]-self.rod[0])
        axis=unit(np.r_[u[:2],.10]);vec=Rotation.from_matrix(rot(N,axis)).as_rotvec()
        dst=self.rod[1]+.033*axis;dst[:2]=C[:2]+np.clip(dst[:2]-C[:2],-.055,.055);dst[2]=max(.036,min(.060,dst[2]))
        correction=np.zeros(3)
        for k in range(85):
            f=ease((k+1)/74);T=Rotation.from_rotvec(f*vec).as_matrix()
            T=Rotation.from_rotvec(np.deg2rad(-45)*f*(T@N)).as_matrix()@T
            wanted=C+f*(dst-C);wanted[2]=max(wanted[2],.003+.032*np.sqrt(max(0.,1-(T@N)[2]**2)))
            correction=np.clip(correction+np.clip(.05*(wanted-self.eyes[idx]),-.0003,.0003),-.012,.012)
            goal=pose_matrix(wanted+T@(H[:3,3]-C)+correction,T@H[:3,:3])
            self.servo('right',goal);yield self.a
        self.anchors['right']=self.tcp('right')

    def direct34(self):
        self.direct=True
        for idx,key,depth in [(2,'five',.027),(3,'six',.058)]:
            yield from self.fold(key,idx)
            yield from self.present(key)
            if key=='six':yield from self.stand_six(idx)
            self.anchors['right']=self.tcp('right')
            yield from self.feed_eye(idx,depth)
            if idx==2:yield from self.release_hand('right',[0,.035,.065],22)
    def halfmid(self):
        self.phase='form middle passage';start=self.tcp('right');S=np.diag([-1.,1.,1.])
        curve=self.ref['one_turn_right'];first=curve[0].copy()
        for k in range(38):
            g=start.copy();ref=curve[int(.54*(len(curve)-1)*ease((k+1)/31))]
            g[:3,:3]=(S@(ref[:3,:3]@first[:3,:3].T)@S)@start[:3,:3]
            g[:3,3]+=S@(ref[:3,3]-first[:3,3])
            self.servo('right',g);yield self.a
        self.anchors['right']=g.copy()
        yield from self.feed_eye(2,.023)
        yield from self.feed_eye(3,.060)

    def fourth_direct(self):
        yield from self.fold('six',3)
        yield from self.present('six')
        yield from self.stand_six(3)
        self.direct=True
        self.anchors['right']=self.tcp('right')
        yield from self.feed_eye(3,.06)
    def gather_mid(self):
        self.phase='gather middle fold against the rod'
        start=self.tcp('right');delta=self.rod[1]-self.eyes[2]
        goal=shift(start,np.array([.051,-.005,-.010]))
        yield from self.travel(self.phase,'right',goal,28,0.)
        self.anchors['right']=goal
        yield from self.feed_eye(2,.023)
        yield from self.feed_eye(3,.060)

    def fold_first_mid(self):
        self.anchors['left']=self.tcp('left')
        yield from self.fold('one',2)
        self.anchors['right']=self.tcp('right')
        yield from self.feed_eye(2,.025)
        yield from self.feed_eye(3,.058)
    def fixed_bore3(self):
        tip = self.rod[1].copy()
        rise = self.eyes[2, 2] - tip[2]
        axis = unit(self.rod[1] - self.rod[0])
        projected_radius = self.bore_radius * np.min(np.abs(self.normals[2:4] @ axis))
        # A 6 mm shaft radius needs clearance on both sides of the folded passage.
        if rise > .035 and projected_radius < .006 + .003:
            # Lift behind the entry plane first. A diagonal lift can push the fold onto the wrong face.
            self.phase = 'raise the rod tip clear of the middle fold'
            self.anchors['right'] = self.tcp('right')
            hand = self.tcp('left')
            travel = np.clip(rise - .005, 0., .095) * UP - .007 * axis
            trim = np.zeros(3)
            for k in range(62):
                f = ease((k + 1) / 52)
                desired = tip + f * travel
                trim = np.clip(trim + .06 * (desired - self.rod[1]), -.012, .012)
                self.servo('left', shift(hand, f * travel + trim), position_tol=.008, rotation_tol=.13)
                yield self.a
        self.phase='thread ring three from below the fold'
        H=self.tcp('left');R0=H[:3,:3];u=unit(self.rod[1]-self.rod[0])
        C=self.eyes[2].copy();N=self.normals[2].copy();tip0=self.rod[1].copy();right=self.tcp('right')
        axis=u.copy();axis[2]=.035;axis=unit(axis);R=rot(u,axis)@R0;loc=R0.T@(tip0-H[:3,3]);delta=np.zeros(3)
        for k in self.samples(110):
            f=ease((k+1)/38);progress=ease((k-8)/80);now=self.eyes[2];n=self.normals[2]
            # Lift the fabric on the leading side if the already threaded rings tension it.
            delta[0]=np.clip(delta[0]+np.clip(.002*(n@axis+.47),-.00045,.0009),-.006,.054)
            delta[2]=np.clip(delta[2]+np.clip(.08*(now[2]-.050),-.0004,.0004),-.012,.018)
            self.servo('right',shift(right,np.array([delta[0],0.,delta[2]])))
            side=unit(UP-n*n[2]);center=now-.009*side
            des=(1-f)*tip0+f*(center+(-.028+.065*progress)*axis)
            goal=interp(H,pose_matrix(des-R@loc,R),f)
            self.servo('left',goal);yield self.a
        yield from self.finish_middle_pair()

    def finish_middle_pair(self):
        self.anchors['right'] = self.tcp('right')
        if self.threaded_prefix() < 3:
            yield from self.feed_eye(2, .032)
            if self.threaded_prefix() < 3:
                raise ManipulationError("Third ring was still off the shaft after alignment")
        yield from self.feed_eye(3, .060)

    def deeper3(self):
        self.anchors['right']=self.tcp('right')
        self.direct=True
        yield from self.feed_eye(2,.060)
        self.anchors['left']=self.tcp('left')
        yield from self.release_hand('right',[0,.025,.042],15)
        yield from self.fourth_direct()

    def half_under(self):
        self.phase='form middle passage';start=self.tcp('right');S=np.diag([-1.,1.,1.])
        curve=self.ref['one_turn_right'];first=curve[0].copy()
        for k in self.samples(38):
            g=start.copy();ref=curve[int(.54*(len(curve)-1)*ease((k+1)/31))]
            g[:3,:3]=(S@(ref[:3,:3]@first[:3,:3].T)@S)@start[:3,:3]
            g[:3,3]+=S@(ref[:3,3]-first[:3,3])
            self.servo('right',g);yield self.a
        self.anchors['right']=g.copy()
        axis=unit(self.rod[1]-self.rod[0])
        if (self.eyes[2]-self.rod[1])@axis < .055:
            yield from self.space_middle_entry()
        yield from self.fixed_bore3()

    def metal6(self):
        self.anchors['left']=self.tcp('left')
        yield from self.fold('six',5,'wedge')
        yield from self.present('six')
        yield from self.stand_six()
        yield from self.feed_eye(5,.050)
    def metal4(self):
        self.anchors['left']=self.tcp('left')
        yield from self.fold('six',3,'wedge')
        yield from self.present('six')
        yield from self.stand_six(3)
        self.direct=True
        yield from self.feed_eye(3,.060)

    def final_stroke(self):
        self.anchors['right']=self.tcp('right')
        yield from self.feed_eye(5,.050)

    def thread_held_rim(self,idx):
        direction=-1. if idx%2==0 else 1.
        from fr3_ik import IKError
        self.phase='lift both the shaft and the captured steel rim'
        L=self.tcp('left');H=self.tcp('right');self.a[:3]=0
        self.anchors['left']=L.copy();self.anchors['right']=H.copy()
        lift = .076 if idx == 4 else np.clip(.095 - min(self.rod[1, 2], self.eyes[idx, 2]), .015, .076)
        for k in range(44):
            f=ease((k+1)/37)
            self.servo('left',shift(L,lift*f*UP),position_tol=.009,rotation_tol=.14)
            self.servo('right',shift(H,lift*f*UP),position_tol=.009,rotation_tol=.14)
            yield self.a
        self.phase=f'align held ring {idx+1} with the shaft'
        C=self.eyes[idx].copy();N=unit(self.normals[idx]);H=self.tcp('right');L=self.tcp('left')
        u=unit(self.rod[1]-self.rod[0]);weight=.75 if idx!=4 and direction*(N@u)<.35 else .45
        goal_normal=unit((1.-weight)*N+weight*direction*u);v=Rotation.from_matrix(rot(N,goal_normal)).as_rotvec()
        tip_entry=self.rod[1].copy();dst=tip_entry+.035*u
        hull=self.ref['wrist_hull']@H[:3,:3].T+H[:3,3]-C
        rolls=[]
        for beta in np.deg2rad([0,-20,20,-40,40,-60,60,-80,80,-100,100,-125,125]):
            lowest=1.;q=self.q['right'];cost=0
            for f in (.25,.5,.75,1.):
                A=Rotation.from_rotvec(f*v).as_matrix();T=Rotation.from_rotvec(f*beta*(A@N)).as_matrix()@A
                P=C+f*(dst-C);z=P[2]+(hull@T[2]).min();lowest=min(lowest,z)
                g=pose_matrix(P+T@(H[:3,3]-C),T@H[:3,:3])
                try:q=self.ik.solve('right',g,seed=q,position_tol=.005,rotation_tol_rad=.065)
                except IKError:break
            else:
                cost=10*max(0,.012-lowest)+.007*abs(beta)+.001*np.linalg.norm(q-self.q['right'])
                rolls.append((cost,beta,lowest))
        if not rolls:raise ManipulationError('the held-rim approach has no reachable wrist orientation')
        _,beta,low=min(rolls);extra=max(0.,.009-low)
        self.anchors['left']=L.copy();err=np.zeros(3)
        for k in range(90):
            f=ease((k+1)/70);A=Rotation.from_rotvec(f*v).as_matrix();T=Rotation.from_rotvec(f*beta*(A@N)).as_matrix()@A
            P=C+f*(dst+extra*UP-C)
            P[2]=max(P[2],.0025-(hull@T[2]).min())
            err=np.clip(err+np.clip(.035*(P-self.eyes[idx]),-.00035,.00035),-.013,.013)
            self.servo('right',pose_matrix(P+T@(H[:3,3]-C)+err,T@H[:3,:3]),position_tol=.008,rotation_tol=.11)
            if extra:self.servo('left',shift(L,f*extra*UP),position_tol=.007,rotation_tol=.13)
            yield self.a
        self.phase='thread the shaft through the held steel eyelet'
        C=self.eyes[idx].copy();H=self.tcp('right');L=self.tcp('left');t=self.rod[1].copy();u=unit(t-self.rod[0]);g=H.copy()
        along=max(.013,(C-t)@u);correction=np.zeros(3)
        # Keep the advancing left jaw off the third rim as the gathered cloth slides.
        pad_center=L[:3,3]+.042*L[:3,2]
        clearance=(self.eyes[2]-pad_center)@u
        left_travel=.006 if 0. <= clearance < .020 else .030
        for k in range(125):
            f=ease((k+1)/90)
            self.servo('left',shift(L,left_travel*f*u),position_tol=.010,rotation_tol=.135)
            desired=self.rod[1]+(along-(along+.058)*f)*u
            correction=np.clip(correction+np.clip(.095*(desired-self.eyes[idx]),-.0007,.0007),-.035,.035)
            g[:3,3]=H[:3,3]+desired-C+correction
            self.servo('right',g,position_tol=.009,rotation_tol=.13)
            yield self.a
            u1=unit(self.rod[1]-self.rod[0]);n=self.normals[idx];cs=n@u1;d=self.rod[1]-self.eyes[idx]
            if direction*cs>.30:
                dep=d@n/cs
                if dep>.046 and np.linalg.norm(d-dep*u1)<.012:return
        raise ManipulationError(f'ring {idx+1} did not pass onto shaft')

    def advance_free_six(self):
        left=self.tcp('left');right=self.tcp('right');self.a[:3]=0.
        self.anchors['right']=right.copy();self.anchors['left']=left.copy()
        shaft=unit(self.rod[1]-self.rod[0]);local_tip=left[:3,:3].T@(self.rod[1]-left[:3,3])
        local_axis=left[:3,:3].T@shaft;R=left[:3,:3].copy()
        pad_center=left[:3,3]+.042*left[:3,2]
        third_clearance=(self.eyes[2]-pad_center)@shaft
        target_depth=.040+.8*max(0.,third_clearance) if abs(third_clearance)<.017 else .065
        initdir=shaft.copy();depth=np.clip((self.rod[1]-self.eyes[4])@shaft,.03,.055);start=depth
        integrated=np.zeros(3);base0=self.fb[:3].copy()
        reach_shift = np.zeros(2)
        for phase,limit in [('align about the fifth ring',100),('advance through the adjacent sixth ring',165)]:
            self.phase=phase
            for k in range(limit):
                tip=self.rod[1];axis=unit(tip-self.rod[0]);c5,c6=self.eyes[-2:];n5,n6=self.normals[-2:]
                wanted_axis=unit(c6-c5)
                if phase.startswith('align'):wanted_axis=unit((1-ease((k+1)/50))*initdir+ease((k+1)/50)*wanted_axis)
                direction=unit(.05*axis+.95*wanted_axis);cos=n6@axis
                if abs(cos)<.14:raise ManipulationError(f'sixth eyelet fell flat ({cos:.3f})')
                beyond=(tip-c6)@n6/cos;rad=np.linalg.norm(tip-beyond*axis-c6)
                if phase.startswith('advance') and (rad<.010 or beyond>.008):
                    depth=min(np.linalg.norm(c6-c5)+.104,depth+.0017)
                target=c5+depth*direction
                if k<14 and phase.startswith('align'):target=tip+ease((k+1)/14)*(target-tip)
                hand=self.tcp('left');local_tip=.86*local_tip+.14*hand[:3,:3].T@(tip-hand[:3,3]);local_axis=unit(.88*local_axis+.12*hand[:3,:3].T@axis)
                turn=Rotation.from_matrix(rot(R@local_axis,direction)).as_rotvec()
                R=Rotation.from_rotvec(turn*min(.42,.015/max(1e-8,np.linalg.norm(turn)))).as_matrix()@R
                integrated=np.clip(integrated+np.clip(.065*(target-tip),-.0006,.0006),-.023,.023)
                goal = pose_matrix(target + integrated - R @ local_tip, R)
                try:
                    self.servo('left', goal, position_tol=.014, rotation_tol=.28)
                except IKError:
                    # Take a reachable part of the pose step as the chassis moves toward the wrists.
                    retreat = interp(hand, goal, .35)
                    self.servo('left', retreat, position_tol=.014, rotation_tol=.28)
                    reach_shift += .0025 * unit(goal[:2, 3] - self.fb[:2])
                    reach_shift = np.clip(reach_shift, -.075, .075)
                right_travel=.58*(depth-start)
                self.servo('right',shift(right,-right_travel*initdir),position_tol=.014,rotation_tol=.34)
                base_dest=base0[:2]+reach_shift+.14*(depth-start)*initdir[:2]
                self.a[:2]=rot2(-self.fb[2])@np.clip(2.2*(base_dest-self.fb[:2]),-.19,.19)
                yield self.a
                if phase.startswith('align') and k>54 and rad<.0065:break
                if phase.startswith('advance') and cos>.22 and beyond>target_depth and rad<.017:
                    self.a[:3]=0.;return
        raise ManipulationError('could not thread the free sixth ring while holding its neighbor')



    def level_first_bores(self):
        self.anchors['left']=self.tcp('left')
        H=self.tcp('right');u=unit(self.eyes[1]-self.eyes[0]);xy=unit(np.r_[u[:2],0.])
        axis=unit(np.cross(u,UP));rotation=0.
        self.phase='level the folded pair for the shaft heel to clear the floor'
        for k in range(70):
            delta=self.eyes[1]-self.eyes[0]
            angle=np.arctan2(delta[2],delta[:2]@xy[:2])
            if abs(angle+.035)<.035 and k>4:break
            rotation+=np.clip(-.19*(angle+.035),-.010,.010)
            if abs(rotation)>.46:break
            A=Rotation.from_rotvec(rotation*axis).as_matrix()
            self.servo('right',pose_matrix(H[:3,3]+.013*ease((k+1)/26)*UP,A@H[:3,:3]),position_tol=.006,rotation_tol=.13)
            yield self.a
        self.anchors['right']=self.tcp('right')

    def space_middle_entry(self):
        """Create approach clearance without unthreading the preceding eyelet."""
        L=self.tcp('left');H=self.tcp('right');u=unit(self.rod[1]-self.rod[0])
        gap=(self.eyes[2]-self.rod[1])@u
        retreat=np.clip(.061-gap,0,.027);height=np.clip(.073-self.eyes[2,2],0,.022)
        self.phase='make room before entering the third bore'
        for k in range(30):
            f=ease((k+1)/23)
            self.servo('left',shift(L,-.66*retreat*f*u),position_tol=.008,rotation_tol=.13)
            self.servo('right',shift(H,f*(height*UP+.34*retreat*u)),position_tol=.008,rotation_tol=.13)
            yield self.a
        self.anchors['right']=self.tcp('right')

    def stage_last_pitch(self, allow_level=True):
        """Keep the shaft and captured rim supported while making room for the pitch."""
        from fr3_ik import IKError

        left, right = (self.tcp(side) for side in SIDES)
        tip = self.rod[1]
        axis = unit(tip - self.rod[0])
        target_axis = unit(self.eyes[5] - self.eyes[4])
        pivot = rot(axis, target_axis)
        travel = max(0., (self.eyes[5] - tip) @ target_axis + .063)
        right_shift = -.56 * travel * axis
        goal_tip = self.eyes[5] + .065 * target_axis + right_shift
        left_goal = pose_matrix(goal_tip + pivot @ (left[:3, 3] - tip), pivot @ left[:3, :3])
        right_goal = shift(right, right_shift)

        def margin(side, target, seed):
            q = self.ik.solve(side, target, seed=seed, position_tol=.012, rotation_tol_rad=.17)
            low, high = self.ik._bounds[side]
            return q, np.min(np.minimum(q - low, high - q) / (high - low))

        try:
            _, available = margin('left', left_goal, self.q['left'])
        except IKError:
            available = 0.
        if available >= .004:
            return
        if allow_level and self.eyes[4, 2] - self.eyes[5, 2] > .018:
            yield from self.relax_last_fold()
            yield from self.stage_last_pitch(allow_level=False)
            return

        self.anchors.update(left=left.copy(), right=right.copy())
        self.phase = 'choose a base position for the last wrist pitch'
        candidates = []
        for dy in (0., -.055, -.10, .035):
            for dx in (0., -.06, .06):
                displacement = np.array([dx, dy, 0.])
                reserve = 1.
                try:
                    for side, start, end in (('left', left, left_goal), ('right', right, right_goal)):
                        seed = self.q[side]
                        for target in (start, end):
                            seed, clearance = margin(side, shift(target, -displacement), seed)
                            reserve = min(reserve, clearance)
                except IKError:
                    continue
                cost = min(.07, reserve) - .18 * np.linalg.norm(displacement)
                candidates.append((cost, dx, dy))
            yield self.a
        if candidates:
            _, dx, dy = max(candidates)
            base = self.fb[:3].copy()
            base[:2] += [dx, dy]
            yield from self.chassis('support the accessible wrist pitch', base, 38)
