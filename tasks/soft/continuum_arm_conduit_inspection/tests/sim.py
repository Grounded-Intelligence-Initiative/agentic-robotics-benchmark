"""Three guided pneumatic spans, floating guide shoes and compliant liners. SI units."""

from base64 import b64encode

import numpy as np


DT = .05
LENGTH = .16
ARM = np.arange(3, 0, -1) * LENGTH
STATION = np.arange(-510, 581) * .001
LIMIT_N = 2.8
SAFE_N = 1.45
LIMIT_K = 15.
AZ = np.arange(32)*np.pi/16
EL = np.deg2rad(np.r_[np.arange(-49,50,7),82])
RAYS = np.stack(np.broadcast_arrays(np.cos(AZ)[:,None]*np.cos(EL),np.sin(AZ)[:,None]*np.cos(EL),np.sin(EL)),axis=-1).reshape(-1,3)


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


def frame(slope):
    tangent = unit(np.r_[slope, 1.])
    result = np.eye(3)
    result[:2, :2] -= np.outer(tangent[:2], tangent[:2]) / (1+tangent[2])
    result[2, :2], result[:, 2] = -tangent[:2], tangent
    return result


class Conduit:
    def __init__(self, job):
        rng = np.random.default_rng(job['casting'])
        angle = rng.uniform(-np.pi, np.pi)
        axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        phase = np.maximum(STATION-.045, 0.)
        turns = {'helix': (19, 14), 'sweep': (23, 16), 'offset': (16, 22)}[job['elbow']]
        wave = np.column_stack([(.020 if idx == 0 else .014)*(1-np.cos(freq*phase))
                                for idx, freq in enumerate(turns)])
        if job['elbow']=='helix':
            wave[:,1] = .017*np.sin(turns[0]*phase)*(1-np.exp(-(phase/.065)**2))
        wave = .86*wave @ axes
        self.split = rng.uniform(.205, .226)
        fork = np.clip((STATION-self.split)/.26, 0, 1)
        fork = (.047*fork**2*(3-2*fork))[:, None]*axes[1]
        self.xy = np.stack((wave-fork, wave+fork))
        self.slope = np.gradient(self.xy, .001, axis=1)
        self.branch = int(rng.integers(2))
        self.end = rng.uniform(.448,.460)
        sample = np.arange(0, len(STATION), 6)
        self.plan = {'z_m': STATION[sample].round(4).tolist(), 'xy_m': self.xy[:,sample].round(7).tolist(),
                     'fork_m': self.split}
        self.offset = np.zeros((len(STATION), 2))
        collars = np.zeros(len(STATION))
        for center in (.088, .204, .339, .420):
            taper = np.exp(-((STATION-center-rng.uniform(-.009,.009))/.029)**2)
            collars = np.maximum(collars, taper)
            self.offset += taper[:,None]*unit(rng.normal(size=2))*rng.uniform(.016,.018)
        self.radius = .031 - .009*collars
        count = rng.integers(2,4)
        self.slag_z = np.linspace(.092,.34,count)+rng.uniform(-.012,.012,count)
        toe = -unit(self.offset[self.index(self.slag_z)])
        clock = np.arctan2(toe[:,1],toe[:,0])+rng.uniform(-.8,.8,count)
        self.slag_dir = np.column_stack((np.cos(clock),np.sin(clock)))
        self.slag_h = rng.uniform(.006,.011,count)
        self.slag_w = rng.uniform(.014,.022,count)
        collar = np.exp(-((STATION[:,None]-self.slag_z)/self.slag_w)**2).max(axis=1)
        self.radius = (1-collar)*self.radius+collar*.024
        guide = np.exp(-((STATION-rng.uniform(.14,.153))/.022)**2)
        self.offset += guide[:,None]*unit(rng.normal(size=2))*.018
        self.radius = np.minimum(self.radius,.031-.010*guide)
        self.mark_z = self.split-rng.uniform(.053,.063)
        stations = np.linspace(.105,.416,job['ports'])+rng.uniform(-.014,.014,job['ports'])
        clutter = np.linspace(.067,.43,12)+rng.uniform(-.007,.007,12)
        self.ports = []
        for depth in np.r_[stations,clutter]:
            index = self.index(depth)
            foot = self.index(depth-LENGTH)
            sightline = 2*(self.xy[self.branch,index]+self.offset[index]-self.xy[self.branch,foot])/LENGTH
            optic = frame(sightline-self.slope[self.branch,foot])
            radial = optic[:,:2] @ unit(rng.normal(size=2))
            center = np.r_[self.xy[self.branch,index]+self.offset[index],depth]
            if len(self.ports)>=len(stations) and any(np.linalg.norm(center+self.radius[index]*radial-point)<.023 for point,_ in self.ports):
                radial = -radial
            self.ports.append([center+self.radius[index]*radial, -radial])
        self.tiles = np.array(self.ports)
        self.ports = self.tiles[:len(stations)]
        self.kind = np.r_[np.zeros(len(stations),int),np.arange(len(clutter))%3+1]
        self.center = self.xy+self.offset
        self.gradient = np.gradient(self.center,.001,axis=1)
        self.accel = np.gradient(self.slope,.001,axis=1)

    @staticmethod
    def index(depth):
        return np.clip(np.rint(depth*1000).astype(int)+510, 0, len(STATION)-1)

    def slice(self, depth, branch, table):
        index = self.index(depth)
        interp = (depth-STATION[index])[:,None]
        return self.xy[branch,index]+interp*self.slope[branch,index] if table=='xy' else self.slope[branch,index]+interp*self.accel[branch,index]


class Mission:
    def __init__(self, job):
        self.tube = Conduit(job)
        rng = np.random.default_rng(job['unit'])
        self.gain = .166*rng.uniform(.75,1.25,(3,3))
        roll = np.deg2rad(rng.uniform(-16,16,3))
        azimuth = roll[:,None] + np.arange(3)*2*np.pi/3
        self.axes = np.stack((np.cos(azimuth),np.sin(azimuth)),axis=-1)*self.gain[:,:,None]
        self.mix = np.eye(3) - np.diag(rng.uniform(.12,.21,2),1) - np.diag(rng.uniform(.05,.11,2),-1)
        self.tau = rng.uniform([.095,.17,.28],[.155,.29,.55])[:,None]
        self.width = rng.uniform(5.6,7.4,(3,1))
        self.drag = rng.uniform(.73,1.04,(3,1))
        self.bias = rng.uniform(-.24,.24,(3,2))
        self.mass = rng.uniform(.105,.174)
        self.flex = self.mass * np.array([4.6,4.0,3.6])[:,None]
        bracket = rng.uniform(-np.pi,np.pi)+roll
        self.eccentric = rng.uniform(.235,.325)*np.column_stack((np.cos(bracket),np.sin(bracket)))
        tilt, azimuth = np.deg2rad(job['inclination_deg']), rng.uniform(-np.pi,np.pi)
        self.gravity = 9.81*np.array([np.cos(tilt)*np.cos(azimuth),np.cos(tilt)*np.sin(azimuth),np.sin(tilt)])
        self.limit = job['steps']
        ticks = np.arange(self.limit+1)
        rock = np.where(ticks<20, np.sin(np.pi*ticks/20)**2, 0.)
        rot = np.column_stack((rock*np.cos(ticks*.32), rock*np.sin(ticks*.32)))*.58
        self.down = np.tile(self.gravity,(len(ticks),1))
        self.down[:20] = [self.gravity @ frame(slope) for slope in rot[:20]]
        self.fault = np.zeros((self.limit+1,3,2))
        self.mist = np.zeros(self.limit+1)
        roll,pitch,yaw = np.deg2rad(rng.uniform([-15,-3.5,-3.5],[15,3.5,3.5]))
        self.mount = frame(np.tan([pitch,yaw])) @ np.array([[np.cos(roll),-np.sin(roll),0],[np.sin(roll),np.cos(roll),0],[0,0,1]])
        self.leak = (rng.integers(3),rng.integers(3))
        self.leak_loss = rng.uniform(.30,.45)
        self.leak_start = rng.uniform(.163,.19)
        self.loss = 0.
        self.capped = False
        telemetry = np.random.default_rng(np.random.SeedSequence([job['unit'],job['casting']]))
        self.noise = telemetry.normal(size=(self.limit+1,35))
        self.grain = rng.normal(size=(32,512)).astype(np.float32)
        for start in range(85,1300,52):
            begin = start+rng.integers(18)
            self.fault[begin:begin+rng.integers(5,12),rng.integers(3)] = unit(rng.normal(size=2))*rng.uniform(3.5,6.8)
        for start in range(92,1300,82):
            begin = start+rng.integers(28)
            self.mist[begin:begin+rng.integers(7,17)] = rng.uniform(.44,.91)
        self.step, self.stage, self.speed = 0,.02,0.
        self.manifold = np.zeros((3,3))
        self.chamber = self.manifold.copy()
        self.memory = self.manifold.copy()
        self.travel_leg = None
        self.body = np.zeros((3,3))
        self.gyro = np.zeros(3)
        self.forces = np.zeros(3)
        self.peak = self.rate = self.stroke = 0.
        self.dwell = np.zeros(len(self.tube.ports),int)
        self.done = self.dwell.astype(bool)
        self.returned = False
        self.reason = None
        self.mechanics()

    def mechanics(self):
        tube = self.tube
        roots = self.stage-ARM
        ends = roots+LENGTH
        if self.travel_leg is None and self.stage>tube.split+.145:
            idx = tube.index(self.stage)
            self.travel_leg = int(np.argmin(np.linalg.norm(tube.center[:,idx]-self.body[-1,:2],axis=1)))
        leg = self.travel_leg if self.travel_leg is not None else 0
        root = tube.slice(roots,leg,'xy')
        slope = tube.slice(roots,leg,'slope')
        center = tube.slice(ends,leg,'xy')
        down = self.down[self.step]
        pneumatic = self.mix @ np.einsum('ij,ijk->ik',self.chamber+self.drag*self.memory,self.axes)
        self.free = pneumatic + self.flex*(down[:2]+down[2]*(self.eccentric-slope))
        index = tube.index(ends)
        self.curve = self.free.copy()
        self.body[:,2] = ends
        self.forces.fill(0.)
        float_xy = np.zeros(2)
        protrusions = tube.slag_h*np.exp(-((ends[:,None]-tube.slag_z)/tube.slag_w)**2)
        for seg in range(3):
            straight = root[seg]+slope[seg]*LENGTH+float_xy
            proposed = straight + .5*LENGTH**2*self.free[seg]
            bore = center[seg]+tube.offset[index[seg]]
            if self.travel_leg is None and ends[seg]>tube.split:
                other = tube.slice(ends[seg:seg+1],1,'xy')[0]+tube.offset[index[seg]]
                if np.linalg.norm(proposed-other)<np.linalg.norm(proposed-bore):
                    bore = other
            delta = proposed-bore
            radius = np.linalg.norm(delta)
            normal = delta/max(1e-9,radius)
            skin = (.0178,.0184,.010)[seg]
            bell = np.clip((.057-ends[seg])/.022,0.,1.)
            gap = tube.radius[index[seg]]-skin+.26*bell**2
            softness = (.0033,.0037,.0037)[seg]
            self.forces[seg] = max(0.,radius-gap)/(softness+.00085)
            yield_xy = softness*self.forces[seg]*normal
            reaction_xy = self.forces[seg]*normal
            heights = protrusions[seg]
            overlap = tube.slag_dir @ (delta-yield_xy) - (gap-heights)
            obstacle = overlap.argmax()
            if heights[obstacle]>.001 and overlap[obstacle]>0:
                reaction = overlap[obstacle]/.00115
                yield_xy += .00095*reaction*tube.slag_dir[obstacle]
                reaction_xy += reaction*tube.slag_dir[obstacle]
                self.forces[seg] += reaction
            self.curve[seg] -= yield_xy/(.5*LENGTH**2)
            self.body[seg,:2] = proposed-yield_xy
            float_xy = .18*(self.body[seg,:2]-center[seg])
        self.camera = frame(slope[-1]+LENGTH*self.curve[-1])
        self.tip_force = np.r_[-reaction_xy, -.16*self.forces[-1]*np.tanh(self.speed/.01)]
        self.force = float(max(self.forces))
        self.peak = max(self.peak,self.force)

    def sweep(self):
        tube = self.tube
        origin = self.body[-1]
        rays = RAYS @ (self.camera @ self.mount).T
        tick = self.step
        grain = self.grain[tick%len(self.grain)]
        if self.stage < .045:
            faces = np.where(rays[:,:2]>0,.17,-.17)
            spans = (faces-origin[:2]) / np.where(abs(rays[:,:2])>1e-8,rays[:,:2],1e-8)
            depth = spans.min(axis=1)
            hit = origin+depth[:,None]*rays
            strip = (abs(hit[:,2]-.02)<.15)
            opt = np.where(strip,np.select([hit[:,0]>.1699,hit[:,0]<-.1699,hit[:,1]>.1699],[210.,185.,155.],125.),77.)
            heat = np.full(512,147.)
        else:
            station = tube.index(self.stage)
            distances = np.linalg.norm(tube.center[:,station]-origin[:2],axis=1)
            leg = self.travel_leg if self.travel_leg is not None else int(distances.argmin())
            def wall(branch):
                delta = origin[:2]-tube.center[branch,station]
                direction = rays[:,:2]-rays[:,2:]*tube.gradient[branch,station]
                den = np.einsum('ij,ij->i',direction,direction)+1e-9
                prod = direction @ delta
                depth = (-prod+np.sqrt(np.maximum(0,prod*prod+den*(tube.radius[station]**2-delta@delta))))/den
                for _ in range(2):
                    index = tube.index(self.stage+np.clip(depth,0,.13)*rays[:,2])
                    correction = tube.center[branch,index]-tube.center[branch,station]-(STATION[index]-self.stage)[:,None]*tube.gradient[branch,station]
                    offset = delta-correction
                    prod = np.einsum('ij,ij->i',direction,offset)
                    depth = (-prod+np.sqrt(np.maximum(0,prod*prod+den*(tube.radius[index]**2-np.einsum('ij,ij->i',offset,offset)))))/den
                return np.clip(depth,.001,.130)
            depth = wall(leg)
            if self.travel_leg is None and self.stage>tube.split-.04 and max(distances)<tube.radius[station]:
                depth = np.maximum(depth,wall(1-leg))
            hit = origin+rays*depth[:,None]
            index = tube.index(hit[:,2])
            lateral = hit[:,:2]-tube.center[leg,index]
            opt = 85+12*np.sin(390*hit[:,2]+np.arctan2(lateral[:,1],lateral[:,0])*3)
            heat = 145+3*np.cos(170*hit[:,2])
            band = abs(hit[:,2]-tube.mark_z)<.021
            stripe = abs(abs(hit[:,2]-tube.mark_z)-(.010 if tube.branch else 0.))<.003
            opt[band & stripe] = 226
            opt[band & ~stripe] = 65
            for pos,outward,height,width in zip(tube.slag_z,tube.slag_dir,tube.slag_h,tube.slag_w):
                if abs(self.stage-pos)>.105:
                    continue
                intrusion = height*np.exp(-((hit[:,2]-pos)/width)**2)
                excess = lateral @ outward - tube.radius[index]+intrusion
                facing = rays[:,:2]@outward-rays[:,2]*(tube.gradient[leg,index]@outward)
                cut = excess/np.maximum(.25,facing)
                surface = (intrusion>.001)&(excess>0)&(facing>.25)&(cut<.022)&(depth<.129)&(depth-cut>.001)
                surface &= abs(hit[:,2]-cut*rays[:,2]-pos)<1.6*width
                depth[surface] -= cut[surface]
                opt[surface] = 31+4*grain[surface]
            if self.travel_leg in (None,tube.branch):
                for tile in np.flatnonzero(abs(tube.tiles[:,0,2]-self.stage)<.066):
                    point,normal = tube.tiles[tile]
                    offset = point-origin
                    facing = -(rays @ normal)
                    dist = -(normal @ offset)/np.maximum(facing,.01)
                    radial2 = dist**2-2*dist*(rays@offset)+offset@offset
                    patch = (facing>.42)&(dist>.005)&(dist<depth+.014)&(radial2<.012**2)
                    if not np.any(patch):
                        continue
                    spot = np.exp(-np.maximum(radial2[patch],0)/(.006**2))
                    kind = tube.kind[tile]
                    if kind in (0,2):
                        depth[patch] = dist[patch]+.003*spot/facing[patch]
                        if kind==2:
                            depth[patch] += .0009*np.sin(1800*(origin[2]+rays[patch,2]*dist[patch]))
                    elif kind==3:
                        depth[patch] = dist[patch]
                    if kind!=2:
                        opt[patch] = 97+144*spot
                    if kind in (0,3):
                        heat[patch] -= 99*spot
            cap = (tube.end-origin[2])/np.maximum(rays[:,2],1e-5)
            on_cap = (rays[:,2]>.05)&(cap<depth)
            depth[on_cap] = cap[on_cap]
            opt[on_cap] = 109+2*grain[on_cap]
        haze = self.mist[tick]
        depth = np.clip(depth*1000+grain*(.17+9*haze),1,250).round().astype('<u2')
        opt = np.clip((opt+grain*1.4)*(1-haze)+128*haze,0,255).astype('u1')
        heat = np.clip(heat+grain*1.2,0,255).astype('u1')
        return {name:b64encode(image).decode('ascii') for name,image in zip(('depth_mm','optical_u8','thermal_u8'),(depth,opt,heat))}

    def observe(self):
        tick = self.step
        noise = self.noise[tick]
        fault = self.fault[tick]
        obs = {'stage_pos_m':self.stage,'stage_vel_mps':self.speed,'manifold_pressures_kpa':self.manifold.ravel().tolist(),
               'fbg_curvature':(self.curve+self.bias+fault+.008*noise[8:14].reshape(3,2)).tolist(),
               'fbg_valid':(np.linalg.norm(fault,axis=1)<6.25).tolist(),
               'axial_strain':(.000032*self.manifold.mean(axis=1)+.00061*self.mass*self.down[tick,2]+noise[14:17]*.000013).tolist(),
               'collar_down_mps2':(self.down[tick]+.009*noise[17:20]).tolist(),
               'tip_imu':{'gravity_mps2':(self.down[tick] @ self.camera+.019*noise[20:23]).tolist(),
                          'gyro_radps':(self.gyro+.006*noise[23:26]).tolist()},
               'tip_contact_force_n':(self.tip_force @ self.camera+.004*noise[26:29]).tolist(),
               'borescope':self.sweep()}
        if tick==0:
            obs['schematic'] = self.tube.plan
        return obs

    def advance(self, action):
        cmd = np.asarray(action,float)
        if cmd.shape!=(11,) or not np.isfinite(cmd).all():
            raise ValueError('expected eleven finite commands')
        self.manifold += .68*(np.clip(cmd[:9].reshape(3,3),0,120)-self.manifold)
        if self.stage>self.leak_start or self.loss:
            self.loss = min(self.leak_loss,self.loss+.007)
        demand = self.manifold.copy()
        demand[self.leak] *= 1-self.loss
        change = (demand-self.chamber)*(-np.expm1(-DT/self.tau))
        if change[self.leak]<0:
            change[self.leak] *= 1+.8*self.loss
        self.chamber += change
        self.memory = np.clip(self.memory+change,-self.width,self.width)
        previous = self.body[-1].copy()
        camera = self.camera
        self.speed += .44*(np.clip(cmd[9],-.0195,.0195)/(1+.12*self.force)-self.speed)
        self.stage = float(np.clip(self.stage+DT*self.speed,0,self.tube.end-.002))
        self.step += 1
        self.mechanics()
        rotation = camera.T @ self.camera
        self.gyro = np.array([rotation[2,1]-rotation[1,2],rotation[0,2]-rotation[2,0],rotation[1,0]-rotation[0,1]])/(2*DT)
        self.rate = np.linalg.norm(self.body[-1]-previous)/DT
        correct = self.travel_leg in (None,self.tube.branch)
        points = (self.tube.ports[:,0]-self.body[-1]) @ self.camera
        axis = np.array([np.cos(cmd[10]),np.sin(cmd[10]),0.])
        along = points@axis
        good = (correct & (abs(cmd[10])<=np.pi) & (along>=.014) & (along<=.043)
                & (np.abs(points[:,0]*axis[1]-points[:,1]*axis[0])<=.00105) & (abs(points[:,2])<=.0037)
                & (self.tube.ports[:,1] @ (self.camera@axis)<-np.cos(np.deg2rad(21))))
        self.capped |= correct and self.stage>self.tube.end-.011
        self.dwell = np.where(good & (self.rate<=.015) & (self.mist[self.step]==0),self.dwell+1,0)
        self.done |= self.dwell>=20
        self.stroke = max(self.stroke, self.stage if correct else min(self.stage,self.tube.split))
        if self.force>LIMIT_N:
            self.reason = 'wall'
        elif np.linalg.norm(self.curve,axis=1).max()>LIMIT_K:
            self.reason = 'strain'
        elif self.stroke>.08 and self.stage<=.04 and abs(self.speed)<.003 and self.chamber.max()<=6:
            self.reason,self.returned = 'home',True
        elif self.step>=self.limit:
            self.reason = 'hold' if self.rate<=.015 and abs(self.speed)<=.003 and self.force<=SAFE_N else 'timeout'

    def result(self):
        raw = self.done.mean()*float(self.capped and self.reason=='home')
        return {'raw':float(raw),'reason':self.reason,
                'inspected':int(self.done.sum()),'ports':len(self.done),'retracted':self.returned,
                'peak_n':self.peak,'steps':self.step,'cap':bool(self.capped)}
