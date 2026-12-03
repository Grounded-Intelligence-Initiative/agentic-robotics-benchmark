"""Docking-saddle identification and load-limited guided-span steering."""

from base64 import b64decode
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline


PERIOD = .05
SPAN = .16
ROOTS = -SPAN*np.arange(3,0,-1)
AZIMUTH = 2*np.pi*np.arange(3)/3
RADIAL = np.column_stack((np.cos(AZIMUTH),np.sin(AZIMUTH)))
LAUNCH = 72
AZ = np.arange(32)*np.pi/16
EL = np.deg2rad(np.r_[np.arange(-49,50,7),82])
RAYS = np.stack(np.broadcast_arrays(np.cos(AZ)[:,None]*np.cos(EL),np.sin(AZ)[:,None]*np.cos(EL),np.sin(EL)),axis=-1)


def frame(slope):
    axis = np.r_[slope,1.]/np.sqrt(1+slope@slope)
    camera = np.eye(3)
    camera[:2,:2] -= np.outer(axis[:2],axis[:2])/(1+axis[2])
    camera[2,:2],camera[:,2] = -axis[:2],axis
    return camera


def images(scope):
    return [np.frombuffer(b64decode(scope[key]),dtype).reshape(32,16) for key,dtype in
            [('depth_mm','<u2'),('optical_u8','u1'),('thermal_u8','u1')]]


def line_response(bank, params):
    tau, width, drag = params.T[:,:,None]
    alpha = -np.expm1(-PERIOD/tau)
    pressure = np.zeros((len(params),3))
    memory = pressure.copy()
    values = np.empty((len(params),len(bank),3))
    for tick, reading in enumerate(bank):
        diff = alpha*(reading-pressure)
        pressure += diff
        memory = np.clip(memory+diff,-width,width)
        values[:,tick] = pressure+drag*memory
    return values


class Controller:
    def __init__(self):
        self.params = np.array([[.13,7.,.85],[.23,7.,.85],[.40,7.,.85]])
        nominal_mix = np.eye(3)-np.diag([.16,.16],1)-np.diag([.08,.08],-1)
        self.matrix = np.kron(nominal_mix.T,.165*RADIAL)
        self.pressure = np.zeros((3,3))
        self.memory = self.pressure.copy()
        self.bias = np.zeros((3,2))
        self.flex = np.full((3,1),.46)
        self.axial_flex = self.bias.copy()
        self.relief = self.bias.copy()
        self.contact = self.bias.copy()
        self.history = []
        self.branch = 0
        self.homeward = False
        self.target_z = None
        self.camera = None
        self.port_trim = np.zeros(2)
        self.rng = np.random.default_rng(814)
        self.excite = np.zeros((3,3))
        self.previous = None
        self.mount = np.eye(3)
        self.samples = []
        self.completed = []
        self.dwell = 0
        self.paint = np.zeros(85)
        self.slag = {}
        self.obstacles = None
        self.nodule_weight = np.zeros(3)
        self.lumen = {}
        self.squeeze = np.zeros(2)
        self.integral = np.zeros((2,2))
        self.loss = np.zeros(9)
        self.evidence = np.zeros(9)
        self.previous_point = None
        self.fix = None
        self.candidate = None
        self.confirmations = self.missing = 0
        self.expected = None
        self.seat_trim = np.zeros(2)
        self.passage = [{},{}]
        self.trim_path = np.zeros((3,2))
        self.last_aim = 4.
        self.wall_near = np.zeros(3,bool)

    def identify(self):
        """Separate saddle weight and fibre offset before fitting the actuated strokes."""
        bank, shape, gravity, flags = map(np.array, zip(*self.history))
        field = gravity[:20]
        centered = field-field.mean(axis=0)
        axial = np.zeros((len(field),2,2))
        axial[:,0,0] = axial[:,1,1] = centered[:,2]
        design = np.concatenate((centered[:,:2,None],axial),axis=2).reshape(-1,3)
        for seg in range(3):
            response = shape[:20,seg]
            coeff = np.linalg.lstsq(design,(response-response.mean(axis=0)).ravel(),rcond=None)[0]
            self.flex[seg], self.axial_flex[seg] = coeff[0],coeff[1:]
            self.bias[seg] = (response-coeff[0]*field[:,:2]-field[:,2:3]*coeff[1:]).mean(axis=0)
        shape = (shape-self.flex*gravity[:,None,:2]-self.axial_flex*gravity[:,None,2:3]-self.bias).reshape(-1,6)
        self.identify_lines(bank,shape,flags)
        self.calibrate()

    def identify_lines(self,bank,shape,flags):
        """Fit line time and reversal memory by projecting out the other two banks."""
        usable = flags.all(axis=1)
        effective = [line_response(bank[:,seg],self.params[seg:seg+1])[0] for seg in range(3)]
        for iteration in range(3):
            design = np.column_stack(effective)
            fit = np.linalg.lstsq(design[usable],shape[usable],rcond=None)[0]
            residual = np.abs(shape-design@fit).max(axis=1)
            usable = flags.all(axis=1) & (residual < (1.5 if iteration==0 else .55))
            for seg in range(3):
                if iteration == 0:
                    bounds = [[.09,.16],[.16,.30],[.27,.56]][seg]
                    trial = [np.linspace(*bounds,7),[5.,6.5,8.],[.65,.88,1.10]]
                else:
                    spread = np.array([(.013,.024,.040)[seg],.95,.15])/(3**(iteration-1))
                    trial = self.params[seg,:,None]+spread[:,None]*np.linspace(-1,1,5)
                candidates = np.stack(np.meshgrid(*trial,indexing='ij'),axis=-1).reshape(-1,3)
                basis = line_response(bank[:,seg],candidates)
                others = np.column_stack([item for idx,item in enumerate(effective) if idx!=seg])[usable]
                nuisance = np.linalg.qr(others,mode='reduced')[0]
                target = shape[usable,2*seg:2*seg+2]
                target -= nuisance @ (nuisance.T @ target)
                model = basis[:,usable]
                model -= nuisance @ (nuisance.T @ model)
                dual = model.transpose(0,2,1)
                gains = np.linalg.solve(dual@model+np.eye(3)*1.e-8,dual@target)
                rank = np.sum((model@gains-target)**2,axis=(1,2)).argmin()
                self.params[seg] = candidates[rank]
                effective[seg] = basis[rank]
        design = np.column_stack(effective)
        self.matrix = np.linalg.lstsq(design[usable],shape[usable],rcond=None)[0]
        for seg in range(3):
            rows = self.matrix[3*seg:3*seg+3].reshape(3,3,2)
            local = rows[:,seg].copy()
            angles = np.arctan2(local[:,1],local[:,0])-AZIMUTH
            clock = AZIMUTH+np.angle(np.exp(1j*angles).mean())
            direction = np.column_stack((np.cos(clock),np.sin(clock)))
            local = direction*(direction*local).sum(axis=1,keepdims=True)
            mixing = np.einsum('ij,ikj->k',local,rows)/np.sum(local**2)
            rows[:] = local[:,None,:]*mixing[None,:,None]

    def prepare(self):
        """Allocate redundant chamber efforts and reconstruct the state at dock release."""
        self.inverse = np.linalg.pinv(self.matrix)
        null = np.eye(9)-self.matrix@self.inverse
        self.common = np.maximum(.2,null.sum(axis=0)).reshape(3,3)
        self.tau,self.width,self.drag = self.params.T[:,:,None]
        self.alpha = -np.expm1(-PERIOD/self.tau)
        for bank, *_ in self.history:
            self.predict(bank)

    def predict(self, bank):
        loss = self.loss.reshape(3,3)
        diff = self.alpha*((1-loss)*bank-self.pressure)
        diff *= 1+.65*loss*(diff<0)
        self.pressure += diff
        self.memory = np.clip(self.memory+diff,-self.width,self.width)
        return ((self.pressure+self.drag*self.memory).ravel()@self.matrix).reshape(3,2)

    def path(self, station):
        drawing = self.drawing[self.branch]
        roots = station+ROOTS
        ends = roots+SPAN
        origin = drawing(roots)
        course = drawing(ends)
        tangent = drawing(roots,1)
        chord = (course-origin)/SPAN
        bend = 2*(chord-tangent)/SPAN
        return bend,tangent

    def calibrate(self):
        rotations = []
        for cloud,opt,curve,field,imu in self.samples:
            normals = []
            for pos,neg in ((210,185),(155,125)):
                mask = np.linalg.norm(cloud,axis=2)<.247
                plus,minus = mask & (abs(opt.astype(float)-pos)<6),mask & (abs(opt.astype(float)-neg)<6)
                sign = 1 if plus.sum()>=minus.sum() else -1
                patch = cloud[plus if sign==1 else minus]
                if len(patch)<8:
                    break
                normal = np.linalg.svd(patch-patch.mean(axis=0),full_matrices=False)[2][-1]
                normals.append(sign*normal*np.sign(normal@patch.mean(axis=0)))
            if len(normals)!=2:
                continue
            optical = np.stack([*normals,np.cross(*normals)])
            head = frame(SPAN*(curve-self.bias[-1]))
            rotations.append(head.T@optical)
            rotations.append(.45*np.outer(imu,field@optical)/(field@field))
        if rotations:
            left,_,right = np.linalg.svd(np.sum(rotations,axis=0))
            self.mount = left@right

    def image_clear(self,depth):
        middle = depth[:,2:13].astype(float)
        return np.median(abs(middle[:,2:]+middle[:,:-2]-2*middle[:,1:-1]))<=3

    def feature(self,depth,opt,heat):
        return np.maximum(0.,142.-heat)*(opt>102)

    def port(self,depth,opt,heat):
        signal = self.feature(depth,opt,heat)
        signal[:,15] = 0.
        for _ in range(3):
            peak = np.unravel_index(np.argmax(signal),signal.shape)
            if signal[peak]<33:
                break
            sight = self.fit_patch(depth,signal,peak)
            if sight is not None and (self.expected is None or np.linalg.norm(sight[0]-self.expected)<.010):
                return sight
            rows = (peak[0]+np.arange(-2,3))%32
            signal[rows,max(0,peak[1]-3):peak[1]+4] = 0.
        return None

    def fit_patch(self,depth,signal,peak):
        rows = (peak[0]+np.arange(-2,3))%32
        cols = np.arange(max(0,peak[1]-3),min(15,peak[1]+4))
        rays = RAYS[rows[:,None],cols]
        weights = signal[rows[:,None],cols]
        points = rays*(depth[rows[:,None],cols,None]*.001)
        core = weights>max(9,weights.max()*.13)
        if core.sum()<3:
            return None
        center = np.average(points[core],axis=0,weights=weights[core])
        skin = weights>max(8.,.10*weights.max())
        if skin.sum()<8 or weights.max()<48:
            return None
        rim = points[skin]
        radial = center/np.linalg.norm(center)
        first = np.cross(radial,[0.,0.,1.])
        first /= max(np.linalg.norm(first),1e-8)
        second = np.cross(radial,first)
        model = np.column_stack((rim@first,rim@second,weights[skin]/weights.max(),np.ones(len(rim))))
        tilt_x,tilt_y,relief,intercept = np.linalg.lstsq(model,rim@radial,rcond=None)[0]
        normal = tilt_x*first+tilt_y*second-radial
        normal /= max(np.linalg.norm(normal),1e-8)
        if -normal@center<.36*np.linalg.norm(center):
            return None
        contrast = model[:,2]
        plane = model[:,[0,1,3]]
        independent = contrast-plane@np.linalg.lstsq(plane,contrast,rcond=None)[0]
        error = rim@radial-model@np.array([tilt_x,tilt_y,relief,intercept])
        scatter = np.sqrt(error@error/max(1,len(error)-4))
        uncertainty = max(.00032,scatter)/max(.01,np.linalg.norm(independent))
        if not self.seam(relief,uncertainty,scatter):
            return None
        flat = rim*(intercept/np.maximum(.002,intercept+model[:,2]*np.clip(relief,0,.009)))[:,None]
        first = np.cross(normal,second)
        first /= max(np.linalg.norm(first),1e-8)
        second = np.cross(normal,first)
        coords = (flat-flat.mean(axis=0))@np.stack([first,second]).T*1000
        design = np.column_stack((coords,(coords*coords).sum(axis=1),np.ones(len(coords))))
        fit = np.linalg.lstsq(design,np.log(weights[skin]),rcond=None)[0]
        if fit[2]<-.003:
            delta = np.clip(-fit[:2]/(2*fit[2]),-8,8)*.001
            center = flat.mean(axis=0)+delta@np.stack([first,second])
        else:
            center += .002*normal
        return self.mount@center,self.mount@normal

    def seam(self,relief,uncertainty,scatter):
        return max(.0012,3.5*uncertainty)<relief<.009 and scatter<.00085

    def adapt(self,residual,stage):
        if stage<.13 and not self.loss.any():
            return
        effort = (self.pressure+self.drag*self.memory).ravel()
        modes = -self.matrix*effort[:,None]
        raw = residual.ravel()+self.loss@modes
        chosen = self.loss.argmax()
        rate = .18
        if self.loss[chosen]>.24 and self.wall_near[chosen//3]:
            modes[:,2*(chosen//3):2*(chosen//3)+2] = 0.
            rate = .048
        norm = (modes*modes).sum(axis=1)+.02
        fractions = np.clip((modes@raw)/norm,0,.55)
        improvement = fractions*(2*(modes@raw)-fractions*norm)
        self.evidence += .10*(improvement-self.evidence)
        chosen = self.loss.argmax() if self.loss.max()>.25 else self.evidence.argmax()
        if self.evidence[chosen]>.035:
            update = np.zeros(9)
            update[chosen] = fractions[chosen]
            self.loss += rate*(update-self.loss)
            np.minimum(self.loss,.45,out=self.loss)

    def clearance(self,station):
        if not self.slag:
            return np.zeros((3,2))
        if self.obstacles is None:
            offsets,weights = zip(*self.slag.values())
            self.obstacles = np.array(list(self.slag))*.006,np.array(offsets),np.minimum(1.,np.array(weights)/4)
        stations,offsets,weights = self.obstacles
        distance = ((station+ROOTS+SPAN)[:,None]-stations)/.010
        influence = np.exp(-distance**2)*weights
        total = np.add.accumulate(influence,axis=1)[:,-1]
        correction = np.einsum('ij,jk->ik',influence,offsets)
        self.nodule_weight = np.minimum(1.,total)
        return correction/np.maximum(1,total[:,None])

    def section(self,station):
        cell = station/.004
        left = int(np.floor(cell))
        right = left+1
        while cell-left<6 and left not in self.lumen:
            left -= 1
        while right-cell<6 and right not in self.lumen:
            right += 1
        before = self.lumen.get(left) if cell-left<6 else None
        after = self.lumen.get(right) if right-cell<6 else None
        if before is None or after is None:
            return after if before is None else before
        return before+(after-before)*((cell-left)/(right-left))

    def observe_slag(self,stage,cloud,opt,tip,course,slope):
        dark = (opt<44)&(np.linalg.norm(cloud,axis=2)<.075)
        across = cloud[:,:,:2]-cloud[:,:,2:]*slope
        near = (abs(cloud[:,:,2])<.009)&~dark&(opt<110)
        if near.sum()<15:
            return
        rim = across[near]
        basis = np.column_stack((2*rim,np.ones(len(rim))))
        design = np.column_stack((basis,basis*(cloud[:,:,2][near,None]/.009)))
        circle = np.linalg.lstsq(design,(rim*rim).sum(axis=1),rcond=None)[0]
        middle = circle[:2]
        radius = np.sqrt(max(.0001,circle[2]+middle@middle))
        cell = round(stage/.004)
        measurement = np.r_[tip-course+middle,radius]
        if radius>.037 or np.linalg.norm(measurement[:2])>.024:
            return
        self.lumen[cell] = .6*self.lumen.get(cell,measurement)+.4*measurement
        dark &= abs(cloud[:,:,2])<.014
        if dark.sum()<3:
            return
        for cell in np.unique(np.rint((stage+cloud[:,:,2][dark])/.006).astype(int)):
            pieces = dark & (abs(stage+cloud[:,:,2]-.006*cell)<.003)
            if pieces.sum()<2:
                continue
            radial = across[pieces].mean(axis=0)-middle
            radius = np.linalg.norm(radial)
            if radius<.003 or radius>measurement[2]-.0017:
                continue
            value = -radial/radius*np.clip(.80*(measurement[2]-radius)+.0016,.003,.009)
            old,weight = self.slag.get(cell,(value,0))
            self.slag[cell] = (.8*old+.2*value,weight+1)
            self.obstacles = None

    def trusted(self,valid,residual,tangent,free,obs):
        consistent = valid & (np.linalg.norm(residual-self.contact,axis=1)<1.25)
        if self.camera is not None:
            gyro = obs['tip_imu']['gyro_radps']
            axis = self.camera[:,2]+PERIOD*(gyro[1]*self.camera[:,0]-gyro[0]*self.camera[:,1])
            measured = tangent[-1]+SPAN*(free[-1]+residual[-1])
            consistent[-1] &= np.linalg.norm(measured-axis[:2]/max(.4,axis[2]))<.13
        return consistent

    def shaft_relief(self,ends,displacement,contact,shift):
        change = contact.copy()
        for seg in range(2):
            wall = self.section(ends[seg])
            if wall is None or ends[seg]<.055:
                change[seg] = 0.
                continue
            toward = wall[:2]+shift[seg]-displacement[seg]
            distance = np.linalg.norm(toward)
            direction = toward/max(distance,.001)
            self.wall_near[seg] = np.linalg.norm(displacement[seg]-wall[:2])>wall[2]-.021 or (self.nodule_weight[seg]>.45 and wall[2]<.026)
            load = max(0.,direction@contact[seg])
            if distance>wall[2]-.025 or np.linalg.norm(wall[:2])>.010:
                load = max(load,.75*np.linalg.norm(contact[seg]))
            self.squeeze[seg] = max(.991*self.squeeze[seg],min(1.,load/.09))
            reaction = contact[seg]
            if self.loss[3*seg:3*seg+3].max()>.04:
                reaction = direction*max(0.,direction@reaction)
            if self.nodule_weight[seg]>.4:
                inward = shift[seg]/max(np.linalg.norm(shift[seg]),.001)
                compression = inward@contact[seg]
                self.seat_trim[seg] = np.clip(.95*self.seat_trim[seg]+.65*(compression-.035),0.,.65)
                reaction = reaction+inward*(max(0.,compression-.035)+self.seat_trim[seg])
            else:
                self.seat_trim[seg] = 0.
            tracking = toward/(.5*SPAN**2)
            self.integral[seg] = np.clip(.97*self.integral[seg]+.09*self.squeeze[seg]*tracking,-.7,.7)
            change[seg] = self.squeeze[seg]*(wall[:2]*(1-self.nodule_weight[seg])/(.5*SPAN**2)+.8*tracking+reaction)+self.integral[seg]
        return change

    def counterbend(self,field,tangent):
        return self.weight_model(field,tangent)

    def weight_model(self,field,tangent):
        return self.flex*(field[:2]-field[2]*tangent)+self.axial_flex*field[2]

    def process(self, tick, obs):
        stage = obs['stage_pos_m']
        speed = obs['stage_vel_mps']
        field = np.array(obs['collar_down_mps2'])
        bank = np.reshape(obs['manifold_pressures_kpa'],(3,3))
        fbg = np.array(obs['fbg_curvature'])
        valid = np.array(obs['fbg_valid'])
        if tick==0:
            plan = obs['schematic']
            self.drawing = [CubicSpline(plan['z_m'],leg) for leg in plan['xy_m']]
            self.fork = plan['fork_m']
        depth,opt,heat = images(obs['borescope'])
        if tick<LAUNCH:
            self.history.append((bank,fbg,field,valid))
            if tick<20 and tick%3==0:
                self.samples.append((RAYS*depth[:,:,None]*.001,opt,fbg[-1],field,np.array(obs['tip_imu']['gravity_mps2'])))
            if tick>=20 and (tick-20)%3==0:
                self.excite = self.rng.uniform(1.,43.,(3,3))
            return [*self.excite.ravel(),0.,4.]
        if tick==LAUNCH:
            self.identify()
            self.prepare()
        clear = self.image_clear(depth)
        feed = -.023 if self.homeward else .023
        if self.homeward and stage<.040:
            return [0.]*10+[4.]
        if self.homeward and stage<.048:
            return [0.]*9+[feed,4.]
        tangent = self.drawing[self.branch](stage+ROOTS,1)
        gravity = self.weight_model(field,tangent)
        free = self.predict(bank)+gravity
        residual = fbg-self.bias-free
        consistent = self.trusted(valid,residual,tangent,free,obs)
        if valid.all() and np.max(np.linalg.norm(residual-self.contact,axis=1))<2.7:
            unloaded = residual.copy()
            if self.camera is not None:
                unloaded[-1] -= .24*(self.camera@obs['tip_contact_force_n'])[:2]
            self.adapt(unloaded,stage)
        contact = np.where(consistent[:,None],residual,self.contact)
        if self.camera is not None and not consistent[-1]:
            contact[-1] = .25*(self.camera @ obs['tip_contact_force_n'])[:2]
        self.contact += .55*(contact-self.contact)
        curve = free+contact
        slope = tangent[-1]+SPAN*curve[-1]
        camera = frame(slope)
        self.camera = camera
        contact = contact.copy()
        contact[-1] = .24*(camera@obs['tip_contact_force_n'])[:2]
        rays = RAYS @ (camera@self.mount).T
        cloud = rays*depth[:,:,None]*.001
        drawing = self.drawing[self.branch]
        roots = stage+ROOTS
        course = drawing(roots+SPAN)
        predicted = drawing(roots)+tangent*SPAN+.5*SPAN**2*curve
        predicted[1] += .18*(predicted[0]-course[0]); predicted[2] += .18*(predicted[1]-course[1])
        position = np.r_[predicted[-1],stage]
        if clear and stage>.050:
            self.observe_slag(stage,cloud,opt,predicted[-1],course[-1],drawing(stage,1))
            if self.fork-.10<stage<self.fork-.02 and not self.homeward:
                station = (stage+cloud[:,:,2]-self.fork+.10)*1000
                white = (opt>216)&(heat>130)&(station>12)&(station<78)
                if white.sum()>12:
                    counts = np.bincount(station[white].astype(int),minlength=85)
                    self.paint += np.minimum(counts,12)
                    stripes = self.paint>max(10,.27*self.paint.max())
                    self.branch = int(np.count_nonzero(stripes & ~np.roll(stripes,1))>=2)
            ahead = cloud[:,:,2][rays[:,:,2]>.75]
            if stage>self.fork+.10 and len(ahead) and .001<np.median(ahead)<.009 and np.std(ahead)<.0015:
                self.homeward = True
        aim = 4.
        self.expected = camera.T@(self.fix[0]-position) if self.fix is not None else None
        sight = self.port(depth,opt,heat) if clear and not self.homeward and stage>.05 else None
        if sight is not None and self.fix is None:
            point = position+camera@sight[0]
            self.confirmations = self.confirmations+1 if self.candidate is not None and np.linalg.norm(point-self.candidate)<.006 else 1
            self.candidate = point
            if self.confirmations<3:
                sight = None
        if sight is not None:
            self.missing = 0
        elif clear and self.fix is not None:
            self.missing += 1
            if self.missing<=6:
                sight = self.expected,camera.T@self.fix[1]
            elif self.missing>10:
                self.fix = None
                self.confirmations = 0
                self.port_trim.fill(0.)
        if sight is not None:
            local,wall_normal = sight
            vector,normal = camera@local,camera@wall_normal
            if all(np.linalg.norm(position+vector-other)>.016 for other in self.completed):
                point = position+vector
                if self.fix is None:
                    self.fix = (point,normal)
                else:
                    self.fix = (.80*self.fix[0]+.20*point,.88*self.fix[1]+.12*normal)
                local = .8*local+.2*(camera.T@(self.fix[0]-position))
                normal = self.fix[1]/max(np.linalg.norm(self.fix[1]),.1)
                aim = float(np.arctan2(local[1],local[0]))
                shift = vector+.026*normal
                self.target_z = stage+(local[2]*camera[2,2] if abs(local[2])>.0014 else 0.)
                aligned = np.linalg.norm(shift[:2])<.0045
                if abs(local[2])<.013 and not aligned:
                    self.port_trim = np.clip(self.port_trim+.07*shift[:2],-.019,.019)
                stable = self.previous_point is not None and np.linalg.norm(position-self.previous_point)<.00061
                miss = abs(local[0]*np.sin(self.last_aim)-local[1]*np.cos(self.last_aim))
                if abs(local[2])<.003 and miss<.00086 and .015<np.linalg.norm(local)<.042 and abs(speed)<.006 and stable:
                    self.dwell += 1
                    if self.dwell>=24:
                        self.completed.append(self.fix[0])
                        self.fix = None
                        self.port_trim.fill(0.)
                        self.dwell = 0
                else:
                    self.dwell = 0
        if aim==4.:
            self.dwell = 0
        self.previous_point = position
        self.last_aim = aim
        if self.fix is not None:
            feed = float(np.clip(4.6*(self.target_z-stage),-.023,.023))
        load = np.max(self.nodule_weight[:2]*np.linalg.norm(contact[:2],axis=1))
        feed /= 1+2.2*max(0.,load-.16)
        lookahead = stage+feed*.12
        target,tangent = self.path(lookahead)
        preview = stage+speed*.30
        shift = self.clearance(preview)
        contact = self.shaft_relief(roots+SPAN,predicted-course,contact,shift)
        for seg,station in enumerate(preview+ROOTS+SPAN):
            section = self.section(station)
            if section is not None:
                shift[seg] += section[:2]*(1. if seg==2 else self.nodule_weight[seg])
        if not self.homeward and self.fork<stage<self.fork+.17:
            delta = drawing(lookahead)-self.drawing[1-self.branch](lookahead)
            spacing = np.linalg.norm(delta)
            if spacing>.002:
                side = delta/spacing
                select = min(.008,spacing*.38)*np.clip((.068-spacing)/.024,0,1)
                shift[-1] += max(0.,select-shift[-1]@side)*side
        shift[1:] -= .18*shift[:-1]
        self.trim_path += np.clip(.35*(shift-self.trim_path),-.0013,.0013)
        target += self.trim_path/(.5*SPAN**2)
        if self.fix is not None:
            target[-1] += self.port_trim/(.5*SPAN**2)
        immersed = (stage+ROOTS+SPAN>.055)[:,None]
        compression = np.sign(contact)*np.maximum(0.,np.abs(contact)-.085)
        self.relief = immersed*(.967*self.relief+.86*compression)
        self.relief = np.clip(self.relief,-2.,2.)
        self.relief[:2] = 0.
        command_curve = target+self.relief+np.array([[1.],[1.],[1.7]])*contact
        for seg,profile in enumerate(self.passage):
            station = roots[seg]+SPAN
            cell = round(station/.002)
            if not self.homeward and consistent[seg]:
                profile[cell] = (free[seg].copy(),curve[seg].copy())
            elif self.homeward and self.nodule_weight[seg]>.3 and self.loss[3*seg:3*seg+3].max()>.20:
                sample = profile.get(round((station+.22*speed)/.002))
                if sample is not None:
                    wanted,loaded = sample
                    unloaded = np.clip((.27-np.linalg.norm(loaded-wanted))/.13,0.,1.)
                    weight = .85*self.nodule_weight[seg]*unloaded
                    command_curve[seg] += weight*(wanted+.7*(loaded-curve[seg])-command_curve[seg])
        desired = command_curve-self.counterbend(field,tangent)
        effort = (desired.ravel()@self.inverse).reshape(3,3)
        floor = np.max((1.-effort)/self.common,axis=1,keepdims=True)
        ceiling = np.min((112.*(1-self.loss.reshape(3,3))-effort)/self.common,axis=1,keepdims=True)
        effort += self.common*np.maximum(floor,np.minimum(floor+17.,ceiling))
        difference = effort-self.pressure-self.drag*self.memory
        travel = difference/(1+self.drag)
        change = difference-self.drag*(np.clip(self.memory+travel,-self.width,self.width)-self.memory)
        target_p = self.pressure+change
        if self.previous is None:
            self.previous = self.pressure.copy()
        trend = np.clip(target_p-self.previous,-5,5)
        self.previous += .48*(target_p-self.previous)
        valves = (self.previous+trend*np.minimum(.50/self.alpha,4.8))/(1-self.loss.reshape(3,3))
        return [*np.clip(valves,0,120).ravel(),feed,aim]


def main():
    print('READY',flush=True)
    for line in sys.stdin:
        packet = json.loads(line)
        if packet['type']=='close':
            print('{"ok":true}',flush=True)
            return
        if packet['type']=='reset':
            controller = Controller()
            reply = {'ok':True}
        else:
            reply = {'action':controller.process(packet['t'],packet['obs'])}
        print(json.dumps(reply,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
