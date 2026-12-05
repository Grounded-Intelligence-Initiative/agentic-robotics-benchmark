"""Five-axis inspection vehicle and a clocked forward/downward acoustic imaging head."""

from base64 import b64encode
from math import atan, atan2, cos, exp, hypot, pi, sin, sqrt

import numpy as np


DT = 0.2
DRY_MASS = 26.
SURGE_MASS, SWAY_MASS, HEAVE_MASS = (DRY_MASS + added for added in (6., 38., 38.))
AZ = np.deg2rad(np.arange(-62, 63, 4))[:, None]
EL = np.deg2rad([-14,-7,0,7,14,21,28,35,42,49,56,64,72,82,94,108])
FWD, SIDE, DOWN = np.broadcast_arrays(np.cos(AZ)*np.sin(EL), np.sin(AZ), np.cos(AZ)*np.cos(EL))
GRID = np.arange(-32, 281, 0.25)


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


class Mission:
    def __init__(self, site, bench=False):
        rng = np.random.default_rng(site)
        draw = rng.uniform
        self.length = float(draw(82, 96) if bench else draw(170, 225))
        self.limit = round((170 + self.length * 2.02) / DT)
        self.lag = draw(0.43, 0.62)
        self.trim = draw(-0.14, 0.14)
        self.moment = draw(-0.14, 0.14)
        self.loss = draw(.35, .50)
        self.fault_unit = int(rng.integers(4))
        self.fault_x = self.length * draw(.32, .51)
        self.bias = rng.uniform(-0.00045, 0.00045, 3).tolist()
        self.pressure_bias = draw(-0.08, 0.08)
        self.scale = draw(0.999, 1.001)
        self.echo_rate = draw(.14, .20)
        self.drift = draw(-0.16, 0.16), draw(-0.09, 0.09)
        self.shear = draw(.07, .11) * rng.choice([-1, 1])
        self.phase = draw(-pi, pi)
        self.trench = self.length * draw(0.42, 0.57)
        self.sand_width = draw(10, 17)
        ramp = np.clip((GRID-7)/10, 0, 1)
        ramp = ramp*ramp*(3-2*ramp)
        wave = draw(.042, .064)
        amplitude = draw(2.5, 3.8)
        layout = np.random.default_rng(rng.bit_generator.jumped(2))
        self.hub = round(layout.uniform(55,85) if not bench else layout.uniform(31,39), 1)
        self.leg = int(layout.choice([-1,1]))
        self.fork_grade = np.tan(np.deg2rad(layout.uniform(14,22)))
        self.stub_end = max(self.hub+12 if bench else 170.,self.length-layout.uniform(6,14))
        bend = ramp*(amplitude*(np.sin((GRID-7)*wave+self.phase)-sin(self.phase))+1.05*np.sin((GRID-7)*.097))
        approach = np.clip((self.hub-9-GRID)/16,0,1)
        bend *= approach**3*(10-15*approach+6*approach**2)
        bend += self.leg*self.fork_grade*np.maximum(0,GRID-self.hub)
        route = np.r_[0., GRID[(GRID>0)&(GRID<self.length)],self.length]
        self.capacity = .49+.0285*np.hypot(np.diff(route),np.diff(np.interp(route,GRID,bend))).sum()
        exposure = layout.uniform(-1,1,2)
        grades = np.sign(exposure)*(np.array([2.6,3.5])+abs(exposure)*[1.4,1.5])
        self.along_grade,self.cross_grade = np.tan(np.deg2rad(grades))
        launch = np.clip((23-GRID)/12,0,1)
        launch *= launch*(3-2*launch)
        self.bank = .025+(self.cross_grade-.025)*launch
        bottom = 14.2 + ramp*(.85*np.sin(GRID*.068+self.phase)-1.6*np.exp(-((GRID-self.length*.66)/11)**2))
        bottom += self.along_grade*(GRID-2)*launch
        axis_depth = bottom-.32
        count = 4 if bench else int(rng.integers(4,6))
        kinds = rng.permutation(np.arange(count)%4)
        positions = np.r_[np.linspace(9 if bench else 15,self.hub-(9 if bench else 14),2),np.linspace(self.hub+(12 if bench else 20),self.length-14,count-2)] + draw(-2,2,count)
        self.stations = list(zip(positions,kinds))
        gaps = .5*(positions[1:]+positions[:-1])
        sand_site = min(gaps,key=lambda pos:abs(pos-self.trench))
        self.trench = .25*self.trench+.75*sand_site
        bottom += .30*np.exp(-((GRID-self.trench)/self.sand_width)**2)
        self.risers = []
        for pos in (gaps[0],gaps[-1]):
            self.risers.append((pos, np.interp(pos,GRID,bend)+draw(-.16,.16), draw(.32,.43)))
        self.arches = []
        blocked = [*positions,self.hub,*(px for px,_,_ in self.risers)]
        for section in np.array_split(GRID[(GRID>10)&(GRID<self.length-7)],count-2):
            room = np.abs(section[:,None]-blocked).min(axis=1)
            pos = layout.choice(section[room>=min(room.max(),9.)])
            self.arches.append((pos,np.interp(pos,GRID,bend),np.interp(pos,GRID,axis_depth)-.34-layout.uniform(1.65,2.05)))
            blocked.append(pos)

        encrustation = np.random.default_rng(rng.bit_generator.jumped())
        joints = np.arange(9.,self.length-5.,9.5)
        joints += encrustation.uniform(-2.,2.,len(joints))
        self.patches = [(pos,int(encrustation.integers(2))) for pos in joints if min(abs(positions-pos))>4.5]
        self.spur = (gaps[1]+3, draw(.68,1.10)*rng.choice([-1,1]))
        features = [4.,self.length-3,self.spur[0],*positions,self.hub,*(px for px,_,_ in self.arches),*(px for px,_,_ in self.risers),*(px for px,_ in self.patches)]
        clearance = np.min(np.abs(GRID[:,None]-features),axis=1)
        quiet = clearance-11*np.abs(np.gradient(bend,.25))-22*np.abs(np.gradient(np.gradient(bend,.25),.25))
        quiet[(GRID<17)|(GRID>self.length-7)] = -1000
        self.burials = [(GRID[np.argmax(quiet)], 2.8)]
        for center,width in self.burials:
            bottom -= .88*np.exp(-((GRID-center)/width)**4)
        for pos, kind in self.stations:
            if kind == 3:
                bottom += 1.25*np.exp(-((GRID-pos)/2.65)**4)
        self.collar_echoes = [(pos,True) for pos,_ in self.patches]+[(pos,False) for pos,kind in self.stations if kind==0]
        self.profile = np.stack((bend, axis_depth, bottom), 1)
        self.bottom_intercept = bottom-self.bank*bend
        self.gradient = np.gradient(self.profile, .25, axis=0)
        self.rocks = []
        stub_tip = -self.leg*self.fork_grade*(self.stub_end-self.hub)
        self.rocks.append((self.stub_end,stub_tip,np.interp(self.stub_end,GRID,self.bottom_intercept)+self.bank[-1]*stub_tip,1.6,1.2,1.6))
        for pos in np.linspace(12, self.length - 6, 11) + draw(-3, 3, 11):
            lateral = draw(2.25, 3.9) * rng.choice([-1, 1])
            self.rocks.append((pos, np.interp(pos, GRID, bend) + lateral,
                               np.interp(pos, GRID, bottom) + np.interp(pos,GRID,self.bank)*lateral,
                               draw(.65, 1.20), draw(.40, .68), draw(.48, 1.10)))
        for along,across in ((-2.3,1.2),(1.7,-1.5)):
            pos = self.stub_end+along
            side = stub_tip-self.leg*self.fork_grade*along+across
            floor = np.interp(pos,GRID,self.bottom_intercept)+self.bank[-1]*side
            self.rocks.append((pos,side,floor,1.25,.80,1.05))

        self.x, self.y, self.z = 2., 0., 12.
        self.theta = self.psi = self.rate = self.yaw_rate = 0.
        self.vx = self.vy = self.vz = 0.
        self.acc = (0., 0., 0.)
        self.act = [0.] * 4
        self.watts = 28.
        self.noise = rng.standard_normal((self.limit + 1, 87))
        self.ping_draws = rng.random(self.limit // 10 + 1)
        self.wh = self.capacity + draw(-.12, .12)
        self.step = 0
        self.status = 'running'
        self.completed = set()
        self.dwell = [0] * count
        self.covered = set()
        self.bins = int((self.length - 4) // 5)
        self.end_seen = False
        clocking = draw(-1, 1)
        self.mount = np.deg2rad(3. + 2.*abs(clocking)) * (1 if clocking > 0 else -1)
        self.roll, self.tilt = np.deg2rad([draw(4.8,7)*rng.choice([-1,1]), draw(2,4)*rng.choice([-1,1])])
        side = cos(self.roll)*SIDE-sin(self.roll)*DOWN
        vertical = sin(self.roll)*SIDE+cos(self.roll)*DOWN
        self.clocking = np.deg2rad(layout.uniform(-6,6))
        ahead = cos(self.tilt)*FWD+sin(self.tilt)*vertical
        self.rays = (cos(self.clocking)*ahead-sin(self.clocking)*side, sin(self.clocking)*ahead+cos(self.clocking)*side, -sin(self.tilt)*FWD+cos(self.tilt)*vertical)
        self.texture = rng.standard_normal((73,32,16)).astype(np.float32)
        self.plume = None
        self.gains = draw(.95, 1.05, 4).tolist()
        self.eff = self.gains.copy()
        self.trim = (.06 + .4*abs(self.trim)) * (1 if self.trim > 0 else -1)
        self.moment = (.20 + .45*abs(self.moment)) * (1 if self.moment > 0 else -1)
        if bench:
            self.wh += 1.8

    def section(self):
        index = int(clamp((self.x + 32) * 4, 0, len(GRID) - 2))
        delta = clamp(self.x - GRID[index], 0, .25)
        center, axis, bed = self.profile[index] + delta * self.gradient[index]
        slope, axis_grade, bed_grade = self.gradient[index]
        cross_grade = self.bank[index]
        bed += cross_grade * (self.y - center)
        return center, axis, bed, slope, axis_grade, bed_grade - cross_grade * slope

    def current(self):
        onset = clamp(self.x / 12, 0, 1)
        eddy = exp(-((self.x - self.trench) / 17) ** 2)
        return (onset * (self.drift[0] + .11 * sin(self.x * .045 + self.z * .21)),
                onset * (self.drift[1] + .046 * sin(self.x * .09 + self.phase) +
                         self.shear * eddy * cos(.36 * (self.z - 12) + self.y * .12))*.78)

    def image(self, center, axis, bed, slope, axis_grade, grade, cy, sy, ct, st):
        forward, side, down = self.rays
        ahead, dz = ct*forward+st*down, ct*down-st*forward
        dx, dy = cy*ahead-sy*side, sy*ahead+cy*side
        bank = self.bank[int(clamp((self.x+32)*4,0,len(GRID)-1))]
        ranges = (bed-self.z)/np.maximum(.001,dz-grade*dx-bank*dy)
        if any(abs(pos-self.x)<10 for pos,width in self.burials) or any(kind==3 and abs(pos-self.x)<10 for pos,kind in self.stations):
            near,far = np.zeros_like(dx),np.full_like(dx,14.1)
            for _ in range(9):
                trial = .5*(near+far)
                hit_x = self.x+dx*trial
                bank = np.interp(hit_x,GRID,self.bank) if self.x<37 else .025
                floor = np.interp(hit_x,GRID,self.bottom_intercept)+bank*(self.y+dy*trial)
                deeper = self.z+dz*trial>=floor
                near,far = np.where(deeper,near,trial),np.where(deeper,trial,far)
            ranges = far
        texture = self.texture[self.step%len(self.texture)]
        level = .19+.035*texture
        if self.x>7:
            ground_x,ground_y = self.x+dx*ranges, self.y+dy*ranges
            rubble = np.sin(.19*ground_x+self.phase)+.65*np.sin(1.2*ground_y-.27*ground_x) > -.25
            glint = rubble & (texture>.42)
            level[glint] = .61+.073*np.sin(4.3*ground_x[glint]+5.1*ground_y[glint])
        def tube(offset, tangent, radius, start, end, axis_z, grade_z, active, collars=None):
            norm = hypot(1,tangent)
            cross, vert = (dy-tangent*dx)/norm, dz-grade_z*dx
            lateral, height = (self.y-offset)/norm, self.z-axis_z
            coeff = cross*cross+vert*vert
            dot = lateral*cross+height*vert
            disc = dot*dot-coeff*(lateral*lateral+height*height-radius*radius)
            distance = (-dot-np.sqrt(np.maximum(0,disc)))/np.maximum(.0001,coeff)
            hit_x = self.x+dx*distance
            visible = (disc>=0)&(distance>0)&(distance<ranges)
            if collars is not None:
                for pos,rough in collars:
                    hit = visible & (abs(hit_x-pos)<=1.25)
                    ranges[hit] = distance[hit]
                    level[hit] = .70+.10*texture[hit] if rough else .64+.037*texture[hit]
                return
            hit = visible & (hit_x>=start)&(hit_x<=end)
            ranges[hit] = distance[hit]
            level[hit] = .64+.037*texture[hit]
            if active:
                for pos,kind in self.stations:
                    if abs(self.x-pos)<13 and kind != 3:
                        face = (lateral+cross*distance)*(1 if kind==2 else -1)
                        band = hit & (abs(hit_x-pos)<(1.0 if kind else 1.8))
                        if kind:
                            band &= face>.09
                            level[band] -= .19
                        else:
                            level[band] += .07*texture[band]
        if abs(self.x-self.hub)<15:
            tube(0.,0.,.34,self.hub-12,self.hub,axis,axis_grade,True)
            if self.x<self.hub-6:
                tube(center,slope,.34,1.,self.hub-12,axis,axis_grade,True)
            tube(self.leg*self.fork_grade*(self.x-self.hub),self.leg*self.fork_grade,.34,self.hub,self.length-1,axis,axis_grade,True)
        else:
            tube(center,slope,.34,1.,self.length-1.,axis,axis_grade,True)
        if self.hub-14<self.x<self.stub_end+14:
            stub = -self.leg*self.fork_grade*(self.x-self.hub)
            delta = .025*(stub-self.leg*self.fork_grade*(self.x-self.hub))
            tube(stub,-self.leg*self.fork_grade,.34,self.hub,self.stub_end,axis+delta,axis_grade-.05*self.leg*self.fork_grade,False)
        collars = [(pos,rough) for pos,rough in self.collar_echoes if abs(pos-self.x)<12]
        if collars:
            tube(center,slope,.46,0.,0.,axis,axis_grade,False,collars)
        pos, tangent = self.spur
        if abs(pos-self.x)<17:
            offset = np.interp(pos,GRID,self.profile[:,0])+tangent*(self.x-pos)
            tube(offset,tangent,.32,pos-5,pos+6,axis-.035,axis_grade,False)
        for index,(rx,ry,rz,length,width,high) in enumerate(self.rocks):
            if abs(rx-self.x)>13:
                continue
            ox, oy, oz = self.x-rx, self.y-ry, self.z-rz
            coeff = (dx/length)**2+(dy/width)**2+(dz/high)**2
            dot = ox*dx/length**2+oy*dy/width**2+oz*dz/high**2
            disc = dot**2-coeff*((ox/length)**2+(oy/width)**2+(oz/high)**2-1)
            distance = (-dot-np.sqrt(np.maximum(0,disc)))/coeff
            hit = (disc>=0)&(distance>0)&(distance<ranges)
            ranges[hit] = distance[hit]
            level[hit] = (.65 if index%3 else .27)+.045*texture[hit]
        for rx,ry,radius in self.risers:
            if abs(rx-self.x)>15:
                continue
            ox, oy = self.x-rx, self.y-ry
            coeff, dot = dx*dx+dy*dy, ox*dx+oy*dy
            disc = dot*dot-coeff*(ox*ox+oy*oy-radius*radius)
            distance = (-dot-np.sqrt(np.maximum(0,disc)))/np.maximum(.0001,coeff)
            hit = (disc>=0)&(distance>0)&(distance<ranges)
            ranges[hit] = distance[hit]
            level[hit] = .66+.035*texture[hit]
        if abs(self.x-self.length)<16:
            low, high = self.length-2.8,self.length
            mid = np.interp(high, GRID,self.profile[:,0])
            top = np.interp(high, GRID,self.profile[:,1])-.50
            near, far = np.full_like(dx,-1e6),np.full_like(dx,1e6)
            for origin,direction,left,right in ((self.x,dx,low,high),(self.y,dy,mid-1.,mid+1.),(self.z,dz,top,top+.85)):
                safe = np.where(abs(direction)<1e-9,1e-9,direction)
                first, last = (left-origin)/safe,(right-origin)/safe
                near,far = np.maximum(near,np.minimum(first,last)),np.minimum(far,np.maximum(first,last))
            hit = (near>0)&(near<=far)&(near<ranges)
            ranges[hit] = near[hit]
            level[hit] = .64+.034*texture[hit]
        for pos,mid,depth in self.arches:
            if abs(pos-self.x)>14:
                continue
            inv_x,inv_y,inv_z = (1/np.where(abs(component)<1e-9,1e-9,component) for component in (dx,dy,dz))
            x1,x2 = (pos-.38-self.x)*inv_x,(pos+.38-self.x)*inv_x
            front,back = np.minimum(x1,x2),np.maximum(x1,x2)
            for left,right,top,base in ((mid-3.2,mid+3.2,depth-.82,depth),(mid-3.2,mid-2.94,depth,bed+1),(mid+2.94,mid+3.2,depth,bed+1)):
                y1,y2 = (left-self.y)*inv_y,(right-self.y)*inv_y
                z1,z2 = (top-self.z)*inv_z,(base-self.z)*inv_z
                near = np.maximum(front,np.maximum(np.minimum(y1,y2),np.minimum(z1,z2)))
                far = np.minimum(back,np.minimum(np.maximum(y1,y2),np.maximum(z1,z2)))
                hit = (near>0)&(near<=far)&(near<ranges)
                ranges[hit] = near[hit]
                level[hit] = .67+.035*texture[hit]
        if abs(self.x)<14:
            pad = ((self.x+dx*ranges>-5)&(self.x+dx*ranges<6))&(abs(self.y+dy*ranges)<.70)&(level<.4)
            level[pad] = .53+.045*texture[pad]
        strength = self.silt()
        valid = (ranges>=.08)&(ranges<=14)&(texture>strength*3.9-3.6)
        ranges = np.where(valid,ranges+(.005+.23*strength)*texture,0.)
        energy = np.where(valid,level*(1-.83*strength)+strength*.09*texture,0.)
        return {'range_mm': b64encode(np.clip(ranges*1000,0,14000).astype('<u2')).decode(),
                'intensity_u8': b64encode(np.clip(energy*255,0,255).astype('u1')).decode()}

    def silt(self):
        if self.plume:
            px,py,when = self.plume
            return max(0,1-(self.step-when)*DT/4.2)*exp(-((px-self.x)**2+(py-self.y)**2)/5)
        return 0.

    def observe(self):
        noise = self.noise[self.step]
        center, axis, bed, slope, axis_grade, grade = self.section()
        cy, sy, ct, st = cos(self.psi), sin(self.psi), cos(self.theta), sin(self.theta)
        norm = hypot(1,slope)
        lateral, height = (self.y-center)/norm,self.z-axis
        sonar = self.image(center,axis,bed,slope,axis_grade,grade,cy,sy,ct,st)
        potential, optical, magnetic_gain = -805., .45, 1.
        differential = axial = optical_delta = 0.
        near_field = exp(-max(0.,abs(height)-1.8)**2/1.6)
        scrap_field = 0.
        for pos,kind in self.stations:
            if abs(pos-self.x)<10 and kind != 3:
                side = (0.,-.31,.31)[kind]
                strength = (-135. if kind==0 else 148.)*near_field*exp(-((self.x-pos)/3.1)**2)
                footprint = exp(-((lateral-side)/1.35)**2)
                potential += strength*footprint
                def gradient(along,across):
                    return strength*sum(sign*exp(-((lateral+sign*across-side)/1.35)**2-((2*(self.x-pos)+sign*along)*sign*along)/3.1**2) for sign in (-1,1))
                transverse = gradient(-.38*sy,.38*(cy+sy*slope)/norm)
                differential += transverse
                axial += gradient(.38*cy,.38*(sy-cy*slope)/norm)
                optical_delta += transverse*(.14/-148 if kind==0 else -.22/148)
                optical += (.14 if kind==0 else -.22)*footprint*abs(strength)/148.
                magnetic_gain += .8*footprint
        for index,(rx,ry,*_) in enumerate(self.rocks):
            if index%3 and abs(rx-self.x)<6:
                scrap = near_field*exp(-((self.x-rx)/1.7)**2-((self.y-ry)/1.4)**2)
                potential += 121*scrap
                def scrap_gradient(along,across):
                    return 121*near_field*sum(sign*exp(-((self.x-rx+sign*along)/1.7)**2-((self.y-ry+sign*across)/1.4)**2) for sign in (-1,1))
                differential += scrap_gradient(-.38*sy,.38*cy)
                axial += scrap_gradient(.38*cy,.38*sy)
                scrap_field += 1.6*scrap
        for pos, kind in self.patches:
            if abs(self.x-pos)<7:
                contrast = near_field*(.12,-.20)[kind]
                optical += contrast*exp(-((self.x-pos)/1.8)**2-lateral*lateral)
                baseline = .38*(cy+sy*slope)/norm
                optical_delta += contrast*sum(sign*exp(-((self.x-pos-sign*.38*sy)/1.8)**2-(lateral+sign*baseline)**2) for sign in (-1,1))
        receivers = []
        transmission = clamp((22-abs(self.x-self.hub-5))/6,0,1)
        for offset in (-.38,.38):
            distance2 = (self.x-offset*sy-self.hub-5)**2+(self.y+offset*cy-self.leg*5*self.fork_grade)**2+(height+.25)**2
            receivers.append(round(.4+transmission*180./(1+distance2)+.006*noise[2+len(receivers)],3))
        horizontal = cy * self.vx + sy * self.vy
        body_velocity = (ct * horizontal - st * self.vz, -sy * self.vx + cy * self.vy,
                         st * horizontal + ct * self.vz)
        altitude = bed - self.z
        locked = (.25 < altitude <= 6.5 and abs(self.theta) < .32 and abs(grade) < .40 and
                  abs(self.x - self.trench) > self.sand_width / 2 and
                  all(abs(self.x-center_x) > width*.5 for center_x,width in self.burials))
        dvl = {'valid': bool(locked), 'velocity_mps': None, 'altitudes_m': None}
        if locked:
            forward, starboard, down = body_velocity
            if abs(abs(self.x-self.trench)-self.sand_width/2)<2.4:
                forward, starboard = .62*forward, starboard+.23
            mount_cos, mount_sin = cos(self.mount), sin(self.mount)
            measured = [mount_cos*forward + mount_sin*starboard, -mount_sin*forward + mount_cos*starboard, down]
            dvl['velocity_mps'] = (measured + .015 * noise[64:67]).round(4).tolist()
            bank = self.bank[int(clamp((self.x+32)*4,0,len(GRID)-1))]
            along, across = grade*cy+bank*sy, bank*cy-grade*sy
            normal_x,normal_y,normal_z = -along*ct-st,-across,ct-along*st
            head_x,head_y = mount_cos*normal_x+mount_sin*normal_y,mount_cos*normal_y-mount_sin*normal_x
            dvl['altitudes_m'] = (altitude / (normal_z + .57735*np.array([head_x,-head_x,head_y,-head_y])) + .004*noise[67:71]).round(3).tolist()
        ax, ay, az = self.acc
        forward = ax * cy + ay * sy
        acceleration = [ct * forward - st * (az - 9.81), -ax * sy + ay * cy, st * forward + ct * (az - 9.81)]
        gyro = [ -st * self.yaw_rate, self.rate, ct * self.yaw_rate ]
        distance2 = lateral**2 + height**2 + .18
        cross_field = magnetic_gain * 4.9 * (2 * lateral**2 / distance2 - 1) / distance2
        down_field = magnetic_gain * 4.9 * (2 * lateral * height / distance2) / distance2
        taper = clamp(1 - (sqrt(distance2) - 3.) / 1.5, 0, 1) if 1 <= self.x <= self.length else 0.
        north, east = 1 - taper * slope * cross_field / norm, taper * cross_field / norm
        east += scrap_field
        field_z = .48 + taper * down_field + .45*scrap_field
        steel_distance = abs(lateral)
        if self.hub<=self.x<=self.stub_end:
            stub = -self.leg*self.fork_grade*(self.x-self.hub)
            stub_norm = hypot(1,self.fork_grade)
            across = (self.y-stub)/stub_norm
            dz = height-.025*(stub-center)
            distance2 = across**2+dz**2+.18
            field = 4.9*clamp((4.5-sqrt(distance2))/1.5,0,1)/distance2
            transverse = field*(2*across**2/distance2-1)/stub_norm
            north += self.leg*self.fork_grade*transverse
            east += transverse
            field_z += field*2*across*dz/distance2
            steel_distance = min(steel_distance,abs(across))
        forward = north * cy + east * sy
        mag = [ct * forward - st * field_z, -north * sy + east * cy, st * forward + ct * field_z]
        ping = None
        if self.step % 10 == 0:
            reflected = self.ping_draws[self.step // 10] < self.echo_rate and steel_distance < 8 and self.x > 8
            slant = sqrt(self.x**2 + self.y**2 + (self.z-12)**2)
            delay = (9 + 12*abs(noise[77])) if reflected else 0.
            deflection = .24*sin(self.x*.14+self.phase) if reflected else 0.
            ping = {'range_m': round(max(.01, self.scale * slant + delay + .14 * noise[77]), 3),
                    'bearing_rad': round(wrap(atan2(self.y, self.x) + deflection + (.11 / max(2, slant) + .0005) * noise[78]), 6)}
        rpm = [round(2200 * np.sign(cmd) * sqrt(abs(cmd)*gain) + 4*err) for cmd,gain,err in zip(self.act,self.eff,noise[79:83])]
        amps = [round(max(0., .22 + 3.8 * abs(cmd) * (2-gain) + .025*err), 3) for cmd,gain,err in zip(self.act,self.eff,noise[83:87])]
        return {'pressure_depth_m': round(self.z + self.pressure_bias + .035 * sin(self.step*.0013) + .009 * noise[71], 3),
                'imu': {'gyro_radps': (np.array(gyro) + self.bias + .002 * noise[72:75]).round(5).tolist(),
                        'accel_mps2': (acceleration + .025 * noise[74:77]).round(4).tolist()},
                'magnetometer': (mag + .004 * noise[68:71]).round(5).tolist(), 'dvl': dvl,
                'sonar': sonar, 'cp_mv': round(potential+1.7*noise[0],1),
                'cp_delta_mv':round(differential+.65*noise[4],2),'cp_axial_mv':round(axial+.65*noise[6],2), 'flow_band_pa2':receivers,
                'optical_albedo': round((1-self.silt())*(optical+.009*noise[1])+self.silt()*(.28+.12*noise[5]),3),
                'optical_delta': round((1-self.silt())*(optical_delta+.002*noise[7])+self.silt()*.085*noise[8],4),'usbl': ping,
                'power': {'remaining_wh': round(self.wh, 4), 'watts': round(self.watts, 3), 'rpm': rpm, 'amps': amps}}

    def advance(self, commands):
        if self.x >= self.fault_x:
            self.eff[self.fault_unit] = self.gains[self.fault_unit] * (1 - self.loss)
        self.act = [old + self.lag * (new-old) for old,new in zip(self.act,commands)]
        port, stbd, fore, aft = [cmd * gain * (1 if cmd >= 0 else .75) for cmd,gain in zip(self.act,self.eff)]
        cy, sy, ct, st = cos(self.psi), sin(self.psi), cos(self.theta), sin(self.theta)
        cx, cross = self.current()
        horiz = cy * (self.vx-cx) + sy * (self.vy-cross)
        surge, sway, heave = ct * horiz - st * self.vz, -sy * (self.vx-cx) + cy * (self.vy-cross), st * horiz + ct * self.vz
        guard_area = min(3., (abs(surge)/1.14)**4)*max(0.,.94-min(self.eff))
        guard_drag = (32 if self.fault_unit>=2 else 9)*guard_area
        surge_acc = (31.36 * (port+stbd) - (4.48+(14.08+guard_drag)*abs(surge))*surge) / SURGE_MASS
        sway_acc = -(54.4+70.4*abs(sway))*sway / SWAY_MASS
        heave_acc = (51.2 * (fore+aft) - (46.08+40.96*abs(heave))*heave) / HEAVE_MASS
        horiz = ct*surge_acc + st*heave_acc
        ax, ay, az = cy*horiz - sy*sway_acc, sy*horiz + cy*sway_acc, -st*surge_acc + ct*heave_acc + self.trim
        self.acc = ax, ay, az
        self.vx += DT*ax
        self.vy += DT*ay
        self.vz += DT*az
        shroud_load = max(0., .94-min(self.eff)) * surge*abs(surge)
        shroud_side = (1, -1, 1, -1)[self.fault_unit]
        self.yaw_rate += DT*(1.55*(port-stbd + shroud_side*1.24*shroud_load) - (1.65+.48*abs(self.yaw_rate))*self.yaw_rate)
        self.rate += DT*(1.05*(aft-fore) + self.moment + .32*shroud_side*shroud_load - 1.85*sin(self.theta) - 1.42*self.rate)
        self.psi = wrap(self.psi + DT*self.yaw_rate)
        self.theta += DT*self.rate
        self.x += DT*self.vx
        self.y += DT*self.vy
        self.z += DT*self.vz
        self.watts = 28 + sum(rating * abs(cmd)**3 * (2-gain)**2.35 for cmd,gain,rating in
                              zip(self.act,self.eff,(112,112,78,78)))
        self.wh = max(0., self.wh - self.watts*DT/3600)
        self.step += 1
        self.record_progress()

    def record_progress(self):
        """Sample clearance, the camera exposure window, survey intervals and cage entry."""
        center, axis, bed, slope, _, _ = self.section()
        lateral = abs(self.y-center) / sqrt(1+slope*slope)
        standoff = axis-.34-self.z
        clearance = bed-self.z
        if 1 <= self.x <= self.length and lateral < .34:
            clearance = min(clearance, axis-sqrt(.34**2-lateral**2)-self.z)
        if self.hub<=self.x<=self.stub_end:
            stub = -self.leg*self.fork_grade*(self.x-self.hub)
            radius = abs(self.y-stub)/hypot(1,self.fork_grade)
            if radius<.34:
                clearance = min(clearance,axis+.025*(stub-center)-sqrt(.34**2-radius**2)-self.z)
        for pos,mid,depth in self.arches:
            along = max(0.,abs(self.x-pos)-.38)
            across = max(0.,abs(self.y-mid)-3.2)
            above = max(0.,depth-.82-self.z,self.z-depth)
            if along**2+across**2+above**2<.30**2 or (self.z>=depth and hypot(along,max(across,2.94-abs(self.y-mid)))<.30):
                clearance = 0.
        for rx, ry, rz, length, width, high in self.rocks:
            if abs(self.x-rx) < length:
                disc = 1-((self.x-rx)/length)**2-((self.y-ry)/width)**2
                if disc > 0:
                    clearance = min(clearance, rz-high*sqrt(disc)-self.z)
        if bed-self.z < .85 or (max(self.act[2:])>.70 and bed-self.z<2.8):
            self.plume = self.x,self.y,self.step
        junction,branch = self.spur
        if junction-5<=self.x<=junction+6:
            offset = np.interp(junction,GRID,self.profile[:,0])+branch*(self.x-junction)
            radius = abs(self.y-offset)/hypot(1,branch)
            if radius<.32:
                clearance = min(clearance,axis-.035-sqrt(.32**2-radius**2)-self.z)
        for rx,ry,radius in self.risers:
            if hypot(self.x-rx,self.y-ry)<radius+.30:
                clearance = 0.
        for pos,_ in self.collar_echoes:
            if abs(self.x-pos)<1.25 and lateral<.46:
                clearance = min(clearance,axis-sqrt(.46**2-lateral**2)-self.z)
        if self.length-2.8<=self.x<=self.length and abs(self.y-np.interp(self.length,GRID,self.profile[:,0]))<1.:
            clearance = min(clearance,np.interp(self.length,GRID,self.profile[:,1])-.50-self.z)
        speed = hypot(self.vx, self.vy)
        signed = (self.y-center)/sqrt(1+slope*slope)
        heading = wrap(self.psi-atan(slope))
        for idx, (pos, kind) in enumerate(self.stations):
            if kind in (1,2):
                flank = -1 if kind==1 else 1
                view = .45<=flank*signed<=1.10 and .35<=standoff<=1.05 and -.78<=flank*heading<=.32
            else:
                low, high = (.65,1.20) if kind==3 else (.75,1.40)
                view = lateral<=.45 and low<=standoff<=high and abs(heading)<=.43
            if abs(self.x-pos)<=1.20 and view and speed<=.35:
                self.dwell[idx] += 1
                if self.dwell[idx] >= 15:
                    self.completed.add(idx)
            else:
                self.dwell[idx] = 0
        section = int((self.x-4)//5)
        if 0 <= section < self.bins and lateral <= (2.1 if any(abs(self.x-px)<5 for px,_,_ in self.risers) else 1.4) and .60 <= standoff <= 2.5:
            self.covered.add(section)
        self.end_seen |= self.length-3.5 <= self.x <= self.length+.5 and lateral <= 1.4 and .60 <= standoff <= 2.5
        if clearance < .50 or self.z < 0:
            self.status = 'collision'
        elif self.wh <= 0:
            self.status = 'depleted'
        elif (self.end_seen and abs(self.x) <= .65 and abs(self.y) <= .14 and abs(self.z-12) <= .35
              and abs(wrap(self.psi-pi)) <= .20 and abs(self.theta) <= .030 and hypot(speed,self.vz) <= .35):
            self.status = 'docked'
        elif self.step >= self.limit:
            self.status = 'timeout'

    def result(self):
        coverage = len(self.covered)/self.bins
        inspected = len(self.completed)
        fraction = inspected / len(self.stations)
        quality = .05*coverage+.10*fraction+.85*coverage*(self.status=='docked' and inspected==len(self.stations))
        return {'quality': quality if self.status not in ('collision','depleted') else 0.,
                'status': self.status, 'inspected': inspected, 'stations': len(self.stations),
                'coverage': coverage, 'remaining_wh': round(self.wh, 3), 'steps': self.step}
