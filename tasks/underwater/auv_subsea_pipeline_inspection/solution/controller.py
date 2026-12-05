"""Pipeline survey: acoustic centerline fixes, bottom-track navigation and thrust allocation."""

from base64 import b64decode
from bisect import bisect_left
import json
from math import asin, atan, atan2, cos, hypot, pi, sin, sqrt
import numpy as np
import sys


DT = .2
AZ = np.deg2rad(np.arange(-62,63,4))[:,None]
EL = np.deg2rad([-14,-7,0,7,14,21,28,35,42,49,56,64,72,82,94,108])
RAYS = np.stack(np.broadcast_arrays(np.cos(AZ)*np.sin(EL),np.sin(AZ),np.cos(AZ)*np.cos(EL)),axis=-1)


def clip(value, limit=1.):
    return min(limit, max(-limit, value))


def median(values):
    ordered = np.sort(values)
    return float(ordered[(ordered.size-1)//2]+ordered[ordered.size//2])*.5


def wrap(angle):
    return (angle + pi) % (2*pi) - pi


class Pilot:
    def __init__(self):
        self.x, self.y, self.yaw, self.pitch = 2., 0., 0., 0.
        self.vx = self.vy = self.vz = self.water_speed = 0.
        self.water_x = self.water_y = 0.
        self.current_x = self.current_y = 0.
        self.eta = [1.] * 4
        self.xs, self.ys, self.zs = [0.], [0.], [12.]
        self.odo_x, self.odo_y = 2., 0.
        self.local_xs, self.local_ys = [0.], [0.]
        self.slope = self.curvature = self.zgrade = 0.
        self.station = None
        self.serviced = -10.
        self.phase = 'survey'
        self.trim = self.moment = 0.
        self.prev_depth = self.depth_zero = None
        self.last_tick = -1
        self.last_offset = None
        self.cross_velocity = 0.
        self.mount = 0.
        self.alignment_fix = None
        self.sonar_rays = None
        self.calibration = None
        self.sector = self.branch = 0
        self.fork_x = None
        self.last_echo = None
        self.pose_time = 0
        self.beams = []
        self.piles = []
        self.yaw_bias = self.prev_rate = 0.
        self.shaft_scale = 2200.
        self.last_ground = None
        self.coast = 0.
        self.leg_grade = .32
        self.pace = 1.25
        self.cruise = 1.16
        self.drag = .46
        self.motor_idle = .2
        self.motor_span = 4.

    def track(self, pos):
        index = min(len(self.xs)-1, max(1, bisect_left(self.xs,pos)))
        if not index:
            return self.ys[0], self.zs[0]
        scale = clip((pos-self.xs[index-1])/(self.xs[index]-self.xs[index-1]), 5)
        return (self.ys[index-1]+scale*(self.ys[index]-self.ys[index-1]),
                self.zs[index-1]+scale*(self.zs[index]-self.zs[index-1]))

    def navigate(self, obs, steel, dt):
        """Fuse bottom track and acoustics, propagating water-relative motion between fixes."""
        depth = obs['pressure_depth_m']
        if self.depth_zero is None:
            self.depth_zero = depth-12
            self.hotel_watts = obs['power']['watts']
        depth -= self.depth_zero
        pitch_rate, yaw_rate = obs['imu']['gyro_radps'][1:]
        self.pitch += dt*pitch_rate
        self.yaw = wrap(self.yaw + dt*yaw_rate/max(.85,cos(self.pitch)))
        mag = obs['magnetometer']
        compass = atan2(-mag[1], mag[0]*cos(self.pitch)+mag[2]*sin(self.pitch))
        if not steel and abs(hypot(mag[0],mag[1])-1) < .08 and self.phase == 'turn':
            self.yaw += dt*.09*wrap(compass-self.yaw)
        cy, sy = cos(self.yaw), sin(self.yaw)
        speeds = obs['power']['rpm']
        shaft = [(value/self.shaft_scale)*abs(value/self.shaft_scale) for value in speeds]
        if self.last_tick<60:
            moving = [(amps-self.motor_idle)/abs(value) for amps,value in zip(obs['power']['amps'],shaft) if abs(value)>.18]
            if moving:
                self.motor_span += dt*.45*(sum(moving)/len(moving)-self.motor_span)
            if max(abs(value) for value in shaft)<.008:
                self.motor_idle = sum(obs['power']['amps'])/4
        for index,(thrust,amps) in enumerate(zip(shaft,obs['power']['amps'])):
            if abs(thrust) > .055:
                gain = 2*abs(thrust)/(abs(thrust)+max(.005,(amps-self.motor_idle)/self.motor_span))
                self.eta[index] += dt*1.5*(min(1.07,max(.40,gain))-self.eta[index])
        drive = sum(value*(1 if value > 0 else .76) for value in shaft[:2])
        along_water = self.water_x*cy+self.water_y*sy
        across_water = self.water_y*cy-self.water_x*sy
        along_acc = drive-(.15+self.drag*abs(along_water))*along_water
        tilt = asin(clip((obs['imu']['accel_mps2'][0]-along_acc)/9.81))
        self.pitch += dt*.24*(tilt-self.pitch)
        across_acc = -(.8+1.*abs(across_water))*across_water
        self.water_x += dt*(cy*along_acc-sy*across_acc)
        self.water_y += dt*(sy*along_acc+cy*across_acc)
        self.water_speed = self.water_x*cy+self.water_y*sy
        ground = obs['dvl']['velocity_mps']
        if ground and ((self.last_ground is None and self.last_tick>1) or (self.last_ground and abs(ground[1]-self.last_ground[1])>.165 and abs(yaw_rate)<.45)):
            self.coast = 2.9
        self.coast = max(0.,self.coast-dt*max(.12,hypot(self.vx,self.vy)))
        self.tracking = bool(ground and self.coast<=0.)
        if self.tracking:
            forward,side,heave = obs['dvl']['velocity_mps']
            surge = cos(self.mount)*forward - sin(self.mount)*side
            sway = sin(self.mount)*forward + cos(self.mount)*side
            along = surge*cos(self.pitch)+heave*sin(self.pitch)
            self.vx, self.vy = cy*along-sy*sway, sy*along+cy*sway
            self.vz = -surge*sin(self.pitch)+heave*cos(self.pitch)
            if min(self.eta[2:])<.84 and abs(along)>.70 and abs(yaw_rate)<.3:
                speed = along-clip(self.current_x*cy+self.current_y*sy,.18)
                force = drive-.15*speed-(obs['imu']['accel_mps2'][0]-9.81*sin(self.pitch))
                self.drag += dt*.35*(min(1.35,max(.30,force/(speed*abs(speed))))-self.drag)
            self.current_x += dt*.22*(self.vx-self.water_x-self.current_x)
            self.current_y += dt*.22*(self.vy-self.water_y-self.current_y)
        else:
            ax, ay, az = obs['imu']['accel_mps2']
            accel = ax*cos(self.pitch)+az*sin(self.pitch)
            self.vx += dt*(cy*accel-sy*ay+1.35*(self.water_x+self.current_x-self.vx))
            self.vy += dt*(sy*accel+cy*ay+1.1*(self.water_y+self.current_y-self.vy))
            self.vz += min(1.,dt*1.6)*((depth-self.prev_depth)/DT-self.vz) if self.prev_depth is not None else 0.
        self.last_ground = obs['dvl']['velocity_mps']
        if min(self.eta)<.85 and self.water_speed>.55 and dt:
            difference = shaft[0]*(1. if shaft[0]>0 else .76)-shaft[1]*(1. if shaft[1]>0 else .76)
            torque = ((yaw_rate-self.prev_rate)/dt+1.6*yaw_rate)/1.5-difference
            self.yaw_bias += dt*.45*(clip(.5*torque/self.water_speed**2,.45)-self.yaw_bias)
        self.prev_rate = yaw_rate
        self.prev_depth = depth
        self.x += dt*self.vx
        self.y += dt*self.vy
        self.odo_x += dt*self.vx
        self.odo_y += dt*self.vy
        ping = obs['usbl']
        if ping and dt:
            radius = sqrt(max(0.,ping['range_m']**2-(depth-12)**2))
            dx = radius*cos(ping['bearing_rad'])-self.x
            dy = radius*sin(ping['bearing_rad'])-self.y
            matched = self.last_echo and hypot(dx-self.last_echo[0],dy-self.last_echo[1])<1.15
            self.last_echo = dx,dy
            if hypot(dx,dy) <= 1.4 + .007*radius or matched or (self.x<7 and radius<7):
                fix = (self.x+dx,self.y+dy,self.odo_x,self.odo_y)
                if obs['dvl']['valid'] and self.alignment_fix:
                    ax, ay, ox, oy = [new-old for new,old in zip(fix,self.alignment_fix)]
                    if hypot(ox,oy) > 7:
                        correction = wrap(atan2(ay,ax)-atan2(oy,ox))
                        self.mount = clip(self.mount+.32*clip(correction,.10),.10)
                        self.alignment_fix = fix
                else:
                    self.alignment_fix = fix if obs['dvl']['valid'] else None
                dx,dy = clip(dx,1.5),clip(dy,1.5)
                self.x += .48*dx
                self.y += .48*dy
                if self.station is not None:
                    self.station += .48*dx
                if not self.tracking:
                    self.current_x += .035*dx
                    self.current_y += .035*dy
                    self.vx += .09*dx
                    self.vy += .09*dy
                elif self.water_speed > .65:
                    self.yaw = wrap(self.yaw + .042*clip((-sy*dx+cy*dy)/self.water_speed))
        return depth, cy, sy

    def cloud(self, obs, ranges, levels):
        if obs['dvl']['valid'] and (self.sonar_rays is None or (self.last_tick%3==0 and self.phase=='survey' and self.x<5.5)):
            bed = (levels<78)&(ranges>.1)&(ranges<4.1)&(abs(ranges*RAYS[:,:,0])<1.75)
            altitude = median(obs['dvl']['altitudes_m'])
            directions, projections = RAYS[bed], altitude/ranges[bed]
            normal = np.linalg.lstsq(directions,projections,rcond=None)[0]
            inliers = abs(directions@normal-projections)<.022
            if inliers.sum()>20:
                normal = np.linalg.lstsq(directions[inliers],projections[inliers],rcond=None)[0]
            reciprocal = 1/np.asarray(obs['dvl']['altitudes_m'])
            bed_x,bed_y = (reciprocal[::2]-reciprocal[1::2])/(1.1547*reciprocal.mean())
            tilt = -asin(clip(normal[0]/np.linalg.norm(normal)))+atan(bed_x)
            roll = atan2(normal[1],normal[2])-atan(bed_y)
            forward,side,down = RAYS.transpose(2,0,1)
            across,vert = cos(roll)*side-sin(roll)*down,sin(roll)*side+cos(roll)*down
            ahead,down = cos(tilt)*forward+sin(tilt)*vert,-sin(tilt)*forward+cos(tilt)*vert
            height = ranges*(down*cos(self.pitch)-ahead*sin(self.pitch))
            relief = altitude-ranges*(RAYS@normal)
            metal = (levels>110)&(ranges>.1)&(relief>.22)&(relief<.85)&(ahead*ranges<5.5)
            horiz = (ahead*cos(self.pitch)+down*sin(self.pitch))*ranges
            long,trans = horiz[metal],(across*ranges)[metal]
            yaw = 0.
            if len(long)>12:
                vertical = height[metal]
                axis = np.array([median(trans),0.,np.min(vertical)+.34,0.])
                for _ in range(5):
                    transverse = trans-axis[0]-axis[1]*long
                    deep = vertical-axis[2]-axis[3]*long
                    residual = transverse**2+deep**2-.34**2
                    weight = 1./np.maximum(1.,abs(residual)/.018)
                    jac = np.stack((transverse,transverse*long,deep,deep*long),axis=1)*weight[:,None]
                    update = np.linalg.lstsq(jac,.5*residual*weight,rcond=None)[0]
                    axis += np.clip(update,-.12,.12)
                yaw = -self.yaw-atan(axis[1])
            estimate = np.array([roll,tilt,clip(yaw,.15)])
            self.calibration = estimate if self.calibration is None else .80*self.calibration+.20*estimate
            roll,tilt,yaw = self.calibration
            across,vert = cos(roll)*side-sin(roll)*RAYS[:,:,2],sin(roll)*side+cos(roll)*RAYS[:,:,2]
            ahead,down = cos(tilt)*forward+sin(tilt)*vert,-sin(tilt)*forward+cos(tilt)*vert
            self.sonar_rays = (cos(yaw)*ahead-sin(yaw)*across,sin(yaw)*ahead+cos(yaw)*across,down)
        forward,side,down = self.sonar_rays if self.sonar_rays is not None else RAYS.transpose(2,0,1)
        return (cos(self.pitch)*forward+sin(self.pitch)*down)*ranges,side*ranges,(cos(self.pitch)*down-sin(self.pitch)*forward)*ranges

    def deck(self, vert, cross, metal):
        matched = 0
        for index in (1,2,3,4,5):
            selected = metal[:,index]
            if selected.sum()<8:
                continue
            surface = vert[:,index]
            flat = selected & (abs(surface-median(surface[selected]))<.030)
            edges = np.flatnonzero(np.diff(np.r_[False,flat,False]))
            for start,stop in zip(edges[::2],edges[1::2]):
                if stop-start>=8 and np.ptp(cross[start:stop,index])>1.38:
                    matched += 1
                    break
        return matched>=2

    def act(self, tick, obs):
        dt = DT if tick > self.last_tick else 0.
        self.last_tick = tick
        ranges = np.frombuffer(b64decode(obs['sonar']['range_mm']),'<u2').reshape(32,16)*.001
        levels = np.frombuffer(b64decode(obs['sonar']['intensity_u8']),'u1').reshape(32,16)
        depth, cy, sy = self.navigate(obs, np.any(levels>95), dt)
        forward, across, vert = self.cloud(obs,ranges,levels)
        east, north = cy*forward-sy*across, sy*forward+cy*across
        local = np.s_[:,:7]
        base_y,_ = self.track(min(self.x,self.xs[-1]))
        base_y += self.slope*clip(self.x-self.xs[-1],8) if self.x>self.xs[-1] else 0.
        predicted = clip(base_y-self.y,2.5)
        if self.fork_x is not None and self.phase=='survey' and self.x>self.fork_x+3:
            fork_origin,_ = self.track(self.fork_x-2.)
            axis_guess = fork_origin+self.branch*self.leg_grade*(self.x-self.fork_x)
            if self.x-self.xs[-1]>1.5:
                predicted = clip(axis_guess-self.y,3.8)
                self.slope = self.branch*self.leg_grade
        cross = north-self.slope*east
        metal = (levels>92)&(ranges>.1)
        if self.x>7:
            bottom = vert-self.zgrade*east
            sand = bottom[:,:10][(levels[:,:10]<81)&(ranges[:,:10]>.1)]
            if sand.size>20:
                plane = float(median(sand))
                metal = metal & (bottom<plane-.20)
        fan = np.s_[:,:13]
        sample = metal[fan] & (vert[fan]>.30) & (abs(east[fan])<6.5)
        intercept = cross[fan]*(1+.20/np.maximum(.6,vert[fan]))
        bins = np.clip(np.rint(intercept/.12).astype(int)+45,0,90)
        votes = np.bincount(bins[sample],minlength=91)
        support = np.convolve(votes,[.4,.8,1.,1.,1.,.8,.4],'same')
        candidates = (np.arange(91)-45)*.12
        preference = .30+.70/(1+((candidates-predicted)/.80)**2)
        port,stbd = obs['flow_band_pa2']
        if self.phase=='survey' and port+stbd>6. and self.fork_x is None:
            distance = sqrt(max(0.,165/max(.1,.5*(port+stbd)-.4)))
            side = (stbd-port)*distance**2/max(.1,1.52*(.5*(port+stbd)-.4))
            self.branch = 1 if side+sy*distance+self.y-base_y>0 else -1
            self.fork_x = self.x+distance-5
        if self.fork_x is not None and self.phase=='survey' and -1<self.x-self.fork_x<12:
            bias = self.branch*max(0.,self.x-self.fork_x)*.32
            fork_y,_ = self.track(self.fork_x-2.)
            preference = .05+.95/(1+((candidates-(fork_y+bias-self.y))/.38)**2)
        mode = candidates[np.argmax(support*preference)]
        ribbon = sample & (abs(intercept-mode)<.52)
        counts = ribbon.sum(axis=0)
        good = counts>=2
        steel = (np.count_nonzero(good)>=5 and abs(mode-predicted)<.98+min(3.8,.46*max(0,self.x-self.xs[-1])))
        if steel:
            weights = 1./np.maximum(1,counts)
            fixes = (intercept*ribbon).sum(axis=0)*weights
            offsets = (east[fan]*ribbon).sum(axis=0)*weights
            bend = offsets[good]-np.mean(offsets[good])
            delta = clip(float(bend@fixes[good])/(.035+float(bend@bend)),.6)
            across_fix = float(median((fixes-delta*offsets)[good]))
            tangent_fix = clip(self.slope+delta,.62)
            aligned = ribbon[:,:7]
            steel = np.count_nonzero(aligned)>=5 and (abs(mode-predicted)<.77 or np.ptp(offsets[good])>2.7)
        if steel:
            surface = np.sort(vert[local][aligned])
            rank = .18*(surface.size-1)
            lower = int(rank)
            upper = min(lower+1,surface.size-1)
            crown = float(surface[lower]+(rank-lower)*(surface[upper]-surface[lower]))
        if self.phase!='turn':
            horizontal_span = np.hypot(np.diff(forward[:,11:],axis=1),np.diff(across[:,11:],axis=1))
            vertical_span = abs(np.diff(vert[:,11:],axis=1))
            tall = metal[:,12:] & metal[:,11:-1] & (vert[:,12:]<.42) & (forward[:,12:]>1.) & (vertical_span>2.1*horizontal_span+.04)
            if tall.any() and (np.ptp(across[:,12:][tall])<1.15 or np.ptp(east[:,12:][tall])>1.):
                px = self.x+float(median(east[:,12:][tall]))+.25*cy
                py = self.y+float(median(north[:,12:][tall]))+.25*sy
                for index,(old_x,old_y) in enumerate(self.piles):
                    if hypot(old_x-px,old_y-py)<3.0:
                        self.piles[index] = (.75*old_x+.25*px,.75*old_y+.25*py)
                        break
                else:
                    self.piles.append((px,py))
            overhead = (levels[:,12:]>110)&(ranges[:,12:]>.15)&(vert[:,12:]<.30)&(abs(across[:,12:])<4.5)&(forward[:,12:]>0.)
            for column in (0,1,2,3):
                seen = overhead[:,column]
                if seen.sum()<4 or np.ptp(across[:,12+column][seen])<1.2:
                    continue
                plane = east[:,12+column][seen]
                if np.ptp(plane)>.85:
                    continue
                px = self.x+float(median(plane))
                under = depth+float(np.max(vert[:,12+column][seen]))+.38
                for index,(old_x,old_z) in enumerate(self.beams):
                    if abs(px-old_x)<2.:
                        self.beams[index] = (.8*old_x+.2*px,max(under,old_z))
                        break
                else:
                    self.beams.append((px,under))
                break

        target_y, target_z = self.track(min(self.x,self.xs[-1]))
        tangent = atan(self.slope)
        if self.phase == 'survey':
            ahead = min(15,max(0,self.x-self.xs[-1]))
            target_y += ahead*self.slope + .5*ahead*ahead*self.curvature
            tangent = atan(self.slope + ahead*self.curvature)
            target_z += ahead*self.zgrade
            target_z -= min(.85,.20*ahead)
        if self.phase=='survey' and not steel and ahead>5:
            target_y = self.ys[-1]+self.slope*min(9.,ahead)+min(5.,.60*(ahead-5))*sin((self.x-self.xs[-1]-5)*.50)
            tangent = atan(self.slope)
        if steel:
            pipe_x, pipe_y = self.x, self.y+across_fix
            target_z = depth+crown-1.66
            if self.phase == 'survey':
                if pipe_x > self.xs[-1]+.65:
                    self.xs.append(pipe_x)
                    self.ys.append(pipe_y)
                    self.zs.append(target_z)
                    base = max(0,bisect_left(self.xs,pipe_x-4)-1)
                    span = pipe_x-self.xs[base]
                    self.zgrade = clip((target_z-self.zs[base])/span,.42)
                local_x, local_y = self.odo_x, self.odo_y+(pipe_y-self.y)
                if local_x > self.local_xs[-1]+.6:
                    self.local_xs.append(local_x)
                    self.local_ys.append(local_y)
                    base = max(0,bisect_left(self.local_xs,local_x-3.5)-1)
                    self.slope = clip((local_y-self.local_ys[base])/(local_x-self.local_xs[base]),.60)
                    tail = max(0,bisect_left(self.local_xs,self.local_xs[base]-5)-1)
                    if base > tail:
                        older = (self.local_ys[base]-self.local_ys[tail])/(self.local_xs[base]-self.local_xs[tail])
                        self.curvature = clip(2*(self.slope-older)/(local_x-self.local_xs[tail]),.025)
                self.slope = .50*self.slope+.50*tangent_fix
                tangent = atan(self.slope)
                target_y = pipe_y + self.slope*(self.x-pipe_x)
                shoulder = (abs(cross[local]-across_fix)>.55)&(abs(cross[local]-across_fix)<1.35)&(levels[local]<82)&(ranges[local]>.2)
                relief = float(median(vert[local][shoulder]))-crown if shoulder.any() else 0.
                cp, albedo = obs['cp_mv']+805,obs['optical_albedo']
                collar = cp < -16 and (relief>.54 or albedo>.456)
                holiday = cp > 16 and albedo<.428 and abs(obs['cp_delta_mv']+655*obs['optical_delta'])<max(14,.45*cp)
                span = relief>1.32 and not any(abs(self.x-px)<5 for px,_ in self.piles)
                face = metal[:,2:7] & (abs(cross[:,2:7]-across_fix)<1.4)
                width = np.ptp(cross[:,2:7][face]) if face.any() else 0.
                continuation = metal & (east>3.5)&(east<9)&(abs(cross-across_fix)<.8)
                if width>1.45 and not continuation.any() and self.fork_x is not None and self.x>self.fork_x+18 and self.deck(vert, cross, metal):
                    self.phase, self.station = 'turn', None
                elif (collar or holiday or span) and self.station is None and self.x>self.serviced+8.:
                    self.station = self.x+(2.25 if span and not (collar or holiday) else 4.15)
                    surface_side = -across_fix/hypot(1,self.slope)+1.23*hypot(1,self.slope)*(cy*obs['cp_delta_mv']+sy*obs['cp_axial_mv'])/max(10,cp)
                    self.sector = (1 if surface_side>0 else -1) if holiday else 0
                    self.electrode = bool(holiday or collar)
                    self.scan_z = depth+crown
                    self.pose_time = 0
                    self.best_exposure = self.scan_pass = 0
                    self.exposure_ticks = 0
                    self.scan_start = tick
                    self.last_gap = self.ground_scan = self.last_side = None
                    self.side_speed = 0.

        target_speed = 1.28 if steel or self.phase!='survey' else .82
        if self.phase == 'survey' and self.station is not None:
            target_y += self.sector*.79*hypot(1,self.slope)
            target_z = (depth+crown if steel else self.scan_z)-(.78 if self.sector else 1.04)
            if steel:
                self.scan_z = depth+crown
            if self.sector:
                sand_mask = (levels[local]<80)&(ranges[local]>.1)&(abs(across[local])<1.8)
                if sand_mask.sum()>10:
                    bed_distance = median(vert[local][sand_mask])
                    target_z = min(target_z,depth+bed_distance-1.45)
            cp = obs['cp_mv']+805
            delta_y = (target_y-self.y)/hypot(1,self.slope)
            if self.electrode and abs(cp)>12:
                forward_grad,side_grad = obs['cp_axial_mv']/cp,obs['cp_delta_mv']/cp
                if self.sector and obs['optical_albedo']<.42:
                    optical_grad = obs['optical_delta']/(obs['optical_albedo']-.45)
                    side_grad = .40*side_grad+.60*clip(optical_grad,1.4)
                across_grad = cy*side_grad+sy*forward_grad
                along_grad = (cy*forward_grad-sy*side_grad)+self.slope*across_grad
                delta_y = 1.23*across_grad*hypot(1,self.slope)
                delta_x = 6.3*along_grad
                self.station += .32*clip(self.x+delta_x-self.station,1.)
                if abs(cp)>30 and self.sector and steel and abs(delta_y-across_fix/hypot(1,self.slope))>.17:
                    self.sector = 1 if delta_y>across_fix/hypot(1,self.slope) else -1
                target_y = self.y+(delta_y+self.sector*.49)*hypot(1,self.slope)
            gap = self.station-self.x
            if self.electrode and abs(cp)>25:
                if self.last_gap is not None:
                    speed = clip((self.last_gap-delta_x)/DT,1.5)
                    self.ground_scan = speed if self.ground_scan is None else .82*self.ground_scan+.18*speed
                self.last_gap = delta_x
            offset_error = (target_y-self.y)/hypot(1,self.slope)
            if self.last_side is not None:
                self.side_speed += .21*(clip((self.last_side-offset_error)/DT,1.2)-self.side_speed)
            self.last_side = offset_error
            reliable = self.coast<=0 or not self.sector
            if reliable and abs(gap)<1.0 and abs(offset_error)<(.22 if self.sector else .30) and abs(wrap(self.yaw-tangent))<.29 and hypot(self.vx,self.vy)<.34:
                self.pose_time += 1
            else:
                self.pose_time = 0
            heading_error = wrap(self.yaw-tangent)*self.sector
            scan_vx = self.vx if self.ground_scan is None else .55*self.ground_scan+.45*self.vx
            scan_speed = hypot(scan_vx*hypot(1,self.slope),self.side_speed)
            if reliable and abs(gap)<1.15 and abs(offset_error)<.29 and -.70<heading_error<.28 and scan_speed<.34:
                self.exposure_ticks += 1
            else:
                self.exposure_ticks = 0
            self.best_exposure = max(self.best_exposure,self.exposure_ticks,self.pose_time)
            if self.sector and self.scan_pass==0 and gap<-.95 and self.best_exposure<16:
                self.scan_pass = 1
            if self.scan_pass==1 and gap>1.35 and self.best_exposure<16:
                self.scan_pass = 2
            at_end = gap>1.35 if self.scan_pass==1 else gap<-(1.25 if self.electrode else 1.65)
            if (self.pose_time>=22 and (self.electrode or gap<-.3)) or at_end or tick-self.scan_start>185:
                self.serviced, self.station = self.station, None
            else:
                cross_flow = abs(self.current_y*cos(tangent)-self.current_x*sin(tangent))
                scan_speed = .18 if cross_flow>.095 else (.205 if not self.sector or not self.tracking else .235)
                target_speed = -.20 if self.scan_pass==1 else max(scan_speed,min(target_speed,.50*(gap-.15)))
        detour = 0.
        for px,py in self.piles:
            lead = 1.1 if self.phase=='survey' else -1.1
            gap = abs(self.x+1.65*lead-px)
            post_center,_ = self.track(min(px,self.xs[-1]))
            post_center += self.slope*max(0.,px-self.xs[-1])
            if gap<7.5 and abs(py-post_center)<1.85 and not any(abs(px-beam_x)<2. for beam_x,_ in self.beams):
                line_y,_ = self.track(min(px,self.xs[-1]))
                weight = min(1.,(7.5-gap)/3.3)
                detour = max(detour, min(1.85,py+1.55+(self.x-px)*self.slope-(target_y if self.phase=='survey' else line_y))*weight)
                target_speed = min(target_speed,.92)
        if self.phase == 'survey':
            if self.fork_x is not None and self.x>self.fork_x-1. and self.station is None:
                fork_origin,_ = self.track(self.fork_x-2.)
                along_leg = max(0.,self.x-self.fork_x)
                if along_leg>8 and steel and not detour:
                    observed = self.branch*(pipe_y-fork_origin)/along_leg
                    self.leg_grade += .08*clip(observed-self.leg_grade,.045)
                    self.leg_grade = max(.24,min(.42,self.leg_grade))
                axis_y = fork_origin+self.branch*self.leg_grade*along_leg
                target_y = axis_y+(clip(target_y-axis_y,.85) if steel else 0.) if along_leg>8 else axis_y
                tangent = atan(self.branch*self.leg_grade)
            target_y += detour
            cross_error = (target_y-self.y)*cos(tangent)
            flow = -self.current_x*sin(tangent)+self.current_y*cos(tangent)
            lateral_speed = -self.vx*sin(tangent)+self.vy*cos(tangent)
            if dt and steel and self.last_offset is not None and not obs['dvl']['valid']:
                self.cross_velocity += .18*(clip((self.last_offset-cross_error)/dt,1.)-self.cross_velocity)
                lateral_speed = .70*self.cross_velocity+.30*lateral_speed
                measured_flow = lateral_speed + self.water_x*sin(tangent)-self.water_y*cos(tangent)
                flow = .65*measured_flow+.35*flow
            else:
                self.cross_velocity = lateral_speed
            self.last_offset = cross_error if steel else None
            preload = 2.4 if not obs['dvl']['valid'] else 1.7
            if self.station is not None:
                preload = 2.6
            cross_error -= clip(flow*preload,.40)
            gain = .85 if self.station is not None or detour>.1 else .53
            crab = atan2(clip(gain*cross_error-.37*lateral_speed-flow,.75), max(.25,min(target_speed,.50) if self.station is not None else target_speed))
            lead = clip(self.curvature*3.4,.08) if steel and target_speed > .6 else 0.
            if self.station is not None:
                along_flow = self.current_x*cos(tangent)+self.current_y*sin(tangent)
                preview_error = offset_error-clip(2.2*self.side_speed,.42)-clip(flow*2.2,.23)
                desired_crab = atan2(1.35*preview_error-clip(flow,.19),max(.15,abs(target_speed-along_flow)))
                if self.scan_pass==1:
                    desired_crab = -desired_crab
                bound = .75 if target_speed>.40 or abs(offset_error)>(.28 if self.sector else .42) else .23
                if self.sector*desired_crab<0:
                    bound = max(bound,.46)
                desired_yaw = tangent+clip(desired_crab,bound)
            else:
                desired_yaw = tangent+lead+clip(crab,.76)
        else:
            look = min(4.,max(.8,self.x*.55))
            dest_x = max(0,self.x-look)
            dest_y, chart_depth = self.track(dest_x)
            target_z = min(target_z,chart_depth+.20)
            if steel and self.x > 5:
                map_y, _ = self.track(pipe_x)
                dest_y += clip(pipe_y-map_y,1.6)
            if self.x < 6:
                dest_y *= max(0.,(self.x-2)/4)
            for px,py in self.piles:
                map_center,_ = self.track(px)
                if abs(py-map_center)<1.85 and abs(dest_x-px)<7. and abs(self.x-px)<12. and not any(abs(px-beam_x)<2. for beam_x,_ in self.beams):
                    offset = clip(py-map_center+1.80,2.35)
                    if not any(abs(self.x-beam_x)<2.7 for beam_x,_ in self.beams):
                        dest_y += max(0,offset)*min(1.,(7.-abs(dest_x-px))/3.5)
            desired_yaw = atan2(dest_y-self.y, -max(.3,self.x-dest_x))
            desired_yaw -= clip((self.current_y*cos(desired_yaw)-self.current_x*sin(desired_yaw)) / 1.32, .25)
            if self.phase == 'turn':
                target_speed = 0.
                if abs(wrap(desired_yaw-self.yaw)) < .42:
                    self.phase = 'return'
            else:
                reserve = obs['power']['remaining_wh'] / max(1., self.x)
                target_speed = min(1.50,max(1.12, 1.28+8*(reserve-.020)))
                target_speed = min(target_speed,max(.06,.36*(self.x-.05)))
            if self.x < 2.8:
                desired_yaw = pi+clip(atan2(self.y,max(.8,self.x)),.45)
                target_z = 12.
            if self.x < .80:
                desired_yaw = pi

        if target_speed > .6:
            economy = (1.36 - .92*max(0., .98-min(self.eta)))*min(1.,(.46/self.drag)**.35)
            if self.phase=='survey' and min(self.eta)>=.87:
                economy = min(economy,1.10)
            if min(self.eta)<.85:
                if self.water_speed>.64 and abs(obs['imu']['gyro_radps'][2])<.24:
                    rpm = obs['power']['rpm']
                    demand = [abs(value/self.shaft_scale)**6/gain**3 for value,gain in zip(rpm,self.eta)]
                    fraction = sum(demand[:2])/max(.001,sum(demand))
                    propulsion = max(1.,(obs['power']['watts']-self.hotel_watts)*fraction)
                    efficient = abs(self.water_speed)*(9./propulsion)**.18
                    self.pace += dt*.16*(max(.85,min(1.30,efficient))-self.pace)
                economy = min(economy+.07,self.pace)
            if min(self.eta)<.87 and self.station is None and abs(obs['imu']['gyro_radps'][2])<.22 and abs(self.water_speed)>.55:
                load = max(1.,obs['power']['watts']-self.hotel_watts)
                self.cruise = max(.66,min(1.30,self.cruise+dt*.032*clip(1-load/8.0)))
            target_speed = min(target_speed,economy+self.current_x*cy+self.current_y*sy)
            if self.phase=='survey' or min(self.eta)<.87:
                target_speed = min(target_speed,self.cruise)
            if self.phase == 'return' and self.x > 4 and obs['power']['remaining_wh']>self.x*.011:
                time_left = np.interp(self.xs[-1]+2, [170,225], [513,625])-tick*DT
                target_speed = max(target_speed,min(1.25,self.x*1.065/max(1,time_left-12)))

        if self.phase=='return' and any(abs(self.x-px)<8 for px,_ in self.piles):
            target_speed = min(target_speed,.91)
        ahead_floor = (forward>.8)&(forward<2.8)&(abs(across)<.48)&(vert>.50)&(ranges>.1)
        if ahead_floor.any() and self.station is None:
            target_z = min(target_z,depth+float(vert[ahead_floor].min())-.83)
        floor = vert[12:20,1:5]
        if np.any(floor>.1) and self.station is None:
            target_z = min(target_z,depth+float(np.min(floor[floor>.1]))-.95)
            if not steel and self.phase=='survey' and self.x-self.xs[-1]>1.:
                target_z = depth+float(np.min(floor[floor>.1]))-2.25
        if self.station is None and detour>.15:
            alt = obs['dvl']['altitudes_m']
            if alt:
                target_z = depth+median(alt)-2.00
            elif steel:
                target_z = depth+crown-1.38
        if self.phase=='return' and self.x<5:
            rail = metal[local] & (vert[local]>1.85) & (abs(across[local])<2.)
            if rail.sum()>10:
                lateral = .5*(np.max(north[local][rail])+np.min(north[local][rail]))
                desired_yaw = pi-clip(atan2(lateral,max(.42,.34*self.x)),.55)
                if self.x<.8 and abs(lateral)<.11:
                    desired_yaw = pi
        for px,under in self.beams:
            if abs(self.x-px)<5.0 and self.station is None:
                floor_alt = obs['dvl']['altitudes_m']
                if steel:
                    target_z = depth+crown-1.12
                elif floor_alt:
                    target_z = depth+median(floor_alt)-1.85
                else:
                    _,chart_z = self.track(min(self.x,self.xs[-1]))
                    target_z = min(chart_z+.52,under+.53)
        zerr = target_z-depth
        return self.allocate(obs, dt, zerr, desired_yaw, target_speed, cy, sy)

    def allocate(self, obs, dt, zerr, desired_yaw, target_speed, cy, sy):
        """Trim heave and pitch, then mix surge and yaw with the measured shaft gains."""
        pitch_rate, yaw_rate = obs['imu']['gyro_radps'][1:]
        self.trim = clip(self.trim+dt*.19*zerr,.30)
        heave = clip(1.18*zerr-1.23*self.vz+self.trim,.65)
        if self.phase != 'survey' and self.x<12:
            self.moment = clip(self.moment-dt*.48*self.pitch,.40)
            pitch = -1.60*self.pitch-1.18*pitch_rate+self.moment
        else:
            balance = clip(1.6*(self.eta[3]-self.eta[2]))
            pitch = balance*heave - .70*pitch_rate - 2.2*(self.pitch-clip(self.pitch,.13))
        yaw = clip(1.4*wrap(desired_yaw-self.yaw)-1.05*yaw_rate,.93)
        yaw -= self.yaw_bias*self.water_speed*abs(self.water_speed)
        forward = self.vx*cy+self.vy*sy
        if self.station is not None and self.phase == 'survey' and target_speed < .38:
            if self.ground_scan is not None:
                forward += .55*clip(self.ground_scan*hypot(1,self.slope)-forward,.35)
        water = target_speed - self.current_x*cy-self.current_y*sy
        surge = (.15+self.drag*abs(water))*water/2 + 1.05*(target_speed-forward)
        surge = clip(surge,max(.16,1-.80*abs(yaw)))
        if self.phase=='turn':
            yaw,surge = clip(yaw,.44),clip(surge,.23)
        request = (surge+yaw, surge-yaw, heave-pitch, heave+pitch)
        actions = [round(clip(value/(gain*(.76 if value<0 else 1))),5) for value,gain in zip(request,self.eta)]
        if self.station is None and abs(zerr)<.85 and self.x>6:
            for index in (2,3):
                if self.eta[index]<.85:
                    actions[index] = clip(actions[index],.55)
        return actions


def snapshot(state):
    return {key:value.copy() if isinstance(value,list) else value for key,value in state.items()}


def main():
    print('READY', flush=True)
    pilot = Pilot()
    for line in sys.stdin:
        message = json.loads(line)
        if message['type'] == 'close':
            break
        if message['type'] == 'reset':
            pilot = Pilot()
            reply = {'ok': True}
        else:
            tick = message['t']
            if tick == pilot.last_tick:
                pilot.__dict__ = snapshot(prior)
            else:
                prior = snapshot(vars(pilot))
            reply = {'action': pilot.act(tick,message['obs'])}
        print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    main()
