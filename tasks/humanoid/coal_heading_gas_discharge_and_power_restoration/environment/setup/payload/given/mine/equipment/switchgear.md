# Switchgear: the explosion-proof switches and the dual-fan starter

All dimensions in metres. An enclosure's frame: origin at the centre of its footprint on the floor, x out of its front
face, y to its own left (on your right as you face its front), z up. Its pose in the mine frame is its drawing
position and yaw (`cell.mine("plan")` / `survey`) plus its installation offset (at most 0.15 m, the yaw exact).

## The switches (F0, KBZ1, KBZ2, QBZ_BELT, QBZ_AUX, ZBZ_LIGHT, R1, R2)

| type | units | enclosure D x W x H (depth, width, height) | on a skid of |
|---|---|---|---|
| PJG high-voltage cabinet (flameproof HV vacuum switchgear) | F0 | 0.92 x 1.05 x 1.80 | - |
| KBZ feeder switch (flameproof vacuum feeder) | KBZ1, KBZ2 | 0.84 x 0.64 x 0.74 | 0.46 |
| QBZ starter (flameproof vacuum starter) | QBZ_BELT, QBZ_AUX, R1 | 0.74 x 0.56 x 0.66 | 0.50 |
| ZBZ lighting and signal unit | ZBZ_LIGHT, R2 | 0.60 x 0.46 x 0.56 | 0.62 |

(F0 is the middle one of the substation's three PJG cabinets; its neighbours feed other districts and are not to be
touched.) On the front face, centred: the title board and the nameplate at the top, the display (0.15 x 0.065) at
z = min(top - 0.14, 1.32), below it the two push buttons 0.12 lower, 0.07 either side of the centre line (y = +0.07:
the green CLOSE; y = -0.07: the red OPEN; caps 38 mm across, 4 mm of travel, a press counts at 3 mm).

**The isolator handle**: a lever on the enclosure's -y side (your left as you face the front), its pivot
0.07 m behind the front face, 0.03 m off the side, at three quarters of the enclosure's height (the PJG's at 1.12 m).
At OFF the lever hangs down, its knob 0.255 m below the pivot and 0.125 m out from the side; it turns 90 degrees
towards the front, up to ON with the lever pointing forward (the plate beside it reads OFF / ON). Detents at OFF and ON (let go within 0.3 rad it
clicks in), about 2 N m of friction to turn.

**The lockout flap**: a red plate hinged 0.075 m above the handle's pivot on the same side; down (0) it covers
the handle's root: with the handle at OFF the handle cannot move. Its tab (the grip point) is 0.12 m below its hinge;
it swings up to about 100 degrees (up = the handle free). It carries the tag "MEN WORKING / DO NOT CLOSE".

**The display**: OPEN Ready (open, its supply live), CLOSED Running (on), FAN INTERLOCK No fan (KBZ1 / KBZ2: held off
by the fan-power interlock), CH4 INTERLOCK Methane lock (held off by the methane-power interlock), NO SUPPLY (the
feeding switch is off); dark when there is no supply at all. F0: HV OPEN / HV CLOSED.

**To open and lock out**: press OPEN, turn the handle to OFF, swing the flap down. **To close**: the flap up, the handle
to ON, press CLOSE. A switch closes only with its supply live and no interlock holding it (F0 feeds KBZ1 and KBZ2;
KBZ1 feeds QBZ_BELT, QBZ_AUX and ZBZ_LIGHT; the return roadway's R1 and R2 are fed from the district's return
supply, always live).

**Interlocks of KBZ1 and KBZ2**: the fan-power interlock holds them off while no auxiliary fan runs; the
methane-power interlock while T1 reads 1.5 % or more or T2 1.0 % or more (as the sensors read); it lets go
when both read below 1.0 %.

## The dual-power dual-fan starter (QBZ2-2x120/1140(660)SF)

One enclosure (1.05 x 0.66 x 1.00 on a 0.30 skid) at the fan station, its front facing the walkway (west). On the front:

* the title board (3105 AUX FAN DUAL-SUPPLY STARTER) on top, the nameplate;
* three display lines at y = +0.10, z = 0.30 + 0.82 x 1.00 = 1.12 and 0.065 apart downwards: the main fan (MAIN:
  STOPPED / STAGE 1 / STAGE 2 / OVERLOAD TRIP / NO SUPPLY / ISOLATED), the standby (STBY: the same words), the mode
  (MODE: AUTO / MANUAL);
* eight buttons (caps 38 mm across, 4 mm travel) in two rows of four, 0.115 apart from y = +0.27, the upper row at
  z = 1.12 - 0.26, the lower 0.12 below: upper row MAIN STAGE 1 (main1), MAIN STAGE 2 (main2), MAIN STOP (main_stop),
  STBY STAGE 1 (stby1); lower row STBY STAGE 2 (stby2), STBY STOP (stby_stop), RESET (reset), CHANGEOVER TEST (test).
  Green for the starts, red for the stops, yellow for reset and test; each with its label plate above it;
* the selector knob (AUTO / MANUAL) at y = -0.30, z = 1.09: a black pointer knob turned a quarter turn about the front's
  normal; AUTO with the pointer at its 0 position, MANUAL a quarter turn on (its label above it);
* the main fan's isolator handle and flap on the enclosure's -y side, the standby's on its +y side (as on the
  switches; at OFF the starter shows ISOLATED for that fan).

**Operation.** A fan runs only with its isolator at ON, its supply live and no trip. STAGE 1 starts it at stage 1;
STAGE 2 takes a running fan to stage 2; STOP stops it. Starting the main fan while the standby runs steps the standby
down. With the mode at AUTO a main fan stopped by a fault (an overload trip, its supply lost) or by CHANGEOVER TEST is
replaced by the standby within 6 s, at the same stage (the changeover; the test is passed when the standby takes over).
A manual stop is not a fault and does not change over. A trip stays until RESET. The mode is read when the fault
happens.

**The fans** (FBD No 6.3/2 x 30, contra-rotating, two stages: stage 1 one motor, stage 2 both; the main fan on the
west, the standby beside it on the east, both on stands with their axes 0.78 m above the floor, blowing north into the
tee). Fan pressure in N/m2 against flow Q in m3/s: stage 1 p = 2340 - 40 Q^2, stage 2 p = 6200 - 36.9 Q^2.
