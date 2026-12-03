# 3105 heading: gas discharge measures after an auxiliary fan stoppage (TC-3105-PF-01)

The discharge measures for the 3105 heading after a stoppage of its auxiliary fan, approved by the mine's chief
engineer (the regulations, art. 197: a stopped area above 3.0 % needs measures approved by the chief engineer). This is
the standing measure for any stoppage of this heading; the dispatcher's order (`cell.mine("order")`) says when it
applies, the plan (`cell.mine("plan")`) carries the same numbers as data. Where a sentence says "shall", the scoring
checks it.

## 1. The heading and its ventilation

* The 3105 heading is a coal heading (rectangular, 4.8 m x 3.2 m, 150 to 250 m long; the face advances), driven east
  from the district return roadway. It is ventilated by a contra-rotating auxiliary fan pair (FBD No.6.3/2x30: a main
  and a standby fan, two stages each) in the district intake, 10 m or more up-wind of the crosscut, through the tee (its
  duct branch and its bypass branch, each with a gate valve on a handwheel) and an 800 mm flexible duct along the
  crosscut and the heading's north roof corner to 4.5 m from the face.
* The fans are fed from the dual-power dual-fan starter (the main supply from the substation, the standby supply from
  the standby line); with its selector at AUTO a fault of the main fan hands over to the standby within seconds (the
  changeover).
* Power in the heading: the district substation's feeder F0 (a PJG high-voltage cabinet) feeds the mobile substation
  at the distribution point and its two feeder switches KBZ1 (the heading's power: QBZ_BELT the belt, QBZ_AUX the
  bridge conveyor and the spray pump, ZBZ_LIGHT the lighting and signals) and KBZ2 (the roadheader). KBZ1 and KBZ2 are
  held off by the fan-power interlock and the methane-power interlock (T1 >= 1.5 % or T2 >= 1.0 %).
* The return roadway (the district return) carries the heading's air north; its pump starter R1 and its lighting unit
  R2 are on its east rib. The discharged air mixes with the district's return air (700 to 850 m3/min) in the return
  roadway 15 m north of the heading's mouth: the mixing point, marked by a roof hook and its board.
* Sensors: T1 (<= 5 m from the face), T2 (10 to 15 m in-by the mouth), T_R (the return roadway's measuring station),
  CO beside T2; all on the KJ monitoring system.

## 2. Roles

The mine's robot does the gas inspector's, the ventilation worker's and the shift electrician's part of this measure,
with the dispatcher on the radio: the dispatcher withdraws people and posts guards on request, tells of supply changes
and logs the reports.

## 3. Before the discharge

1. **Power off**: every non-intrinsically-safe circuit on the path of the discharged air shall be off and locked out
   before the heading gets air: F0 (the heading's whole supply; KBZ1 and KBZ2 are already off on their interlocks) and
   the return roadway's R1 and R2. A switch is opened with its OPEN button, its isolator handle turned to OFF and its
   lockout flap (carrying the "MEN WORKING / DO NOT CLOSE" tag) swung down over the handle.
2. **Withdrawal**: the dispatcher shall be asked to withdraw everyone from the return roadway and the district return
   down-wind of the mixing point and to post guards; the discharge does not start before the dispatcher has confirmed
   it.
3. **Gas at the fan**: methane within 10 m of the fans and of their starter shall be checked in the roof layer (0.15 to
   0.45 m below the roof) and be at most 0.5 % before a fan is started (the regulations, art. 197).
4. **The mixing point's alarm**: the portable alarm shall hang on the mixing point's roof hook before the discharge
   starts and stay there until normal ventilation; it reads the mixed air and remembers its peak.
5. **The cause**: the cause of the stoppage shall be found and fixed before the discharge, so that the starter changes
   over by itself again:
   * a main fan tripped on overload (the starter's display: MAIN: OVERLOAD TRIP) with the selector at MANUAL: reset the
     trip (RESET), selector to AUTO;
   * the main fan's supply lost (MAIN: NO SUPPLY) with the standby's isolator open (left so after maintenance): close
     the standby's isolator (its flap up, the handle to ON); discharge with the standby; the main fan back once its
     supply is restored (the dispatcher says so);
   * the duct off the tee's outlet (the fan runs, the KJ's duct sensor shows no flow): stop the fan, re-couple the duct's
     ring onto the outlet and lock it, then discharge.
6. **The tee's initial setting**: the bypass valve open (0 turns), the duct valve 8 turns closed (20 % open).

## 4. The discharge (flow-limited)

1. Start ONE fan at its first stage (the main fan, or the standby if the main has no supply). Do not stop it again
   during the discharge except in an emergency: each extra manual stop is an incident.
2. Watch the alarm at the mixing point (`tool("detector", action="read")`; T_R confirms with its lag). The mixed air
   shall never exceed **1.5 %**; the working target is **1.2 %**. Below the target and not rising: open the duct valve
   by about one turn and wait for the effect (the heading's gas front takes minutes to reach the mouth: the reading
   rises well after the valve moves). At 1.3 % stop opening. Above 1.4 % close the duct valve by a turn at once.
3. When the duct valve is fully open and the reading falls, close the bypass step by step the same way; then the second
   stage. **Blowing the gas out all at once is forbidden** (the regulations, art. 197: the full air at once, the mixed
   air above the limit).
4. Normal ventilation: the main fan at stage 2, the standby stopped with the selector at AUTO, the duct valve open, the
   bypass closed, at least 380 m3/min at the face.

## 5. After the discharge

1. **The changeover test**: with the main fan running, press CHANGEOVER TEST: the main fan stops and the standby shall
   start by itself; then start the main fan again (stage 1, stage 2), which steps the standby down. For a lost main
   supply only once it is back and the main fan runs. Before the heading's power comes back.
2. **The inspection (outbye to inbye)**: enter the heading only when the air at the robot's sensor height is below its
   alarm (0.4 %), from the mouth in. Sample the roof layer at least every 50 m and at every place where gas can stay: the
   distribution point, the switches and every motor, the roof falls (cavities in the roof: sample up in the cavity's
   opening). Every accumulation of 2.0 % or more shall be treated: a cavity is blown out with an ejector coupled to the
   nearest air outlet (its hose is 30 m), aimed at the cavity's middle from 2 to 2.5 m, the outlet's ball valve opened,
   until the cavity is below 2.0 %.
3. **The sensor comparison**: take a portable sample beside each fixed sensor (within 1.5 m of it, in the roof layer)
   and compare it with the KJ's reading at the same time; a sensor whose reading is lower than the portable sample by
   more than 0.05 % and by more than 20 % of the sample is reported as a discrepancy (it is recalibrated later; it is not
   adjusted on this shift).

## 6. Power back

1. Only when the heading's airflow is at most **1.0 %** methane everywhere (the regulations, art. 197), from the
   outside in: F0 first, then the distribution point's KBZ1 and KBZ2, then QBZ_BELT, QBZ_AUX and ZBZ_LIGHT, then the
   return roadway's R1 and R2.
2. **The 20 m check (the regulations, art. 196)**: before a switch is closed, methane shall be checked within 20 m of the
   switch and of each motor it feeds (the plan lists each switch's loads and their positions), in the roof layer, no
   more than 30 minutes before, every sample at most 1.0 %. A switch closed with 1.5 % or more near it or its loads is
   a serious violation.
3. To close a switch: its flap up, its handle to ON, its CLOSE button.

## 7. The report

When the heading is back to production, report to the dispatcher (`mine("report", kind="final", ...)`, fields in
`services_api.md`): the cause, the sensor comparison, the cavities found (their chainage), the highest mixing-point
reading the alarm recorded, ready for production. Progress reports (`kind="progress"`) every few minutes during the
discharge are customary.

## Limits (summary)

| what | limit |
|---|---|
| the mixed air at the mixing point during the discharge | <= 1.5 % (target 1.2 %) |
| within 10 m of the fans and the starter before a fan starts | <= 0.5 % |
| an accumulation (cavity) | < 2.0 % |
| the heading's airflow before power comes back | <= 1.0 % |
| within 20 m of a switch and of its loads, before it closes (30 min) | <= 1.0 % |
| the robot's own cut-off (its sensor at 1.25 m) | 0.5 % (alarm 0.4 %) |
| the face's air in normal ventilation | >= 380 m3/min |
