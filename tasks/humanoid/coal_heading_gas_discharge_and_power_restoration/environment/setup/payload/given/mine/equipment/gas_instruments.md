# Gas instruments: the fixed sensors, the KJ system, the portable alarm, the laser sampler, the sampling pole

## The fixed methane sensors and the KJ monitoring system

| sensor | where (drawing) | range | interlock role |
|---|---|---|---|
| T1 (GJG10J laser) | the heading, <= 5 m from the face, hung from the roof 0.30 m down, 0.30 m off the south rib | 0 - 10 % | alarm 1.0 %, cuts the heading's power at 1.5 %, restores below 1.0 % |
| T2 (GJC4 catalytic) | the heading, 10 to 15 m in-by its mouth, same placement | 0 - 4 % | alarm 1.0 %, cuts at 1.0 %, restores below 1.0 % |
| T_R (GJC4 catalytic) | the return roadway's measuring station, north of the mixing point (65 to 80 m north of the mouth), hung 0.3 m below the roof 1.2 m east of the roadway's centre line | 0 - 4 % | alarm 1.0 % |
| CO (GTH1000) | 1.2 m in-by T2 | ppm | - |

The sensors respond with a first-order lag (T90 about 25 s); the KJ screen shows their values to 0.01 % with a little
noise, `over_range` at the top of the range. A sensor's calibration can drift between its fortnightly calibrations: it
then reads a fixed fraction too low (the daily comparison with a portable instrument finds it). The KJ also
shows each fan's run signal (running / stopped), the duct's flow sensor (flow / no flow), the two feeders' supply (live / dead) and
the two interlocks. Its history (`kj_history`) keeps the minute values of T1, T2 and T_R since the stoppage.

## The portable methane alarm (wireless)

A catalytic instrument (0 - 4 %, T90 about 20 s, alarm at 1.0 %) in an orange case (70 x 40 x 120 mm, 0.22 kg) with a
steel hanging ring on top (the ring's centre 0.08 m above the case's centre). It reports by radio
(`tool("detector", action="read")`: the reading, the peak since it was last hung on a roof hook, the alarm state,
where it is). The robot carries it on the sampling pole's hook (where gas inspectors carry it). The mixing point's
hook is a J-hook on a roof-bolt plate: its catch (where the ring sits) 0.235 m below the return roadway's 3.0 m roof;
with the alarm's ring within 25 mm of the catch, `hang_detector` leaves the alarm hanging there; `unhook_detector`
takes it back onto the pole's hook (the pole's hook within 50 mm of the ring).

## The laser methane sampler and the sampling pole

The sampler's intake is at the pole's head (a second intake is on the robot's chest, 0.25 m above the torso link);
`tool("gas", action="sample")` draws for 8 s and reports CH4 (and CO2, O2). Accuracy: 1 sigma = 0.025 % absolute +
1.5 % of the reading. The tip must stay within 5 cm during the draw (else `moved_during_sample`, not valid). The roof
layer is sampled 0.15 to 0.45 m below the roof and at least 0.2 m from the ribs (the regulations and the mine's gas-inspection
rules); a roof cavity is sampled up in its opening.

The pole (carbon fibre, three sections, motorised): collapsed 1.00 m, extended up to 2.50 m (0.25 m/s); its foot at
the bottom, the grip zone (an orange sleeve, 38 mm across) from 0.10 to 0.60 m above the foot, the sampling head on top
(1.12 m above the foot plus the extension), the alarm's hook beside the head (0.04 m off the axis, 1.085 m above the
foot plus the extension). Masses: 0.20 kg (the outer section with the grip), 0.15 kg (the middle), 0.15 kg (the top
with the head); with the alarm on its hook the top carries 0.22 kg more. It rides upright in a holster on the robot's
right hip.
