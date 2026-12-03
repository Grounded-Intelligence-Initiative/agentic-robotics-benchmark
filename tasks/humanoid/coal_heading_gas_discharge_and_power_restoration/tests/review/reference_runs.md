# The reference program's runs

The privileged reference program (tests/mine_cell/reference.py, run inside the cell by the oracle's `reference_run`
call) on the hidden set, measured on the development machine (8 CPUs, no rendering) on 2026-11-29 with the final cell
(the navigation stack's corner-keeping follower and bump stop, the doors' safety sensor). Points are the cell's stage
score x 10 with T_REF_DEFAULT = 9300 s.

| seed | cause | drifting sensor | cavities | discharge | mixing-point peak | ready report at | points | safety |
|---|---|---|---|---|---|---|---|---|
| 7001 | A | T2 | 2 | 1614 - 3649 s | 1.24 % | 8592 s | 10.0 | ok |
| 7003 | B | none | 1 | 1644 - 3455 s | 1.24 % | 7647 s | 10.0 | ok |
| 7012 | C | T_R | 2 | 1603 - 3736 s | 1.25 % | 9151 s | 10.0 | ok |

Every item was full in every run: procedure 0.6, ventilation 1.0 (the cause fixed: A the trip reset and the selector
to AUTO, B the standby's isolator closed, C the duct re-coupled and locked; the changeover test passed for A and B),
airflow 0.6, cavities 1.9, power 2.9 (all eight switches with their 20 m checks), report 1.0 (the drifting sensor
flagged: T2 on 7001, T_R on 7012, none on 7003), time 2.0. No charge, no safety violation, no bump stop; no contact of
the robot's body above 40 N while walking. T_REF_DEFAULT (9300 s) is the slowest ready report (9151 s) plus a margin.
Wall clock 14 to 18 min per episode without rendering; the oracle's verify additionally renders three frames and runs
the walking animation.
