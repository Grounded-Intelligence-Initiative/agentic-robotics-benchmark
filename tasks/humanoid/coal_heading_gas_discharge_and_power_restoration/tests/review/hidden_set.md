# The hidden set (tests/hidden/seeds.json)

Three fixed episodes, the same for every agent and for the oracle: seeds 7001, 7003, 7012.

**Selection rule** (fixed before any agent run, 2026-11-28): walk the seeds from 7001 upwards and take the first seed
of each stoppage cause (A: the main fan tripped with the selector at MANUAL; B: the main supply lost with the standby's
isolator open; C: the duct off the tee's outlet) whose drifting sensor is of a kind not taken yet (none, a heading
sensor T1 / T2, the return's T_R), the three together with at least one heading of two roof cavities:

| seed | cause | drifting sensor (span) | cavities | heading length, distribution point | stopped for | emission |
|---|---|---|---|---|---|---|
| 7001 | A | T2 (reads 50 % low) | 2 | 182 m, at 37 m | 158 min | 1.26 m3/min |
| 7003 | B | none | 1 | 168 m, at 49 m | 153 min | 1.28 m3/min |
| 7012 | C | T_R (reads 37 % low) | 2 | 212 m, at 49 m | 163 min | 1.40 m3/min |

The survey photos (given/cell/survey/) come from seeds 901 and 902, which are not in the set. The reference program's
runs on the set are recorded in tests/review/reference_runs.md.

The rule was applied to the scenario summaries alone (no run); the reference program was then made to work on the three
(its fixes are general: the ejector's set-down, the pole at full extension), and its runs are recorded in
reference_runs.md. The anchor (tests/anchor.json) is the oracle's recovery_score in `ale validate`'s oracle pass on
this set.

## The realism basis (for reviewers)

The procedure, its limits and the equipment follow the 2025 edition of China's Coal Mine Safety Regulations (arts. 165,
184, 196, 197 and the alarm table of art. 536; the robot's 0.5 % cut-off is the table's row for battery-powered
equipment), the sensor placement standard AQ 1029-2019 and published mine discharge measures (the tee's two valves,
the mixing point, the 20 m checks, the daily sensor comparison). The agent's documents give them in English as the
mine's rules (`given/mine/regulations_excerpt.md`, `discharge_measures.md`); the scene's signs and displays are in
English. The gas is a two-zone one-dimensional heading model (roof layer and lower airflow, layering, cavities) with
the return roadway's mixing (tests/mine_cell/mine.py); the robot sees it only through its instruments.
