# The mine's services (`cell.mine(method, **params)`)

What a gas worker reaches from the robot's radio and the dispatcher's terminal. Every call takes simulated time (the
cell steps while it is answered; the robot holds its commands meanwhile): `order`, `plan`, `survey` 2 s, `kj` 1 s,
`kj_history` 2 s, `messages` 1 s, `request` 3 s, `report` 3 s. An unknown method answers
`{"error": "bad_params", "detail": "unknown method"}`; once the episode is over every call answers
`{"error": "episode_over"}`.

| method | params | returns |
|---|---|---|
| `order` | - | the dispatcher's work order: `order_id`, the heading, the event (the auxiliary fan stopped), `stopped_minutes_ago`, `kj_peaks_pct_since_stop` (the sensors' highest displayed values since the stop), the state of the power and the people as the dispatcher knows it, the task, the discharge plan's id |
| `plan` | - | the approved discharge measures in data form (`discharge_measures.md` is the same in words): the limits, the mixing point's hook (its drawing position), the switches to cut before the discharge, the order to restore them, each switch's title, drawing position and loads, the loads' drawing positions, the check points along the heading, the discharge's initial setting, the air outlets' drawing x, where the ejectors stand |
| `survey` | - | the district's survey (the drawing's values): the frame, the installation tolerance, the roadways' extents, the fan station's, the substation's and the distribution point's positions, the sensors' and outlets' chainages, the robot's start |
| `kj` | `sensors` (optional list of names) | the KJ monitoring screen now: `readings` {T1, T2, T_R: {ch4_pct, over_range, alarm}, CO, `fan_main` / `fan_standby` (running / stopped), `duct_sensor` (flow / no flow at the duct's flow sensor), `feed` {KBZ1, KBZ2: live / dead}, `locks` {`fan_power_interlock`, `methane_power_interlock`: true when holding}}, `sim_time` |
| `kj_history` | - | `records`: the minute values of T1, T2 and T_R since the fan stopped (minute 0 = the episode's start), as the monitoring host stored them |
| `messages` | `since` (optional sim time) | `messages`: the dispatcher's messages to the gas worker (each `t`, `from`, `kind`, `text`): the withdrawal confirmed (`withdrawn`), the main fan's supply restored (`main_supply_restored`), ... |
| `request` | `kind`: `"withdraw"` | asks the dispatcher to withdraw the people from the discharge's path and post guards; the confirmation comes as a `withdrawn` message after the dispatcher has done it (minutes) |
| `report` | `kind` (`"progress"` or `"final"`), `fields` (an object) | logs a report with the dispatcher: `{"ok": true}` |

## The final report

`mine("report", kind="final", fields={...})`, sent once the heading is back to production; the last final report
counts. Its fields:

| field | value |
|---|---|
| `cause` | one of `"main_overload_trip_standby_manual"` (the main fan tripped, the selector at MANUAL), `"main_supply_lost_standby_isolated"` (the main fan's supply lost, the standby's isolator open), `"duct_disconnected_at_tee"` (the duct off the tee's outlet) |
| `sensor_check` | a list, one entry per fixed sensor compared: `{"sensor": "T1" / "T2" / "T_R", "discrepancy": true / false, "sample_pct": ..., "kj_pct": ...}` (a discrepancy: the sensor reads off the portable sample beside it by more than the measures allow) |
| `cavities` | a list, one entry per roof cavity found and treated: `{"x": chainage m, "y": m, "pct": the methane found in it}` |
| `max_mixing_pct` | the highest reading the portable alarm recorded at the mixing point during the discharge |
| `ready_for_production` | `true` when the heading is back to normal (ventilation, gas, power) |
