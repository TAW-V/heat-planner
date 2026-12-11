# Heat Planner

A predictive planner for Home Assistant that works out **when** a heat pump should heat the house, when it
should charge the hot water tank, and what a home battery should do, so that the electricity bill is as low as
possible while the room stays within your comfort band.

**Heat Planner is read-only.** It computes plans and publishes them as sensors. It never switches, sets or
otherwise controls a heat pump, boiler, thermostat or battery, and it never calls a service that changes
anything. If you want to act on the plan, write your own automations that read the sensors.

It is built for dynamic (hourly or quarter-hourly) electricity prices, a well-insulated house with a
heavy floor (where heat can be stored for many hours) and, optionally, solar panels and a home battery.

## How it works

Every 15 minutes (configurable) the planner:

1. **Estimates the current thermal state** of the house from the last two days of history (room temperature,
   outdoor temperature, heat pump heat output, PV power, household electricity) with a Kalman filter. Only the
   room temperature is measured; the temperature of the building mass and an "unmeasured gains" term are
   estimated.
2. **Builds forecasts** on a 15-minute grid from now until the last known price plus a tail (default 24 h):
   outdoor temperature from the weather forecast, PV from the PV forecast, household electricity from the
   household profile per weekday and quarter hour (see below), prices from the price source (beyond the known prices: a price forecast entity if configured, otherwise
   the median of the same hour over the last 7 days; marked *provisional*).
3. **Plans hot water** (optional): the tank charges are placed at the cheapest moments, at least the configured
   gap apart, outside peak periods and outside a running legionella cycle.
4. **Plans space heating and the battery jointly** with dynamic programming over 15-minute slots: heating
   blocks of at least the minimum length at the heat pump's full-load output, battery charge/discharge on a
   ~0.1 kWh grid (anchored so the minimum and maximum charge are exact levels; the step, between 0.085 and 0.12 kWh, is
   chosen so that full charge and discharge power are whole steps, at most 0.5 % above the limits; with equal prices a
   tiny tie-breaker prefers fewer quarters at full power). The heat pump cannot heat while it charges the tank, so the hot water charges are busy slots.
5. **Publishes the result** in three sensors.

### Household profile

Household electricity = grid import − export + PV − heat pump − (battery charge − battery discharge), so the heat pump
(heating and hot water) and the battery are left out; the planner adds them itself. Missing counters count as 0 for the
optional battery counters; an hour without one of the other configured counters is skipped. The forecast is a profile
per weekday (Monday..Sunday) and quarter hour, rebuilt once a day:

- **Hourly level** per weekday and hour from the long-term (hourly) statistics of the last 8 weeks: a recency-weighted
  (half-life 2 weeks) trimmed mean (25 % of the weight cut at each end), shrunk towards the all-days value of that hour
  with weight n / (n + 10). Weekday differences are noisy with a few weeks of data, so they only count where they are
  consistent.
- **Quarter shape** inside each hour from the 5-minute statistics. The recorder keeps those for about 10 days, so the
  integration keeps complete days as quarter values in its own storage (`.storage/heat_planner.<entry_id>.house_quarters`,
  up to 84 days). The shape is a ratio of sums over the stored days, per weekday shrunk towards the all-days shape
  (n / (n + 8) days), and the all-days shape towards flat (n / (n + 14) days); the four quarters keep the hourly energy.
  With little data the profile is close to hourly; the evening peak sharpens as days are added.
- Until the daily build succeeds (e.g. no long-term statistics yet), each run builds a simpler profile from the last
  8 days of hourly statistics.

On a 28-day backtest of a real house this gave a lower error than the previous same-hour median of 7 days (hourly
MAE 0.21 vs 0.22 kW, daily bias +0.2 vs −0.8 kWh, 16–22 h MAE 0.27 vs 0.29 kW).

### Thermal model

A two-node RC model with a disturbance state:

```
Cr dTr/dt = Hrs (Ts - Tr) - H (Tr - To) + qi + kl E + g (1 - fs) PV + d
Cs dTs/dt = Hrs (Tr - Ts) - Hg (Ts - Tg) + Q + g fs PV
dd/dt     = -d / 12 h
```

| Symbol | Option | Meaning |
|---|---|---|
| Tr, Ts | | room air and building mass temperature |
| H | Heat loss (W/K) | room to outdoor (transmission + ventilation) |
| Hg, Tg | Ground coupling (W/K), ground temperature | mass to ground |
| Cr, Cs | Air / mass heat capacity (kWh/K) | |
| Hrs | Air-mass coupling (W/K) | |
| kl, qi | Internal gains: share of household electricity, other gains (kWh/day) | |
| g, fs | Solar gain factor (kWh heat per kWh PV), share into the mass | PV production is used as irradiance proxy |
| Q | | heat pump heat output, goes into the mass node (floor heating) |
| d | | unmeasured gains, estimated by the Kalman filter |

Heat pump: full-load heat output `Qmax` at and below the knee temperature, dropping by `slope` kW per K above it
(never below the minimum). COP = `base + temp * To - load * Q`, clipped to `[min, max]`. The first 15 minutes of a
block deliver a configurable share of the output (start-up).

Optional supply-temperature model (*maximum supply temperature* entity, `supply_temp_entity`, e.g. the heat pump's
maximum flow temperature setting as a `number`): with floor heating the full-load output is limited by the emitters,
so it follows the supply temperature rather than the outdoor temperature:
`Q = hp_supply_slope * (T_supply - T_room) + hp_supply_offset + hp_supply_outdoor * To` (kW, at least 0.5 kW;
defaults 0.855 kW/K, -5.4 kW, -0.04 kW/K from the example house, i.e. about 3.2 kW at 30 °C, 7.4 kW at 35 °C and 9.1 kW
at 37 °C with the room at 20 °C and 0 °C outdoor; fit them for your own heat pump and emitters). `T_room` is the estimated current room temperature, but at most the minimum + 0.5 K (and not below
the hard minimum), one value for the whole horizon: heating blocks run when the room is near its minimum, so a room that
is warm now does not lower the output of a block hours later, while a room that is cold now raises it. The COP formula uses this `Q`, so a lower supply temperature gives less heat per hour at a better COP.
When the entity is not set, unavailable or outside 15..80 °C, the outdoor-temperature curve above is used. The plan
shows `supply_temp` and `heat_pump` (`model` `supply_temp`/`outdoor_curve`, `supply_temp`, `supply_temp_entity`,
`room_temp_ref`, full-load `heat_kw` and `cop` in the current quarter). The heat output history (`heat_output_entity`)
and these parameters must use the same (real) heat: fit them on the same sensor.

The defaults describe an example house (about 115 W/K heat loss + 20 W/K to the ground, 2 kWh/K air, 20 kWh/K mass,
a 10 kW air-to-water heat pump). **Fit the parameters for your own house.** A simple approach: export a few weeks
of hourly room temperature, outdoor temperature, heat output, PV and household electricity from the recorder and
fit the model above with multi-step prediction error (e.g. 6 to 36 h ahead). The heat loss and the internal gains
are correlated; fix the internal gains from your electricity data and fit the rest.

### Optimisation

- Objective: import cost minus export revenue, plus battery wear, plus battery standby, plus a cost per heating start, plus comfort
  penalties (below the minimum, above the maximum, much higher below the hard minimum), minus a terminal value
  for heat stored in the house and energy stored in the battery at the end of the horizon.
- Battery standby (`battery_standby_kw`, default 0.02 kW): many batteries use a little power themselves while they
  hold energy above their minimum charge. Every quarter in which the planned charge is above the minimum costs this
  power at the import price of that quarter, so holding energy for a small price difference is not free (0 = off).
- Battery minimum margin (`battery_min_margin`, default 0.03 per kWh discharged, on top of wear): the battery only
  charges and discharges when the expected gain beats this margin, so it does not cycle for a few cents. It is a
  hurdle in the optimiser only (also applied to the terminal value of stored energy, without a floor at zero, so it
  cancels exactly for energy that is already stored and never decides *when* or *whether* it gets used) and is not
  counted as a cost. It does not stop the battery from covering
  the house when the price difference clearly pays.
- Battery charge band (battery health, `battery_band_low` / `battery_band_high`, default 40 / 90 %): every quarter
  the planned charge is outside the band costs `battery_band_penalty` (default 0.0001 per hour per percentage point
  outside) up to `battery_band_penalty_max` (default 0.003 per hour). Two fixed limits keep it a preference and never
  a reason to lose money: per quarter it is at most half the standby cost of that quarter (so holding energy only for
  the band never pays: no grid charging to reach the band, stored energy is still used or sold after a price drop,
  whatever rate and cap you set), and it only counts in the first 36 hours of the plan (so its total per plan is at
  most 0.5 x standby x 36 h x price, about 0.11 at 0.30 with the defaults). With `battery_standby_kw` = 0 it has no
  effect. It only steers the plan (not a cost). 0 = off.
- Battery reserve (`battery_reserve_soc`, default 30 %, and `battery_reserve_hours`, default 36 h): the planner first
  makes the normal plan. When that plan stores less than 0.5 kWh (from the grid or solar) within the next
  `battery_reserve_hours`, it plans again with the minimum charge raised to the reserve for the whole horizon, so the
  battery is not emptied while no new charge is in sight. Energy above the reserve is still used as usual. When the
  battery is already below the reserve it holds what it has: no discharging, and no grid charging just to reach the
  reserve (the raised minimum is the lower of the reserve and the current charge, never below `battery_min_soc`).
  With a charge planned within the window the normal plan is used (the battery may go below the reserve); once released
  it stays released while at least 0.3 kWh is planned, so forecast noise around 0.5 kWh does not flip it every run.
  The second optimiser run (about as long as the first) only happens when the normal plan would discharge below that
  level. A live minimum (`battery_min_soc_entities`) at or above the reserve already keeps it (no second run). Do not
  write the reserve into such a minimum entity yourself: the planner then sees it as the device minimum and can no
  longer release it. On by default (30 %); 0 = off.
- A charge outside the minimum/maximum (for example after a minimum entity was raised) is held where it is: the plan
  never discharges below the minimum or charges above the maximum, but it does not have to grid-charge up to the
  minimum in the first quarter either.
- Comfort penalties are soft costs per K per 15-minute slot: `comfort_penalty` (default 20) below the minimum or
  above the maximum (10x below the hard minimum) and `margin_penalty` (default 2) inside the safety margin
  (4x at the end of the horizon). A higher margin penalty makes the planner heat earlier and safer, a lower one
  lets it save more by dipping into the margin.
- Night minimum (optional): from `night_start_hour` to `night_end_hour` (local time, e.g. 23 to 6; equal hours = off,
  the default) the minimum is `night_min_temp` instead of `min_temp`. It applies to the predicted room temperature at
  the end of each quarter, so with 23 to 6 the room may be at the night minimum from 23:00 and has to be back at the
  normal minimum at 06:00. The night minimum is never above the minimum, and the hard minimum never above the night
  minimum. The terminal value at the end of the horizon always uses the normal minimum. The plan attributes `floor` /
  `floor_tail` show the minimum per quarter (without the safety margin).
- Safety margin: the minimum is raised far ahead (full margin from 24 h, 60 % at 12 h, 40 % at 6 h) because
  forecasts and the model get less certain.
- Peak periods: no heating block may start or run inside a peak period (a running block must have reached the
  minimum length).
- Running blocks: once a planned heating block has started, it stays fixed until its planned end (the planner may
  still extend it); only the time after that end is planned freely. It is reported from its original start and in
  `running_block`.
- After a restart of Home Assistant there is no previous plan in memory. The planner then reads the last entry of
  the plan log (today's file, else yesterday's; only the last line is decompressed) and uses its running heating and
  hot-water blocks when that plan was created at most 30 minutes ago. Only the block lists are taken over: the state
  estimate, the battery and everything else are computed fresh as on every run. A running heating block is only kept
  when the heat pump heats right now: heating active entity > 0, else heat output > 0.1 kW (which also counts
  hot-water heat), in the live state or in the newest 5-minute statistic of the last 20 minutes (right after a restart
  the live state is often unknown or 0, and a defrost shows 0 for a moment). It is also kept while a hot-water charge
  runs now inside that block (raised setpoint with the tank below it). A running hot-water charge of the logged plan is
  only kept with a raised setpoint and the tank below it (as below). If a run with restored blocks fails, it is repeated
  without them. This also applies after an options change (the entry reloads without a plan in memory).
  Without a plan log, with an empty or damaged file, missing fields or an older plan nothing is restored (as before).
  The plan attribute `restored_plan` shows what was done (`created`, `heating_signal`, `signal_source`, `hot_water`,
  `heating_block` with `kept` / `dropped`; null on normal runs).
- Post-check: the optimiser keeps temperatures on a grid (0.1 K room, 0.2 K mass-room) and interpolates between
  grid points, which can misjudge heat that is stored many hours before it is needed (for example a short block at
  an expensive moment instead of a cheaper one earlier in the night). After the optimiser, a local search moves
  every heating block earlier or later (up to 4 h), makes it longer or shorter (up to 2 h), drops or merges blocks,
  and scores each candidate with the exact model and the same objective. The result only replaces the optimiser's
  schedule when it is cheaper. With battery planning the battery schedule is kept as optimised. The attribute
  `post_check` shows the objective before and after, the number of accepted moves and the runtime.
- Runtime on a small machine: heating only well under a second; heating + battery a few seconds (run in the
  executor, not in the event loop).

### Hot water

Modes:

- `off`: hot water is ignored.
- `schedule`: an external text entity with `ISO-start/hours;ISO-start/hours` blocks (for example written by
  another planner); the first *charge duration* of every block counts as busy at the charge power.
- `plan`: the planner places *charges per day* tank charges per calendar day at the lowest marginal electricity
  cost (import price, or missed export revenue when the sun covers it), *minimum time between charges* apart,
  outside peak periods and legionella cycles. The length and electric load of every charge are sized from the tank
  temperature (see Charge sizing). If the tank sensor reached *target - hysteresis* today, today's charge counts
  as done. If the tank is below *low - hysteresis* the heat pump is expected to charge by itself right away (up to
  the low setpoint, sized the same way). *Hysteresis* must be the heat pump's own hot water start hysteresis: it
  only starts a charge when the tank is below its setpoint - hysteresis, so a charge (normal, hot or legionella)
  whose start temperature is at or above that is never planned (it would not start). Within the next 3 hours the
  current tank temperature counts, later the expected start temperature (see Charge sizing); such a charge moves
  to a later slot.

Legionella (*legionella mode*):

- `entity` (default): only an external cycle (the *legionella entity*, e.g. a script that raises the setpoint) counts:
  while it is on the heat pump is busy for *legionella duration*.
- `plan`: the tank must reach the *legionella temperature* (60 °C) at least every *legionella interval* (7 days).
  The last time it did is taken from the optional *last legionella temperature* entity (an `input_datetime` kept by an
  automation), the hourly long-term statistics of the tank sensor and the current value, whichever is latest, so it
  survives restarts. Once the deadline is inside the horizon (or has passed), one legionella charge (sized from the
  tank temperature to the *legionella setpoint*) is placed at the lowest incremental cost
  between last + *legionella earliest after* and the deadline (overdue: within 24 h), only where the heat pump would
  start it (start temperature below *legionella setpoint - hysteresis*); without such a slot nothing is planned and
  the `note` of the legionella attribute says why. It replaces the normal charge
  of that day. The block carries `kind: legionella` and `setpoint` (*legionella setpoint*); executing it (writing the
  setpoint) is up to an automation, the integration stays read-only.

Hot charges (optional, *hot charge price ratio* > 0): a planned normal charge whose average price is at most
ratio x the median import price of the known horizon becomes a longer charge with `kind: hot` and the
*hot charge setpoint*, to store cheap (e.g. solar surplus) heat. Off by default: with a fairly flat winter price a
hotter tank costs more (lower COP, more standby loss) than it saves.

#### Charge sizing

With *charge sizing* `model` (default) every planned charge (normal, hot, legionella) is simulated in 15-minute
slots from its expected start temperature to its target (*target tank temperature*, *hot charge setpoint* or
*legionella setpoint*):

- heat into the tank `q = heat rate - tank slope x (T - 45) + outdoor slope x (To - 7)` kW (at least 0.3 kW),
  tank temperature `T` rises by `q / tank capacity` per hour;
- electricity `q / COP` with `COP = charge COP - COP tank slope x (T - 45) + COP outdoor slope x (To - 7)`,
  clipped to 1..8;
- the first *start-up time* minutes deliver no heat at half power (compressor start, pipes);
- the time to reach the target plus *charge time margin* % is rounded up to whole 15-minute slots, between one slot
  and *maximum charge duration*. Slots after the expected end of the heating are busy without electricity.

The expected start temperature is the current tank temperature (cooled by standing losses, time constant 96 h) for
a charge that starts within 3 hours, otherwise at most the *typical start temperature* (hot water use in between is
unknown), and never below *low - hysteresis* (the heat pump keeps that itself). A charge that is running is
re-sized from the current tank temperature at every replan: it is extended (never shortened, at most to the
maximum duration from its start) when the tank still needs longer than planned. Every block shows `start_temp`
(expected) and `heat_kwh`; `dhw_heat_kw` on the plan uses the same model.

Heat here is the rise of the tank sensor x tank capacity, so standing losses during a charge are part of the fit.
Do not use the heat pump's own hot water yield for this: on the example heat pump it read ~2.8x too high. The
defaults come from about a dozen charges without hot water draws of the example house (180 l tank, air/water heat pump, outdoor -1..11 °C, tank
32..61 °C): 3.6 kW heat and COP 2.0 at 45 °C / 7 °C, -0.066 kW and -0.056 COP per K tank, +0.10 kW and +0.036
COP per K outdoor, 9 min start-up. That gives, for example:

| Charge | 0 °C outside | 5 °C | 10 °C |
|---|---|---|---|
| 35 -> 50 °C | 1.2 h, 1.8 kWh | 1.0 h, 1.6 kWh | 0.9 h, 1.5 kWh |
| 40 -> 50 °C | 0.9 h, 1.3 kWh | 0.8 h, 1.2 kWh | 0.7 h, 1.1 kWh |
| 35 -> 61 °C | 2.2 h, 3.8 kWh | 1.9 h, 3.4 kWh | 1.6 h, 3.0 kWh |
| 45 -> 61 °C | 1.6 h, 2.7 kWh | 1.3 h, 2.4 kWh | 1.1 h, 2.2 kWh |

(time without margin, electricity). To fit your own tank: per charge without a hot water draw, take the rate of
rise of the tank sensor once it rises (K/h x capacity = heat kW) and the electric power over the same minutes, and
fit both linearly against the tank and the outdoor temperature.

| Option | Default | Meaning |
|---|---|---|
| Charge sizing (`dhw_sizing`) | model | `model` or `fixed` (*charge duration* at *charge power*, legionella/hot: *legionella / hot charge duration* at *legionella / hot charge power*, power scaled with the hot water COP at 7 °C and per K) |
| Tank capacity (`dhw_tank_kwh_k`) | 0.209 kWh/K | litres x 0.00116 |
| Charge heat rate at 45 °C (`dhw_heat_kw`) | 3.6 kW | heat into the tank at 45 °C tank, 7 °C outdoor |
| Heat rate drop per K tank (`dhw_heat_tank_slope`) | 0.066 kW/K | |
| Heat rate per K outdoor (`dhw_heat_outdoor_slope`) | 0.10 kW/K | |
| Charge COP at 45 °C (`dhw_charge_cop`) | 2.0 | at 45 °C tank, 7 °C outdoor |
| Charge COP drop per K tank (`dhw_charge_cop_tank_slope`) | 0.056 1/K | |
| Charge COP per K outdoor (`dhw_charge_cop_outdoor_slope`) | 0.036 1/K | |
| Charge start-up time (`dhw_start_minutes`) | 9 min | no heat yet, half power |
| Charge time margin (`dhw_charge_margin`) | 10 % | |
| Maximum charge duration (`dhw_max_charge_hours`) | 3 h | |
| Typical start temperature (`dhw_typical_start_temp`) | 36 °C | start of a charge more than 3 h ahead |

The fixed-sizing options (*charge power*, *charge duration*, *hot water COP at 7 °C / per K*, *legionella / hot
charge duration / power*) are only used with sizing `fixed`, for an external schedule (mode `schedule`) and for an
external legionella cycle (*legionella entity*, *charge power*).

#### Pause and start check (optional)

The integration is read-only: an automation writes the setpoints. Two optional entities let the planner see whether
that really happens, so a charge that is not executed is not kept in the plan (and does not keep the heating plan
waiting for a busy heat pump):

- *Pause entity* (`dhw_pause_entity`, an `input_datetime` or timestamp sensor): the time until which planned charges
  are not executed, e.g. set by the automation after a manual setpoint change. While it lies in the future no
  charge (normal, hot, legionella) is planned to start before it; charges are planned from that moment on. A
  legionella deadline that falls inside the pause moves to the first day after it. The heat pump's own charge below
  *low - hysteresis* is still expected (during the pause up to the live setpoint, see below). A past, unknown or
  unavailable value has no effect.
- *Setpoint entity* (`dhw_setpoint_entity`): the heat pump's live tank setpoint. A planned charge whose start has
  passed only counts as running (`(running)`, extended when the tank needs longer) when the setpoint is above the
  low setpoint (+0.5 K) or the tank warmed by at least 1 K since the start to above the low setpoint. Until
  *start check grace time* (`dhw_start_grace_minutes`, 30 min) after the start it counts as running anyway (the
  automation writes at the quarter, sensors lag); without evidence after that it was not executed and is planned
  again like any other charge (if that is right now, it is not given a new grace period). Once confirmed it stays
  running until its end. While paused a charge only runs while the setpoint is raised and the tank is below it.
  The remaining part of a running charge is sized up to the live setpoint when that is lower than its target.
  After a restart of Home Assistant (no previous plan) a raised setpoint with the tank below it, set less than
  *maximum charge duration* ago, is taken as a running charge (kind from the setpoint: legionella / hot / normal).
  Without a setpoint entity, or while it is unavailable, every started charge counts as running (as before).

`hot_water` shows `paused_until` and `start_check` (`state`: `waiting`, `confirmed`, `not_started`, `paused`,
`paused_running`, `restored`, `unchecked` or none; `setpoint`; `since`); a running block has `confirmed`.

| Option | Default | Meaning |
|---|---|---|
| Tank setpoint entity (`dhw_setpoint_entity`) | - | heat pump tank setpoint (number/sensor) |
| Start check grace time (`dhw_start_grace_minutes`) | 30 min | 5..120 |
| Pause entity (`dhw_pause_entity`) | - | input_datetime / timestamp sensor |

Hot water is planned first; heating and battery are then optimised around it (sequential, which keeps the
runtime low; space heating is flexible enough that the loss is small).

Hot water at the edge of a heating run (`dhw_at_heat_edges`, default on): the optimiser often keeps a heating run going
through a planned charge (the heat pump heats the tank in the middle of the run, so space heating stops and starts
again). After the optimisation such a charge is moved to the start or the end of that run, whichever has the lower
exact objective (same model and objective as the post-check; battery schedule kept), so space heating runs without an
interruption. The heating run itself keeps its slots. A charge is only moved when the new place keeps the hot-water
rules: not in the current quarter, the same calendar day, outside peak periods and other charges or legionella cycles,
the minimum time between charges, a legionella charge inside its window, a start the heat pump would make (tank below
setpoint - hysteresis for a start within 3 hours), after a pause, and no extra comfort deficit; otherwise it stays.
Running charges are never moved. Moved charges have `moved_from` in `blocks`; `hot_water` lists them in
`moved_to_heat_edges` (with `cost_change` of the objective).

## Inputs

| Input | Required | Notes |
|---|---|---|
| Room temperature sensor | yes | with long-term statistics (state_class measurement) |
| Outdoor temperature sensor | yes | the sensor the model was fitted on |
| Weather entity | yes | hourly forecast via `weather.get_forecasts`; an hourly bias profile (forecast minus sensor) can be set |
| Heat pump heat output (W/kW) | recommended | history for the state estimate; optional "space heating active" sensor separates hot water |
| Grid import energy | yes | household load profile = import - export + PV - heat pump - battery (see Household profile) |
| Grid export, PV energy, heat pump energy | optional | |
| Battery charge / discharge energy | optional | energy counters at the AC side (kWh/Wh, total increasing): the battery is left out of the household load, and today's accounting uses them instead of the state of charge |
| PV power | optional | history for the solar gains |
| PV forecast | optional | sensors with a `detailedForecast` attribute (Solcast) |
| Prices | yes | `tibber` (service `tibber.get_prices`) or `attributes` (a sensor with a price list in its attributes, e.g. Nord Pool `raw_today`/`raw_tomorrow`, ENTSO-e `prices`, Tibber Prices `outlook_quarters`) |
| Price sensor statistics | yes | expected prices beyond the known ones |
| Price breakdown sensor | optional | all-in price with an `energy_price` attribute: taxes per kWh live |
| Price forecast entity | optional | spot price series with `raw_today` / `raw_tomorrow` / `raw_forecast` attributes (e.g. the price forecast series of [Energy Price Forecast EU](https://github.com/BackupBaTTerY/energypriceforecast-home-assistant), base price). Used for slots without a known price as spot × (1 + VAT) + fixed part; the fixed part is the median difference over the slots where both prices are known (at least 8), otherwise the fixed costs setting / price breakdown sensor |
| Peak periods entity | optional | `periods` attribute `[{start, end}]` (e.g. from a price integration); otherwise the most expensive share of each day |
| Net metering switch, export price sensor | optional | export price = import price - fee with net metering; otherwise (price - taxes) / (1 + VAT) - export fee |
| Battery state of charge | for battery planning | kWh or % |
| Battery capacity, max charge / discharge power entities | optional | planning limits for all quarters, read at every replan from the state or a named attribute (e.g. an `input_number` setting in W); W/kW and Wh/kWh by unit; the capacity and power numbers are the fallback when unavailable. The battery sensor shows the values used (`capacity`, `charge_kw`, `discharge_kw`, `min_soc`, `max_soc`, `live_limits`) |
| Live max charge / discharge power entities | optional | the battery's momentary allowed power from the state or a named attribute (e.g. `max_charge_power` / `max_discharge_power` of a power control entity, which the battery management system lowers to 0 when the battery is empty or full). Only the current quarter is limited to min(planning limit, live value); later quarters use the planning limits, so an empty battery still plans to charge and discharge later. Unavailable = no extra limit. Shown as `live_charge_kw` / `live_discharge_kw` on the battery sensor |
| Battery minimum / maximum charge entities | optional | % or kWh, read live; minimum = highest available of the listed entities (e.g. discharge limit and backup reserve); the minimum / maximum charge numbers are the fallback |
| Tank temperature, legionella entity, external schedule | optional | hot water |

Units are taken from the entities (`W`/`kW`, `Wh`/`kWh`, `ct/kWh`/`EUR/kWh`, `°C`/`°F`).

## Outputs

`sensor.<name>_plan`: state = heating blocks within the known prices as `ISO-start/hours;...` (or `none`).
Attributes include `blocks`, `blocks_tail` (provisional, beyond the known prices), `next_block_start`,
`tr` / `ts` / `tr_tail` / `ts_tail` (predicted room / mass temperature per quarter), `floor` / `floor_tail` (comfort minimum per quarter, for the room temperature at the end of the quarter, i.e. `tr[k + 1]`; the night minimum in the night hours), `heat_kw` / `dhw_heat_kw` / `solar_gain_kw` (+ `_tail`: planned space heat, planned hot-water heat and expected solar heat, thermal kW per quarter), `tr_min`, `tr_max`, `tr_next_block`,
`tr_min_until_next_block`, `heat_kwh`, `elec_kwh`, `cost`, `energy` (house, heat pump, hot water, solar, import,
export, average prices), `cost_breakdown` (house, heat pump, solar, battery, wear, standby, total), `blocks_without_battery`, `battery_benefit` (expected saving of the plan with battery vs. the same plan without battery: cost difference incl. wear and standby, corrected for the change in stored energy and stored heat; `known_prices`, `horizon`, `per_day`),
`net_metering`, `net_metering_fee`, `price_forecast` (entity, slots used, learned fixed part), `running_block`
(start and end of a block that already started, else null), `restored_plan` (first run after a restart, see Running
blocks), `today`, `horizon_end`, `created`,
`runtime_s`, `error`.

Per-slot loads on the plan grid (first slot = `t0`, 15 minutes, one value per quarter until the end of the known prices;
the same slots as the battery `code`/`soc`, and `tr` has one value more: the state at the start of each slot plus the
end): `house_kw` (expected household electricity without heat pump and battery, kW), `hp_kw` (planned heat pump
electricity incl. hot water charges, kW), `dhw_kw` (the hot water part of `hp_kw`, kW) and `heat_kw` (planned space
heating output, thermal kW, without hot water). `house_kw_tail`, `hp_kw_tail`, `dhw_kw_tail` and `heat_kw_tail` continue
these after `horizon_end` (aligned like `tr_tail`; provisional).
`house_profile`: `today` (expected household kW per quarter of the current day, local time), `weekdays` (`mon`..`sun`,
96 values each), `kwh_per_day`, `evening_peak` (per weekday: time and kW of the highest quarter 16–22 h),
`level_samples`, `shape_days`, `archive_days`, `weeks`, `built`, `source` (`statistics` = daily build, `run` =
fallback). These attributes, like `tr`, `today` and the other per-slot lists, are not written to the recorder.

`today` is the money of the current day in three parts: `realised` (local midnight until the current quarter, from the
5-minute statistics of the import, export, PV, heat pump and battery entities and today's prices), `rest` (the plan
from now until midnight) and `total` (the sum), plus `tomorrow` (plan for the next day, provisional;
`tomorrow_known_share` = share of quarters with known prices). Each part has the real meter flows (`import_kwh`,
`import_cost`, `export_kwh`, `export_revenue`, `net`, average prices) and an attribution that adds up to `net`:
`house` (without hot water), `boiler` (hot water), `heating`, `solar_self` (saving from self-use), `solar_export`
(export revenue of the surplus), `battery`, `total`, with the matching kWh and `battery_wear` (not in the total). The plan's `cost_breakdown` also has `battery_standby` (not in the total). The battery sensor shows `min_margin`, `soc_band`, and
for the whole horizon `min_margin_total` and `soc_band_penalty` (optimiser preferences, not money). `reserve_applied` and
`reserve` show the battery reserve: `reserve_pct` and `hours` (settings), `reason` (`off`, `charge_planned`,
`at_minimum` (nothing above the minimum), `covered_by_minimum` (the minimum is at or above the reserve),
`no_charge_planned`), `note` (readable), `floor` (planning minimum %, the lower of the reserve and the current charge),
`stop_soc` (also flat as `reserve_stop_soc`: while applied, an executor should not discharge below this %, also when it
covers more house load than planned), `charge_kwh` (stored within the window in the normal plan), `replanned` (the
second run was used), `given_up` (money: what the reserve costs over the horizon compared with the normal plan, incl.
the value of the energy and heat stored at the end, without comfort penalties and optimiser preferences, before
hot-water charges move to the heating edges) and `runtime_s` of the second run (also included in the plan's `runtime_s`).
Positive = cost, negative = revenue or saving. In `realised` the house is the remainder behind the meter, hot water is
the heat pump electricity while space heating is off (needs the heating-active entity), and the battery energy comes
from the battery energy counters when both are configured and have statistics today, otherwise from its level
(`realised_battery_source`: `energy_counters` or `state_of_charge`); meter timing differences end up in `battery`.

`sensor.<name>_battery`: state = readable summary (e.g. `Charge 12:00-13:00 3.5 kWh (solar)`), or `off`.
Attributes: `blocks` (action, start, end, kWh, via), `soc` (kWh per quarter), `code` (`start|letters`, one letter per
quarter: `C` charge from solar, `F` charge from the grid, `D` discharge for the house, `X` discharge with export,
`P` idle; a discharge below full power whose planned export is smaller than one grid step is `D`: it only exists because
the grid cannot match the house load, so an executor should cover the house to net zero), `soc_step` (kWh of one grid step;
`soc` values are multiples of it from the minimum, published to 0.001 kWh), `prices`, `feed_in_prices`. The battery is optimised over the tail too (expected prices); that part is
tentative and published separately: `horizon_end`, `code_tail` (letters, first one = the slot starting at `horizon_end`),
`soc_tail` (kWh at the end of each tail slot; the last value of `soc` is the charge at `horizon_end`), `blocks_tail`,
`prices_tail`, `feed_in_prices_tail`. Energy still stored at the end of the tail is valued at no less than its export
value, so the plan does not empty the battery into the grid in its last slots.

`sensor.<name>_hot_water`: state = readable summary of the planned tank charges. Attributes: `mode`, `blocks`
(start, end, kWh, price, provisional, `kind` normal/legionella/hot, `setpoint` for legionella/hot, `heat_kwh` and
expected `start_temp`), `schedule`
(`ISO-start/hours;...`), `next_start`, `done_today`, `tank_temp`, `legionella_active`, `kwh`, `legionella` (mode; with
mode plan also `last`, `source`, `earliest`, `due`, `overdue`, `temp`, `setpoint`, `planned_start`, `planned_end`,
`running`), `paused_until`, `start_check` (see Pause and start check).

The summaries follow the Home Assistant language (English or Dutch). The previous plan is kept when a run
fails; the error is shown in the `error` attribute.

Service `heat_planner.replan` computes a new plan right away.

Number entities `number.<name>_min_temp`, `_max_temp`, `_hard_min_temp`, `_night_min_temp` and `_safety_margin` (configuration) show and
change the same comfort options as the options dialog, so they can be put on a dashboard. Changing them re-runs the
planner without reloading the integration; values that break the rules of the options dialog are rejected.

## Installation

1. HACS → Integrations → menu → Custom repositories → add `https://github.com/TAW-V/heat-planner` (type
   Integration), install **Heat Planner** and restart Home Assistant.
   Manual: copy `custom_components/heat_planner` into your `config/custom_components` folder and restart.
2. Settings → Devices & services → Add integration → **Heat Planner**, pick your sensors.
3. Tune the model and comfort settings under **Configure** (groups: sources, energy, prices, comfort, building,
   heat pump, battery, hot water).

No extra Python packages are needed (only numpy, which ships with Home Assistant).

Optional one-time YAML import (for scripted migrations): a `heat_planner:` block in `configuration.yaml` with the
option keys (see `custom_components/heat_planner/engine/params.py`) creates a config entry at startup; remove the
block afterwards.

## Dashboard examples

Example cards (heat plan in words, room temperature, price and battery charts, settings) are in
[examples/dashboard.md](examples/dashboard.md).

## Limitations

- Planning only: nothing is controlled. Results depend on how well the model parameters fit your house.
- Heat pump modulation is not modelled: a heating block runs at full-load output. Flow temperature, heating curve
  and room-by-room effects are not modelled; one room sensor represents the house.
- The model is linear and fitted around normal operation; recheck it after the first frost period.
- Hot water is planned before heating (sequential), not fully jointly.
- PV beyond the forecast horizon uses the last forecast day at half weight; prices beyond the known prices use
  the price forecast entity where configured and available, otherwise last week's hourly medians.
- Only `°C`-based comfort settings; temperature sensors in `°F` are converted.
- A running heating block is known from the previous planning run only; right after a restart of Home Assistant
  a block that already started is not kept by the planner.

## Development

`custom_components/heat_planner/engine` is pure Python + numpy and has no Home Assistant imports; run the offline
tests with `python -m pytest tests`.

## License

MIT
