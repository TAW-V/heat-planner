"""Offline tests of the planning engine with synthetic data (no Home Assistant needed).

Run with `python -m pytest tests` or `python tests/test_engine.py`.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
import types
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_components", "heat_planner")
# load the engine package without importing the Home Assistant parts of the integration
pkg = types.ModuleType("heat_planner")
pkg.__path__ = [ROOT]
sys.modules.setdefault("heat_planner", pkg)

from heat_planner.engine import params as P  # noqa: E402
from heat_planner.engine import planner  # noqa: E402
from heat_planner.engine.model import dhw_charge, dhw_start_temp  # noqa: E402
from heat_planner.engine.inputs import forecast_adder, forecast_price_dict, price_dict, prices_from_attributes  # noqa: E402

TZ = "Europe/Amsterdam"
OPTIONS = {
    P.ROOM_TEMP_ENTITY: "sensor.room_temperature",
    P.OUTDOOR_TEMP_ENTITY: "sensor.outdoor_temperature",
    P.WEATHER_ENTITY: "weather.home",
    P.HEAT_OUTPUT_ENTITY: "sensor.heat_pump_heat_power",
    P.PV_POWER_ENTITY: "sensor.pv_power",
    P.PV_FORECAST_ENTITIES: ["sensor.pv_forecast_today", "sensor.pv_forecast_tomorrow"],
    P.IMPORT_ENERGY_ENTITY: "sensor.grid_import",
    P.EXPORT_ENERGY_ENTITY: "sensor.grid_export",
    P.PV_ENERGY_ENTITY: "sensor.pv_energy",
    P.HP_ENERGY_ENTITY: "sensor.heat_pump_energy",
    P.PRICE_ENTITY: "sensor.electricity_price",
    P.BATTERY_SOC_ENTITY: "sensor.battery_energy",
    P.DHW_TANK_ENTITY: "sensor.tank_temperature",
}


def synthetic_raw(now: float | None = None) -> dict:
    """two days of history and ~40 h of quarter-hour prices for a mild autumn day"""
    tz = ZoneInfo(TZ)
    if now is None:
        now = dt.datetime(2026, 11, 3, 14, 7, tzinfo=tz).timestamp()
    t5 = np.arange(now - 2 * 86400, now, 300)
    hod = np.array([dt.datetime.fromtimestamp(x, tz).hour + dt.datetime.fromtimestamp(x, tz).minute / 60 for x in t5])
    out_t = 8 + 3 * np.sin((hod - 9) / 24 * 2 * math.pi)
    room = 20 + 0.4 * np.sin((hod - 15) / 24 * 2 * math.pi)
    pv = np.maximum(0, 4000 * np.sin((hod - 8) / 9 * math.pi)) * ((hod > 8) & (hod < 17))
    heat = np.where((hod > 11) & (hod < 14), 8.0, 0.0)
    ms = lambda a: [dict(start=float(x) * 1000, mean=float(v), max=float(v)) for x, v in zip(t5, a)]
    th = np.arange((now - 8 * 86400) // 3600 * 3600, now, 3600)
    hh = np.array([dt.datetime.fromtimestamp(x, tz).hour for x in th])
    hourly = lambda a: [dict(start=float(x) * 1000, change=float(v), mean=float(v)) for x, v in zip(th, a)]
    price_h = 0.25 + 0.10 * np.isin(hh, [7, 8, 17, 18, 19]) - 0.06 * np.isin(hh, [1, 2, 3, 4, 12, 13])
    d0 = dt.datetime.fromtimestamp(now, tz).replace(hour=0, minute=0, second=0, microsecond=0)
    tq = np.arange(d0.timestamp(), d0.timestamp() + 2 * 86400, 900)
    hq = np.array([dt.datetime.fromtimestamp(x, tz).hour for x in tq])
    pq = 0.25 + 0.10 * np.isin(hq, [7, 8, 17, 18, 19]) - 0.06 * np.isin(hq, [1, 2, 3, 4, 12, 13])
    fc = [dict(datetime=dt.datetime.fromtimestamp(x, tz).isoformat(), temperature=8 + 3 * math.sin((dt.datetime.fromtimestamp(x, tz).hour - 9) / 24 * 2 * math.pi))
          for x in np.arange(now // 3600 * 3600, now + 72 * 3600, 3600)]
    det = [dict(period_start=dt.datetime.fromtimestamp(x, tz).isoformat(),
                pv_estimate=max(0.0, 3.0 * math.sin((dt.datetime.fromtimestamp(x, tz).hour - 8) / 9 * math.pi)) if 8 < dt.datetime.fromtimestamp(x, tz).hour < 17 else 0.0)
           for x in np.arange(d0.timestamp(), d0.timestamp() + 2 * 86400, 1800)]
    st = lambda s, unit=None, **a: dict(s=str(s), a=dict(a, **({"unit_of_measurement": unit} if unit else {})), lc=now - 3600)
    states = {
        "sensor.room_temperature": st(20.1, "°C"), "sensor.outdoor_temperature": st(9.0, "°C"), "weather.home": st("cloudy", temperature_unit="°C"),
        "sensor.heat_pump_heat_power": st(0, "kW"), "sensor.pv_power": st(1500, "W"),
        "sensor.pv_forecast_today": st(10, "kWh", detailedForecast=det[:48]), "sensor.pv_forecast_tomorrow": st(10, "kWh", detailedForecast=det[48:]),
        "sensor.grid_import": st(1000, "kWh"), "sensor.grid_export": st(500, "kWh"), "sensor.pv_energy": st(900, "kWh"),
        "sensor.heat_pump_energy": st(300, "kWh"), "sensor.electricity_price": st(0.3, "EUR/kWh"), "sensor.battery_energy": st(3.0, "kWh"),
        "sensor.tank_temperature": st(42, "°C"),
    }
    return dict(now=now, tz=TZ, states=states, prices=[dict(start=float(x), price=float(v)) for x, v in zip(tq, pq)], weather=fc,
                stats_hour={"sensor.grid_import": hourly(np.full(len(th), 0.6)), "sensor.grid_export": hourly(np.zeros(len(th))),
                            "sensor.pv_energy": hourly(np.zeros(len(th))), "sensor.heat_pump_energy": hourly(np.full(len(th), 0.1)),
                            "sensor.electricity_price": hourly(price_h)},
                stats_5min={"sensor.room_temperature": ms(room), "sensor.outdoor_temperature": ms(out_t),
                            "sensor.heat_pump_heat_power": ms(heat), "sensor.pv_power": ms(pv), "sensor.tank_temperature": ms(np.full(len(t5), 42.0))})


def test_heating_plan_keeps_comfort():
    r = planner.run(synthetic_raw(), dict(OPTIONS))
    assert r["tr_min"] >= P.NUMBERS[P.HARD_MIN_TEMP][0]
    assert r["tr_max"] <= P.NUMBERS[P.MAX_TEMP][0] + 0.3
    assert "battery" not in r
    assert r["hot_water"]["mode"] == "off"
    assert isinstance(r["schedule"], str)


def test_joint_battery_and_hot_water():
    o = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.DHW_MODE: "plan"})
    r = planner.run(synthetic_raw(), o, lang="en")
    b = r["battery"]
    assert len(b["soc"]) == len(r["tr"])
    cap = P.NUMBERS[P.BAT_CAPACITY][0]
    assert all(-1e-9 <= s <= cap + 1e-9 for s in b["soc"])
    hw = r["hot_water"]
    assert hw["mode"] == "plan" and hw["blocks"], hw
    # the planned charges avoid the most expensive quarters
    for blk in hw["blocks"]:
        assert dt.datetime.fromisoformat(blk["start"]).hour not in (7, 8, 17, 18, 19)


def test_defaults_are_stable():
    p = P.normalise({})
    assert p[P.MIN_TEMP] == 18.5 and p[P.MAX_TEMP] == 22.0 and len(p["_bias"]) == 24


def test_price_parsers():
    hourly = [dict(start=f"2026-11-03T{h:02d}:00:00+01:00", price=0.1 * h) for h in range(3)]
    d = price_dict(hourly)
    assert len(d) == 12   # hourly prices are spread over the quarters
    attrs = {"raw_today": [dict(start="2026-11-03T00:00:00+01:00", end="2026-11-03T01:00:00+01:00", value=25.0)]}
    assert prices_from_attributes(attrs, "c/kWh")[0]["price"] == 0.25


def test_price_forecast():
    attrs = {"raw_today": [dict(start=f"2026-11-03T{h:02d}:00:00+01:00", value=100.0) for h in range(3)],
             "raw_forecast": [dict(start="2026-11-03T02:00:00+01:00", value=999.0),
                              dict(start="2026-11-03T03:00:00+01:00", value=200.0)]}
    spot = forecast_price_dict(attrs, "EUR/MWh")
    assert len(spot) == 16 and max(spot.values()) == 0.2   # published values win over the forecast
    known = {k: v * 1.21 + 0.13 for k, v in spot.items() if v == 0.1}
    adder, n = forecast_adder(known, spot, 0.21, 0.0)
    assert n == 12 and abs(adder - 0.13) < 1e-9
    assert forecast_adder({}, spot, 0.21, 0.05) == (0.05, 0)



def test_comfort_penalties_configurable():
    p = P.normalise({})
    assert p[P.MARGIN_PENALTY] == 2.0 and p[P.COMFORT_PENALTY] == 20.0
    base = planner.run(synthetic_raw(), dict(OPTIONS))
    same = planner.run(synthetic_raw(), dict(OPTIONS, **{P.MARGIN_PENALTY: 2.0, P.COMFORT_PENALTY: 20.0}))
    assert same["schedule"] == base["schedule"]
    firm = planner.run(synthetic_raw(), dict(OPTIONS, **{P.MARGIN_PENALTY: 50.0}))
    assert firm["heat_kwh"] >= base["heat_kwh"] - 1e-6   # a firmer margin never plans less heat


def test_night_floor():
    tz = ZoneInfo(TZ)
    p = P.normalise({})
    assert not P.night_active(p) and P.night_hours(p) == set()       # off by default
    assert P.night_hours(P.normalise({P.NIGHT_START_HOUR: 23, P.NIGHT_END_HOUR: 6})) == {23, 0, 1, 2, 3, 4, 5}
    assert P.night_hours(P.normalise({P.NIGHT_START_HOUR: 1, P.NIGHT_END_HOUR: 5})) == {1, 2, 3, 4}
    # night minimum never above the minimum; hard minimum never above the night minimum while it is active
    q = P.normalise({P.MIN_TEMP: 19.0, P.NIGHT_MIN_TEMP: 20.0, P.HARD_MIN_TEMP: 18.8, P.NIGHT_START_HOUR: 23, P.NIGHT_END_HOUR: 6})
    assert q[P.NIGHT_MIN_TEMP] == 19.0
    q = P.normalise({P.MIN_TEMP: 19.6, P.NIGHT_MIN_TEMP: 18.0, P.HARD_MIN_TEMP: 18.5, P.NIGHT_START_HOUR: 23, P.NIGHT_END_HOUR: 6})
    assert q[P.HARD_MIN_TEMP] == 18.0
    raw = synthetic_raw()
    base = planner.run(raw, dict(OPTIONS, **{P.MIN_TEMP: 19.6}))
    assert set(base["floor"]) == {19.6}
    o = dict(OPTIONS, **{P.MIN_TEMP: 19.6, P.NIGHT_MIN_TEMP: 18.0, P.NIGHT_START_HOUR: 23, P.NIGHT_END_HOUR: 6})
    r = planner.run(synthetic_raw(), o)
    t0 = dt.datetime.fromisoformat(r["t0"]).timestamp()
    for k, v in enumerate(r["floor"] + r["floor_tail"]):
        h = dt.datetime.fromtimestamp(t0 + (k + 1) * 900, tz).hour   # floor k applies to the room temperature at the end of slot k
        assert v == (18.0 if h in (23, 0, 1, 2, 3, 4, 5) else 19.6), (k, h, v)
    assert r["settings"][P.NIGHT_MIN_TEMP] == 18.0 and r["settings"][P.NIGHT_START_HOUR] == 23
    assert r["heat_kwh"] <= base["heat_kwh"] + 1e-6     # a lower night floor never needs more heat
    assert r["tr_min"] >= 18.0 - 0.3


def test_heat_output_follows_supply_temperature():
    from heat_planner.engine.model import cop, heat_output
    p = P.normalise({})
    assert float(heat_output(p, [8.0])[0]) == 10.0 - 0.6 * 3      # outdoor curve (defaults)
    # supply model: 0.855 x (35 - 20) - 5.4 - 0.04 x 8 = 7.105 kW; COP from the same (lower) heat output
    p["_supply_temp"], p["_room_ref"] = 35.0, 20.0
    q35 = float(heat_output(p, [8.0])[0])
    assert abs(q35 - 7.105) < 1e-9
    p["_supply_temp"] = 30.0
    q30 = float(heat_output(p, [8.0])[0])
    assert q30 < q35 and float(cop(p, [8.0], [q30])[0]) >= float(cop(p, [8.0], [q35])[0])
    p["_supply_temp"] = 21.0
    assert float(heat_output(p, [8.0])[0]) == P.SUPPLY_MIN_HEAT_KW
    raw = synthetic_raw()
    base = planner.run(raw, dict(OPTIONS))
    assert base["heat_pump"]["model"] == "outdoor_curve" and base["supply_temp"] is None
    assert P.NUMBERS[P.HP_MIN_HEAT][0] <= base["heat_pump"]["heat_kw"] <= P.NUMBERS[P.HP_MAX_HEAT][0]   # outdoor curve
    o = dict(OPTIONS, **{P.SUPPLY_TEMP_ENTITY: "number.max_flow_temp"})
    # entity configured but missing / unavailable / implausible: the outdoor curve as before
    for state in (None, "unavailable", "5"):
        r2 = synthetic_raw()
        if state is not None:
            r2["states"]["number.max_flow_temp"] = dict(s=state, a={"unit_of_measurement": "°C"}, lc=r2["now"] - 3600)
        r = planner.run(r2, o)
        assert r["supply_temp"] is None and r["schedule"] == base["schedule"], state
    hot, cold = synthetic_raw(), synthetic_raw()
    hot["states"]["number.max_flow_temp"] = dict(s="40", a={"unit_of_measurement": "°C"}, lc=hot["now"] - 3600)
    cold["states"]["number.max_flow_temp"] = dict(s="30", a={"unit_of_measurement": "°C"}, lc=cold["now"] - 3600)
    rh, rc = planner.run(hot, o), planner.run(cold, o)
    assert rh["supply_temp"] == 40.0 and rh["heat_pump"]["model"] == "supply_temp"
    assert rh["settings"][P.SUPPLY_TEMP_ENTITY] == "number.max_flow_temp" and rh["settings"][P.HP_SUPPLY_SLOPE] == 0.855
    tr = rh["heat_pump"]["room_temp_ref"]       # current room (about 20), at most min_temp (18.5 by default) + 0.5
    assert tr == P.NUMBERS[P.MIN_TEMP][0] + P.SUPPLY_ROOM_ABOVE_MIN
    assert rh["heat_pump"]["heat_kw"] > rc["heat_pump"]["heat_kw"] and rh["heat_pump"]["cop"] < rc["heat_pump"]["cop"]
    # a lower supply temperature (less output per hour) needs longer heating for the same comfort
    hours = lambda r: sum(b[1] for b in r["blocks"]) + sum(b[1] for b in r["blocks_tail"])
    assert hours(rc) >= hours(rh)


def test_hot_water_moves_to_the_edge_of_a_heating_run():
    tz = ZoneInfo(TZ)
    o = dict(OPTIONS, **{P.DHW_MODE: "plan"})
    off = planner.run(synthetic_raw(), dict(o, **{P.DHW_AT_HEAT_EDGES: False}))
    on = planner.run(synthetic_raw(), o)                     # default: on

    def runs(r):
        return [(dt.datetime.fromisoformat(a).timestamp(), dt.datetime.fromisoformat(a).timestamp() + h * 3600)
                for a, h in r["blocks"] + r["blocks_tail"]]

    def inside(r):
        n = 0
        for b in r["hot_water"]["blocks"]:
            s, e = dt.datetime.fromisoformat(b["start"]).timestamp(), dt.datetime.fromisoformat(b["end"]).timestamp()
            n += any(a < s and e < z for a, z in runs(r))
        return n
    assert inside(off) > 0                                   # the scenario has a charge in the middle of a heating run
    assert inside(on) == 0 and runs(on) == runs(off)         # moved to an edge; the heating runs themselves are unchanged
    mv = on["hot_water"]["moved_to_heat_edges"]
    assert mv and off["hot_water"]["moved_to_heat_edges"] is None
    for x in mv:
        s, f = dt.datetime.fromisoformat(x["start"]), dt.datetime.fromisoformat(x["moved_from"])
        assert s.astimezone(tz).date() == f.astimezone(tz).date() and s != f
        assert any(abs(a - s.timestamp()) < 1 or abs(z - (s.timestamp() + 3600)) < 1 for a, z in runs(on))
    by = {b["start"]: b for b in on["hot_water"]["blocks"]}
    assert all(by[x["start"]]["moved_from"] == x["moved_from"] for x in mv)
    # the charges keep their length, kind and energy; the exact cost changes only a little
    assert sorted(round(b["kwh"], 2) for b in on["hot_water"]["blocks"] if b["kwh"]) == \
        sorted(round(b["kwh"], 2) for b in off["hot_water"]["blocks"] if b["kwh"])
    assert abs(on["cost"] - off["cost"]) < 0.25 and on["tr_min"] >= off["tr_min"] - 0.05
    # hot-water load and space heat never overlap in the published per-quarter series
    assert all(not (h > 0 and d > 0) for h, d in zip(on["heat_kw"], on["dhw_kw"]))


def test_running_block_is_kept():
    raw = synthetic_raw()
    now = raw["now"]
    t0 = now // 900 * 900
    start, end = t0 - 2 * 900, t0 + 7 * 900          # started 30 min ago, planned until 1 h 45 min from now
    res = planner.run(raw, dict(OPTIONS), previous={"_heat_blocks": [[start, end]]})
    first = res["blocks"][0]
    s = dt.datetime.fromisoformat(first[0]).timestamp()
    assert s == start                                   # reported from its original start
    assert s + first[1] * 3600 >= end - 1e-6            # and kept at least until its planned end
    assert res["running_block"] is not None
    assert res["next_block_start"] == first[0]
    # without a previous plan nothing is forced
    free = planner.run(raw, dict(OPTIONS))
    assert free["running_block"] is None
    # a block that already ended is not forced again
    old = planner.run(raw, dict(OPTIONS), previous={"_heat_blocks": [[t0 - 12 * 900, t0 - 900]]})
    assert old["running_block"] is None and old["schedule"] == free["schedule"]


def test_day_accounting():
    from heat_planner.engine import accounting as A
    raw = synthetic_raw()
    tz = ZoneInfo(TZ)
    now = raw["now"]
    d0 = dt.datetime.fromtimestamp(now, tz).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    t5 = np.arange(d0 - 300, now // 900 * 900, 300)
    hod = np.array([dt.datetime.fromtimestamp(x, tz).hour for x in t5])
    imp = np.where(hod < 9, 0.05, 0.0)
    exp_ = np.where((hod >= 10) & (hod < 14), 0.15, 0.0)
    pv = np.where((hod >= 9) & (hod < 15), 0.25, 0.0)
    hp = np.where((hod >= 2) & (hod < 3), 0.15, 0.0)        # hot water at night (space heating off)
    rows = lambda a, key="change": [dict(start=float(x) * 1000, **{key: float(v)}) for x, v in zip(t5, a)]
    raw["stats_today"] = {"sensor.grid_import": rows(imp), "sensor.grid_export": rows(exp_), "sensor.pv_energy": rows(pv),
                          "sensor.heat_pump_energy": rows(hp), "sensor.battery_energy": rows(np.full(len(t5), 3.0), "mean")}
    opts = dict(OPTIONS, heating_active_entity="sensor.heating_active")
    raw["stats_5min"]["sensor.heating_active"] = [dict(start=float(x) * 1000, mean=0.0, max=0.0) for x in t5]
    r = planner.run(raw, opts)
    td = r["today"]
    rl, rest, tot = td["realised"], td["rest"], td["total"]
    sel = t5 >= d0
    assert abs(rl["import_kwh"] - imp[sel].sum()) < 0.06 and abs(rl["export_kwh"] - exp_[sel].sum()) < 0.06
    assert abs(rl["boiler_kwh"] - hp[sel].sum()) < 0.06 and rl["heating_kwh"] < 0.06
    for part in (rl, rest, tot):
        s = sum(part[k] for k in ("house", "boiler", "heating", "solar_self", "solar_export", "battery"))
        assert abs(s - part["total"]) < 0.06 and abs(part["total"] - part["net"]) < 0.02
        assert abs(part["import_cost"] - part["export_revenue"] - part["net"]) < 0.02
    assert abs(tot["net"] - rl["net"] - rest["net"]) < 0.02
    assert td["realised_until"] == td["rest_from"]
    assert abs(rest["net"] - r["cost"]) < 0.02 or td["tomorrow"] is not None
    # without statistics for today the plan part still works
    raw.pop("stats_today")
    assert planner.run(raw, opts)["today"]["realised"] is None


def test_post_check_never_worse():
    """the exact post-check only replaces the DP schedule when it is cheaper, and keeps the outputs consistent"""
    for o in (dict(OPTIONS), dict(OPTIONS, **{P.PLAN_BATTERY: True, P.DHW_MODE: "plan"})):
        r = planner.run(synthetic_raw(), o)
        pc = r["post_check"]
        assert "error" not in pc, pc
        assert pc["final_cost"] <= pc["dp_cost"] + 1e-9
        assert pc["runtime_ms"] < 2000
        assert len(r["tr"]) == len(r["ts"])
        for _, hours in r["blocks"] + r["blocks_tail"]:
            assert hours > 0


def test_live_battery_limits():
    st = {"number.power": dict(s="0", a=dict(unit_of_measurement="W", max_charge_power=2400, max_discharge_power="N/A")),
          "sensor.capacity": dict(s="7.1", a=dict(unit_of_measurement="kWh"))}
    p = P.normalise({P.BAT_CAPACITY_ENTITY: "sensor.capacity", P.BAT_CHARGE_POWER_ENTITY: "number.power",
                     P.BAT_CHARGE_POWER_ATTR: "max_charge_power", P.BAT_DISCHARGE_POWER_ENTITY: "number.power",
                     P.BAT_DISCHARGE_POWER_ATTR: "max_discharge_power", P.BAT_DISCHARGE_KW: 2.0})
    used = planner.live_battery(p, st)
    assert abs(p[P.BAT_CAPACITY] - 7.1) < 1e-9 and abs(p[P.BAT_CHARGE_KW] - 2.4) < 1e-9
    assert p[P.BAT_DISCHARGE_KW] == 2.0 and P.BAT_DISCHARGE_KW not in used   # unavailable -> configured number
    p = P.normalise({})
    assert planner.live_battery(p, st) == {} and p[P.BAT_CHARGE_KW] == P.NUMBERS[P.BAT_CHARGE_KW][0]


def test_live_battery_soc_limits():
    st = {"number.discharge_limit": dict(s="3", a=dict(unit_of_measurement="%")),
          "number.backup_reserve": dict(s="unknown", a=dict(unit_of_measurement="%")),
          "sensor.reserve_kwh": dict(s="1.4", a=dict(unit_of_measurement="kWh")),
          "number.charge_limit": dict(s="90", a=dict(unit_of_measurement="%"))}
    o = {P.BAT_CAPACITY: 7.0, P.BAT_MIN_SOC: 10.0, P.BAT_MAX_SOC: 95.0,
         P.BAT_MIN_SOC_ENTITIES: ["number.discharge_limit", "number.backup_reserve"], P.BAT_MAX_SOC_ENTITY: "number.charge_limit"}
    p = P.normalise(o)
    used = planner.live_battery(p, st)
    assert p[P.BAT_MIN_SOC] == 3.0 and p[P.BAT_MAX_SOC] == 90.0          # unknown backup reserve ignored
    assert used[P.BAT_MIN_SOC] == "number.discharge_limit"
    p = P.normalise(dict(o, **{P.BAT_MIN_SOC_ENTITIES: ["number.discharge_limit", "sensor.reserve_kwh"]}))
    planner.live_battery(p, st)
    assert abs(p[P.BAT_MIN_SOC] - 20.0) < 1e-9                         # 1.4 kWh of 7 kWh, the highest value wins
    p = P.normalise(dict(o, **{P.BAT_MIN_SOC_ENTITIES: ["number.backup_reserve"], P.BAT_MAX_SOC_ENTITY: "sensor.missing"}))
    assert planner.live_battery(p, st) == {} and p[P.BAT_MIN_SOC] == 10.0 and p[P.BAT_MAX_SOC] == 95.0


def test_house_changes_battery_and_glitches():
    from heat_planner.engine import profile as HP
    rows = lambda vals: [dict(start=float(i * 3600) * 1000, change=v) for i, v in enumerate(vals)]
    stats = {"imp": rows([1.0, 1.0, 1.0, 900.0]), "exp": rows([0.0, 0.5, 0.0, 0.0]), "hp": rows([0.2, 0.2, None, 0.2]),
             "bc": [dict(start=3600 * 1000.0, change=0.3)], "bd": [dict(start=0.0, change=0.4)]}
    ids = {"import": "imp", "export": "exp", "heat_pump": "hp", "battery_charge": "bc", "battery_discharge": "bd"}
    h = HP.house_changes(stats, ids, {})
    assert abs(h[0] - (1.0 - 0.2 + 0.4)) < 1e-9          # discharge added back, missing charge counts as 0
    assert abs(h[3600] - (1.0 - 0.5 - 0.2 - 0.3)) < 1e-9  # charge subtracted, missing discharge counts as 0
    assert 7200 not in h                                  # heat pump missing -> hour skipped
    assert 10800 not in h                                 # counter glitch (900 kWh in an hour) dropped
    # the oldest 5-minute row reports the whole counter as its change once its predecessor is purged
    five = {"imp": [dict(start=0.0, change=2000.0), dict(start=300000.0, change=0.1)]}
    assert HP.house_changes(five, {"import": "imp"}, {}, period_s=300, drop_first=True) == {300.0: 0.1}
    # without the battery options the result is the classic import - export + PV - heat pump
    h2 = HP.house_changes(stats, {k: v for k, v in ids.items() if not k.startswith("battery")}, {})
    assert abs(h2[0] - 0.8) < 1e-9


def test_house_profile_weekday_and_quarter():
    from heat_planner.engine import profile as HP
    tz = ZoneInfo(TZ)
    now = dt.datetime(2026, 11, 13, 16, 0, tzinfo=tz).timestamp()      # a Friday
    hourly, five = {}, {}
    d = dt.date(2026, 9, 1)
    while d < dt.date(2026, 11, 14):
        for h in range(24):
            s = dt.datetime(d.year, d.month, d.day, h, tzinfo=tz).timestamp()
            kw = 0.4 + (1.6 if h == 18 and d.weekday() == 1 else 0.6 if h == 18 else 0.0)   # Tuesday cooks more
            hourly[s] = kw
            for m in range(12):     # all the 18:00 energy in the first quarter
                q = m // 3
                five[s + m * 300] = (kw * 4 if (h == 18 and q == 0) else (0.0 if h == 18 else kw)) / 12
        d += dt.timedelta(days=1)
    arch = HP.merge_archive({"2020-01-01": [0.0] * 96}, HP.quarter_days(five, tz, HP._midnight(now, tz)), now, tz)
    assert "2020-01-01" not in arch and "2026-11-13" not in arch and len(arch) == (dt.date(2026, 11, 13) - dt.date(2026, 9, 1)).days
    prof = HP.build(hourly, arch, now, tz)
    assert HP.valid(prof)
    mon, tue = prof["days"][0], prof["days"][1]
    assert tue[72] > mon[72] + 0.5                           # weekday level kept (shrunk, not averaged away)
    assert mon[72] > 2 * mon[73]                             # quarter shape: peak in the first quarter of 18:00
    assert abs(sum(mon[72:76]) / 4 - 1.0) < 0.02 and abs(mon[0] - 0.4) < 1e-6   # the shape keeps the hourly energy
    t = np.array([dt.datetime(2026, 11, 17, 18, 0, tzinfo=tz).timestamp()])   # next Tuesday 18:00
    assert abs(HP.series(prof, t, tz)[0] - tue[72]) < 1e-9
    s = HP.summary(prof, now, tz)
    assert len(s["today"]) == 96 and s["evening_peak"]["tue"]["time"] == "18:00"


def test_plan_exposes_loads_and_profile():
    raw = synthetic_raw()
    o = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.DHW_MODE: "plan"})
    r = planner.run(raw, o)
    nk = len(r["battery"]["code"].split("|")[1])
    assert len(r["house_kw"]) == len(r["hp_kw"]) == len(r["dhw_kw"]) == nk == len(r["tr"]) - 1
    assert all(h >= d - 1e-9 for h, d in zip(r["hp_kw"], r["dhw_kw"])) and max(r["dhw_kw"]) > 0   # hp includes hot water
    assert abs(sum(r["house_kw"]) / 4 - r["energy"]["house_kwh"] + sum(r["dhw_kw"]) / 4) < 0.2
    assert r["house_profile"]["source"] == "run" and len(r["house_profile"]["today"]) == 96
    assert abs(r["house_kw"][0] - 0.5) < 1e-6              # synthetic house: 0.6 import - 0.1 heat pump
    # a profile prepared by the coordinator is used as is
    prof = dict(planner.build_house_profile(raw, o)[0])
    prof["days"] = [[1.25] * 96 for _ in range(7)]
    r2 = planner.run(dict(raw, house_profile=prof), o)
    assert set(r2["house_kw"]) == {1.25} and r2["house_profile"]["source"] == "statistics"


def test_accounting_battery_counters():
    raw = synthetic_raw()
    tz = ZoneInfo(TZ)
    now = raw["now"]
    d0 = dt.datetime.fromtimestamp(now, tz).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    t5 = np.arange(d0 - 300, now // 900 * 900, 300)
    hod = np.array([dt.datetime.fromtimestamp(x, tz).hour for x in t5])
    rows = lambda a, key="change": [dict(start=float(x) * 1000, **{key: float(v)}) for x, v in zip(t5, a)]
    imp = np.full(len(t5), 0.05)
    bc = np.where(hod < 6, 0.1, 0.0)            # charging at night from the grid
    bd = np.where(hod >= 10, 0.02, 0.0)
    raw["stats_today"] = {"sensor.grid_import": rows(imp + bc - bd), "sensor.grid_export": rows(np.zeros(len(t5))),
                          "sensor.pv_energy": rows(np.zeros(len(t5))), "sensor.heat_pump_energy": rows(np.zeros(len(t5))),
                          "sensor.battery_energy": rows(np.full(len(t5), 3.0), "mean"),
                          "sensor.bat_in": rows(bc), "sensor.bat_out": rows(bd)}
    o = dict(OPTIONS, **{P.BAT_CHARGE_ENERGY_ENTITY: "sensor.bat_in", P.BAT_DISCHARGE_ENERGY_ENTITY: "sensor.bat_out"})
    raw["states"]["sensor.bat_in"] = dict(s="1", a={"unit_of_measurement": "kWh"})
    raw["states"]["sensor.bat_out"] = dict(s="1", a={"unit_of_measurement": "kWh"})
    td = planner.run(raw, o)["today"]
    sel = t5 >= d0
    assert td["realised_battery_source"] == "energy_counters"
    assert abs(td["realised"]["house_kwh"] - imp[sel].sum()) < 0.06            # the battery is not household load
    assert abs(td["realised"]["battery_charge_kwh"] - bc[sel].sum()) < 0.06
    # without the options: state-of-charge method as before (flat SoC -> the battery shows up in the house residual)
    td2 = planner.run(raw, dict(OPTIONS))["today"]
    assert td2["realised_battery_source"] == "state_of_charge"
    assert abs(td2["realised"]["house_kwh"] - (imp + bc - bd)[sel].sum()) < 0.06


def test_battery_soc_grid():
    from heat_planner.engine import optimizer as O
    for lo, hi, cap in ((0.142, 7.1, 7.1), (0.213, 6.39, 7.1), (0.0, 7.0, 7.0), (1.0, 1.04, 7.0)):
        bat = dict(cap=cap, soc_min=lo, soc_max=hi, ds=O.SOC_STEP)
        g, ds = O.soc_grid(bat)
        assert ds <= O.SOC_STEP + 1e-12 and abs(np.diff(g) - ds).max() < 1e-9
        assert np.abs(g - lo).min() < 1e-9                                  # the minimum charge is a level
        assert hi - lo < O.SOC_STEP or np.abs(g - hi).min() < 1e-9          # and the maximum (unless the band is narrow)
        assert g[0] >= -1e-9 and g[-1] <= cap + 1e-9 and g[0] < ds and cap - g[-1] < ds
    # the planned battery power never exceeds the limits (AC side)
    o = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CHARGE_KW: 2.4, P.BAT_DISCHARGE_KW: 2.4, P.BAT_CAPACITY: 7.1, P.BAT_MIN_SOC: 2.0})
    r = planner.run(synthetic_raw(), o)
    soc = np.array(r["battery"]["soc"])
    d = np.diff(soc) / 0.25
    tol = 1 + O.STEP_TOLERANCE
    assert d.max() <= 2.4 * 0.922 * tol + 0.004 and -d.min() <= 2.4 / 0.922 * tol + 0.004   # soc published to 0.001 kWh
    assert soc[1:].min() >= 7.1 * 0.02 - 0.0006
    assert r["battery"]["soc_step"] > 0


def test_battery_grid_reaches_full_power():
    """the SoC step is chosen so that full charge and discharge power are (nearly) whole steps; min and max stay levels"""
    from heat_planner.engine import optimizer as O
    for cap, mn, pc, pd in ((7.3, 2, 3.0, 3.0), (7.1, 2, 3.0, 3.0), (7.1, 3, 2.4, 2.4), (7.0, 0, 3.5, 3.5), (7.3, 10, 3.0, 2.0)):
        bat = dict(cap=cap, soc_min=cap * mn / 100, soc_max=cap, ds=O.SOC_STEP, p_ch=pc, p_dis=pd, eta_c=0.922, eta_d=0.922)
        g, ds = O.soc_grid(bat)
        assert O.SOC_STEP * O.SOC_STEP_RANGE[0] - 1e-9 <= ds <= O.SOC_STEP * O.SOC_STEP_RANGE[1] + 1e-9
        assert np.abs(g - bat["soc_min"]).min() < 1e-9 and np.abs(g - bat["soc_max"]).min() < 1e-9
        ch = O.max_steps(pc * 0.25 * 0.922, ds) * ds / 0.922 / 0.25
        dis = O.max_steps(pd * 0.25 / 0.922, ds) * ds * 0.922 / 0.25
        assert pc * 0.95 <= ch <= pc * (1 + O.STEP_TOLERANCE) + 1e-9, (cap, mn, pc, ds, ch)
        assert pd * 0.95 <= dis <= pd * (1 + O.STEP_TOLERANCE) + 1e-9, (cap, mn, pd, ds, dis)
    # 7.3 kWh, 2 %, 3 kW both ways: both within 1 % of the limit
    g, ds = O.soc_grid(dict(cap=7.3, soc_min=0.146, soc_max=7.3, ds=O.SOC_STEP, p_ch=3.0, p_dis=3.0, eta_c=0.922, eta_d=0.922))
    assert O.max_steps(0.6915, ds) * ds / 0.922 * 4 >= 2.97 and O.max_steps(0.75 / 0.922, ds) * ds * 0.922 * 4 >= 2.97


def test_equal_prices_prefer_full_power_quarters():
    """hourly prices (4 equal quarters): grid charging uses few quarters, at most one of them below full power per hour"""
    tz = ZoneInfo(TZ)
    now = dt.datetime(2026, 11, 3, 22, 7, tzinfo=tz).timestamp()
    raw = synthetic_raw(now)
    raw["states"]["sensor.battery_energy"]["s"] = "0.2"
    o = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CHARGE_KW: 3.0, P.BAT_DISCHARGE_KW: 3.0, P.BAT_CAPACITY: 7.3, P.BAT_MIN_SOC: 2.0})
    b = planner.run(raw, o)["battery"]
    soc = np.array(b["soc"])
    code = b["code"].split("|")[1]
    t0 = dt.datetime.fromisoformat(b["code"].split("|")[0]).replace(tzinfo=tz)
    w = np.diff(soc) / 0.922 * 4
    hours = {}
    for k, c in enumerate(code):
        if c == "F":
            hours.setdefault((t0 + dt.timedelta(minutes=15 * k)).hour, []).append(w[k])
    assert hours
    for h, ws in hours.items():
        assert sum(x < 2.9 for x in ws) <= 1, (h, ws)


def test_small_export_is_house_cover():
    """a discharge whose planned export is below one grid step is D (cover the house, net zero), a real export stays X"""
    ds, eta = 0.1, 0.922
    step_kw = ds * eta / 0.25                      # 0.369 kW
    bat = np.array([-2 * step_kw, -2 * step_kw, -2 * step_kw, -1 * step_kw])
    house = np.array([0.61, 0.20, 0.0, 0.5])      # net0 = load without battery
    o = dict(bat=bat, net=house + bat, soc_step=ds)
    assert planner.battery_code(o, eta) == "DXXD"   # 0.13 kW export -> D; 0.54 kW -> X; no house load -> X; import -> D
    assert planner.battery_code(dict(o, soc_step=None), eta) == "XXXD"   # without a step: old behaviour
    assert planner.battery_code(dict(o, dis_steps_max=2), eta) == "XXXD"   # full discharge power: export intended
    assert planner.battery_code(dict(o, dis_steps_max=8), eta) == "DXXD"


def test_battery_standby_makes_holding_energy_cost():
    """battery_standby_kw (default 0.02) is a cost in every quarter the battery holds energy above its minimum"""
    assert P.normalise({})[P.BAT_STANDBY] == 0.02
    raw = synthetic_raw()
    base = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CHARGE_KW: 3.0, P.BAT_DISCHARGE_KW: 3.0, P.BAT_CAPACITY: 7.3, P.BAT_MIN_SOC: 2.0,
                            P.BAT_RESERVE: 0})
    r0 = planner.run(raw, dict(base, **{P.BAT_STANDBY: 0.0}))
    r1 = planner.run(raw, dict(base, **{P.BAT_STANDBY: 0.3}))
    lo = 7.3 * 0.02 + 1e-3

    def held(r):
        return sum(s > lo for s in r["battery"]["soc"][:-1])

    assert r0["cost_breakdown"]["battery_standby"] == 0
    assert r1["cost_breakdown"]["battery_standby"] > 0
    assert held(r1) < held(r0)                                   # an expensive standby: hold energy for fewer quarters
    assert r1["battery_benefit"]["known_prices"] < r0["battery_benefit"]["known_prices"]   # standby counts in the benefit


def _battery_only(prices, soc0, house_kw=0.5, **opts):
    """battery-only plan with the optimiser: no heating (heat pump busy all the time), no PV, feed = price - 0.025"""
    from heat_planner.engine import optimizer as O
    from heat_planner.engine.model import Model
    base = {P.PLAN_BATTERY: True, P.BAT_CAPACITY: 7.0, P.BAT_CHARGE_KW: 3.0, P.BAT_DISCHARGE_KW: 3.0, P.BAT_MIN_SOC: 2.0}
    p = P.normalise(dict(base, **opts))
    pr = np.asarray(prices, float)
    n = len(pr)
    inp = dict(To=np.full(n, 5.0), PV=np.zeros(n), E=np.full(n, house_kw), price=pr, feed=pr - 0.025, peak=np.ones(n, bool),
               dhw=np.ones(n, bool), dhw_kw=np.zeros(n), hours=np.arange(n) * 0.25)
    return O.plan(p, Model(p), inp, [20.0, 20.5, 0.0], battery=O.battery_options(p), soc0=soc0)


def test_min_margin_stops_cycling_for_cents():
    """battery_min_margin (default 0.03 per kWh discharged): no charge/discharge cycle for about a cent per kWh, but the
    battery still charges cheaply and serves the house when the spread clearly pays; the margin is not in the cost"""
    assert P.normalise({})[P.BAT_MIN_MARGIN] == 0.03
    off = {P.BAT_STANDBY: 0.0, P.BAT_BAND_PENALTY: 0.0}
    small = [0.20] * 24 + [0.20 / 0.85 + 0.035 + 0.01] * 24 + [0.20] * 48    # ~1 ct per kWh after losses and wear
    o0 = _battery_only(small, 0.14, **off, **{P.BAT_MIN_MARGIN: 0.0})
    o1 = _battery_only(small, 0.14, **off)
    assert o0["bat"].max() > 0.5 and o0["bat"].min() < -0.3          # without a margin it cycles for a cent
    assert np.abs(o1["bat"]).max() < 1e-9                              # with the default margin it stays idle
    big = [0.20] * 24 + [0.40] * 24 + [0.20] * 48
    o2 = _battery_only(big, 0.14, **off)
    assert o2["bat"][:24].max() > 1.0                                  # charges in the cheap hours
    assert np.all(o2["net"][24:48] < 0.5 - 0.3)                        # and covers the house in the expensive ones
    assert o2["hurdle"].sum() > 0
    # reported cost = money only (the margin is left out)
    pr = np.asarray(big)
    money = 0.25 * (pr * np.maximum(o2["net"], 0) - (pr - 0.025) * np.maximum(-o2["net"], 0)) + 0.035 * 0.25 * np.maximum(-o2["bat"], 0)
    assert np.allclose(o2["cost"], money)


def test_soc_band_penalty_shape_and_cap():
    """battery_band_*: per quarter rate x %-points outside 40..90 %, at most the cap per hour"""
    from heat_planner.engine import optimizer as O
    p = P.normalise({})
    assert (p[P.BAT_BAND_LOW], p[P.BAT_BAND_HIGH], p[P.BAT_BAND_PENALTY], p[P.BAT_BAND_PENALTY_MAX]) == (40.0, 90.0, 0.0001, 0.003)
    bat = dict(cap=10.0, band_low=40.0, band_high=90.0, band_rate=0.0001, band_max=0.003)
    pen = O.band_penalty(bat, np.array([0.0, 2.0, 3.5, 4.0, 6.0, 9.0, 9.5, 10.0]))
    assert np.allclose(pen, 0.25 * np.array([0.003, 0.002, 0.0005, 0, 0, 0, 0.0005, 0.001]))
    assert not O.band_penalty(dict(bat, band_rate=0.0), np.array([0.0])).any()
    assert P.normalise({P.BAT_BAND_LOW: 80, P.BAT_BAND_HIGH: 50})[P.BAT_BAND_HIGH] == 80


def test_soc_band_does_not_force_grid_charging_or_keep_energy():
    """the band penalty never charges an empty battery from the grid just to reach the band (flat prices), and after a price
    drop a full battery still uses its energy within the horizon (no sunk-cost hold)"""
    flat = 0.30 + 0.005 * np.sin(np.arange(192) / 96 * 2 * np.pi)
    o = _battery_only(flat, 0.14)
    assert np.abs(o["bat"]).max() < 1e-9 and o["band"].sum() > 0
    crash = 0.20 + 0.01 * np.random.default_rng(1).standard_normal(208)
    o = _battery_only(crash, 7.0)
    assert o["soc"][-1] < 0.5                                          # the stored energy is used or sold
    assert o["band"].max() <= 0.003 * 0.25 + 1e-12


def test_soc_band_is_bounded_by_standby_and_first_day():
    """the band preference is at most half the standby cost per quarter and only counts in the first BAND_HOURS (36 h), so it never
    keeps energy for long at low prices, never grid-charges to reach the band (whatever rate/cap), and is off with standby 0"""
    from heat_planner.engine import optimizer as O
    low = 0.12 + 0.003 * np.random.default_rng(3).standard_normal(240)     # full battery, price crash to 0.12
    o = _battery_only(low, 7.0)
    assert np.all(o["band"] <= O.BAND_STANDBY_SHARE * 0.02 * 0.25 * low + 1e-12)
    assert not o["band"][int(O.BAND_HOURS * 4):].any()
    assert o["soc"][96] < 0.4 * 7.0                                    # below the band within a day (held for ~2 days before)
    dip = np.r_[np.full(8, 0.28), np.full(232, 0.30)]                  # 20 %, a mild dip: no grid charging to reach 40 %
    for rate, cap in ((0.0001, 0.003), (0.01, 0.3), (0.1, 1.0)):
        o = _battery_only(dip, 1.4, **{P.BAT_BAND_PENALTY: rate, P.BAT_BAND_PENALTY_MAX: cap})
        assert o["bat"].max() < 1e-9, (rate, cap)
        assert o["band"].sum() <= 0.5 * 0.02 * O.BAND_HOURS * 0.30 + 1e-9        # bounded total per plan
    spread = np.r_[np.full(12, 0.35), np.full(228, 0.30)]             # standby 0: the band never blocks a real gain
    o = _battery_only(spread, 2.8, **{P.BAT_STANDBY: 0.0})
    assert o["soc"][12] < 0.5 and o["band"].sum() == 0


def test_min_margin_cancels_for_stored_energy():
    """the minimum margin only judges a new charge/discharge cycle: energy that is already stored is used exactly as without
    a margin, also when the terminal value is small (import 0.05, no standby)"""
    low = 0.05 + 0.002 * np.random.default_rng(2).standard_normal(240)
    off = {P.BAT_STANDBY: 0.0, P.BAT_BAND_PENALTY: 0.0}
    o0 = _battery_only(low, 7.0, **off, **{P.BAT_MIN_MARGIN: 0.0})
    o1 = _battery_only(low, 7.0, **off)
    assert o1["soc"][-1] < 0.5                                         # the stored energy is used, not kept as a hurdle
    assert abs(np.maximum(-o1["bat"], 0).sum() - np.maximum(-o0["bat"], 0).sum()) * 0.25 < 0.2
    assert abs(o1["cost"].sum() - o0["cost"].sum()) < 0.01


def test_live_battery_first_quarter_limit():
    """planning limits from settings (input_number in W) for all quarters, the live (BMS) limit only for the current quarter"""
    tz = ZoneInfo(TZ)
    now = dt.datetime(2026, 11, 3, 17, 7, tzinfo=tz).timestamp()     # expensive evening: a full battery discharges at once
    raw = synthetic_raw(now)
    st = raw["states"]
    st["sensor.battery_energy"] = dict(s="6.0", a=dict(unit_of_measurement="kWh"))
    st["input_number.max_charge"] = dict(s="2400", a=dict(unit_of_measurement="W"))
    st["input_number.max_discharge"] = dict(s="2400.0", a=dict(unit_of_measurement="W"))
    st["number.power"] = dict(s="0", a=dict(unit_of_measurement="W", max_charge_power=2500, max_discharge_power=0))
    o = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CAPACITY: 7.1, P.BAT_CHARGE_KW: 3.5, P.BAT_DISCHARGE_KW: 3.5,
                         P.BAT_CHARGE_POWER_ENTITY: "input_number.max_charge", P.BAT_DISCHARGE_POWER_ENTITY: "input_number.max_discharge"})
    # planning limits read from the settings (state, no attribute, W -> kW)
    p = P.normalise(o)
    used = planner.live_battery(p, st)
    assert abs(p[P.BAT_CHARGE_KW] - 2.4) < 1e-9 and abs(p[P.BAT_DISCHARGE_KW] - 2.4) < 1e-9
    assert used[P.BAT_DISCHARGE_KW] == "input_number.max_discharge" and p["_live_discharge_kw"] is None
    base = planner.run(raw, o)["battery"]
    soc = np.array(base["soc"])
    assert soc[0] - soc[1] > 0.05, base["code"][:20]                    # without a live limit slot 0 discharges
    assert base["live_charge_kw"] is None and base["live_discharge_kw"] is None
    lo = dict(o, **{P.BAT_LIVE_CHARGE_POWER_ENTITY: "number.power", P.BAT_LIVE_CHARGE_POWER_ATTR: "max_charge_power",
                    P.BAT_LIVE_DISCHARGE_POWER_ENTITY: "number.power", P.BAT_LIVE_DISCHARGE_POWER_ATTR: "max_discharge_power"})
    p = P.normalise(lo)
    used = planner.live_battery(p, st)
    assert p["_live_discharge_kw"] == 0.0 and abs(p["_live_charge_kw"] - 2.4) < 1e-9   # min(planning limit, live value)
    assert used["live_discharge_kw"] == "number.power.max_discharge_power"
    b = planner.run(raw, lo)["battery"]
    soc = np.array(b["soc"])
    assert soc[1] >= soc[0] - 1e-9 and b["code"].split("|")[1][0] not in "DX"   # live 0 W discharge in the current quarter
    assert soc[1] - soc[2] > 0.05                                      # the next quarter discharges again (planning limit)
    d = np.diff(soc) / 0.25
    assert d.max() <= 2.4 * 0.922 * 1.005 + 0.004 and -d.min() <= 2.4 / 0.922 * 1.005 + 0.004
    assert b["live_discharge_kw"] == 0.0 and b["discharge_kw"] == 2.4
    # live entity unavailable -> no first-quarter limit (backwards compatible)
    st["number.power"] = dict(s="unavailable", a=dict(unit_of_measurement="W"))
    p = P.normalise(lo)
    planner.live_battery(p, st)
    assert p["_live_charge_kw"] is None and p["_live_discharge_kw"] is None


def test_empty_battery_plans_solar_charge_and_evening_discharge():
    """battery at its minimum with a live discharge limit of 0 W: charge from solar at midday, discharge in the evening"""
    tz = ZoneInfo(TZ)
    now = dt.datetime(2026, 11, 3, 0, 7, tzinfo=tz).timestamp()
    raw = synthetic_raw(now)
    st = raw["states"]
    st["sensor.battery_energy"] = dict(s="2", a=dict(unit_of_measurement="%"))
    st["number.power"] = dict(s="0", a=dict(unit_of_measurement="W", max_charge_power=2500, max_discharge_power=0))
    o = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CAPACITY: 7.1, P.BAT_MIN_SOC: 2.0, P.BAT_CHARGE_KW: 2.4, P.BAT_DISCHARGE_KW: 2.4,
                         P.BAT_LIVE_CHARGE_POWER_ENTITY: "number.power", P.BAT_LIVE_CHARGE_POWER_ATTR: "max_charge_power",
                         P.BAT_LIVE_DISCHARGE_POWER_ENTITY: "number.power", P.BAT_LIVE_DISCHARGE_POWER_ATTR: "max_discharge_power"})
    b = planner.run(raw, o)["battery"]
    code = b["code"].split("|")[1]
    hour = lambda i: dt.datetime.fromtimestamp(planner.I.q0(now) + i * 900, tz).hour
    assert any(c == "C" and 9 <= hour(i) < 16 for i, c in enumerate(code)), code
    assert any(c in "DX" and 17 <= hour(i) < 23 for i, c in enumerate(code)), code
    d = np.diff(np.array(b["soc"])) / 0.25
    assert d.max() <= 2.4 * 0.922 + 1e-6 and -d.min() <= 2.4 / 0.922 + 1e-6


def test_heat_spike_in_history_is_ignored():
    """an invalid 6553 kW reading (ebusd 0xFFFF/10) and a broken room sample must not corrupt the state estimate"""
    base = planner.run(synthetic_raw(), dict(OPTIONS))
    raw = synthetic_raw()
    rows = raw["stats_5min"]["sensor.heat_pump_heat_power"]
    for r in rows[-60:-58]:
        r["mean"] = r["max"] = 6553.0
    raw["stats_5min"]["sensor.room_temperature"][-100]["mean"] = 85.0
    raw["stats_5min"]["sensor.outdoor_temperature"][-100]["mean"] = -273.0
    res = planner.run(raw, dict(OPTIONS))
    x = res["state_estimate"]
    assert res["history_dropped"] == {"room": 1, "outdoor": 1, "heat": 2}, res["history_dropped"]
    assert max(abs(a - b) for a, b in zip(x, base["state_estimate"])) < 0.2, (x, base["state_estimate"])
    assert abs(x[2]) < 3 and -3 <= x[1] - x[0] <= 8
    assert res["state_reset"] is None and res["schedule"] == base["schedule"]


def test_implausible_state_is_reset():
    p = P.normalise(dict(OPTIONS))
    m = planner.Model(p)
    n = 4 * 48
    U = planner.Model.U(np.full(n, 6.0), np.zeros(n), np.zeros(n), np.full(n, 0.6))
    Tr = np.full(n, 21.0)
    x0, why = planner.state_estimate(m, U, Tr, 21.0)
    assert why is None and abs(x0[0] - 21.0) < 0.5
    U[-30:-25, 3] = 6553.0                       # a spike that reaches the filter anyway
    x0, why = planner.state_estimate(m, U, Tr, 21.0)
    assert why is not None
    assert abs(x0[2]) <= 3 and -3 <= x0[1] - x0[0] <= 8 and abs(x0[0] - 21.0) <= 0.5, x0


def test_running_block_not_forced_beyond_min_block():
    raw = synthetic_raw()
    now = raw["now"]
    t0 = now // 900 * 900
    L = P.normalise(dict(OPTIONS))[P.MIN_BLOCK_HOURS]
    # started 4 h ago, planned until 4 h from now: the minimum length is reached, nothing is forced any more
    force, r0 = planner.forced_slots((t0 - 16 * 900, t0 + 16 * 900), t0, 40, L)
    assert not force.any() and r0 == 16
    # started 30 min ago: forced until start + minimum block length only, not until its planned end
    force, r0 = planner.forced_slots((t0 - 2 * 900, t0 + 30 * 900), t0, 40, L)
    assert r0 == 2 and force.sum() == int(round(L / 0.25)) - 2 and force[0]
    # a short planned block is never forced beyond its planned end
    force, _ = planner.forced_slots((t0 - 900, t0 + 2 * 900), t0, 40, L)
    assert force.sum() == 2
    # end to end: a long-running block in a warm house is not kept on until its old end
    for r in raw["stats_5min"]["sensor.room_temperature"]:
        r["mean"] = r["max"] = 21.9
    raw["states"]["sensor.room_temperature"]["s"] = "21.9"
    start, end = t0 - 16 * 900, t0 + 24 * 900
    res = planner.run(raw, dict(OPTIONS), previous={"_heat_blocks": [[start, end]]})
    first = res["blocks"][0] if res["blocks"] else None
    assert first is None or dt.datetime.fromisoformat(first[0]).timestamp() + first[1] * 3600 < end, res["blocks"]



def _leg_options(**extra):
    return dict(OPTIONS, **{P.DHW_MODE: "plan", P.LEGIONELLA_MODE: "plan", P.LEGIONELLA_LAST_ENTITY: "input_datetime.legionella_last"}, **extra)


def _with_last(raw, last_ts):
    tz = ZoneInfo(TZ)
    raw["states"]["input_datetime.legionella_last"] = dict(
        s=dt.datetime.fromtimestamp(last_ts, tz).strftime("%Y-%m-%d %H:%M:%S"), a={}, lc=raw["now"])
    return raw


def test_legionella_planned_before_deadline():
    raw = synthetic_raw()
    now = raw["now"]
    raw = _with_last(raw, now - 6.5 * 86400)          # deadline in 12 h
    r = planner.run(raw, _leg_options(**{P.DHW_SIZING: "fixed"}), lang="en")
    hw = r["hot_water"]
    leg = hw["legionella"]
    assert leg["mode"] == "plan" and not leg["overdue"] and leg["source"] == "entity"
    assert leg["planned_start"] is not None, leg
    s = dt.datetime.fromisoformat(leg["planned_start"]).timestamp()
    e = dt.datetime.fromisoformat(leg["planned_end"]).timestamp()
    assert now - 900 <= s and e <= now + 12 * 3600 + 1
    assert abs((e - s) / 3600 - P.NUMBERS[P.LEGIONELLA_CHARGE_HOURS][0]) < 1e-6
    lb = [b for b in hw["blocks"] if b["kind"] == "legionella"]
    assert len(lb) == 1 and lb[0]["setpoint"] == P.NUMBERS[P.LEGIONELLA_SETPOINT][0]
    # the legionella charge replaces the normal charge of its day: one charge per calendar day
    days = [dt.datetime.fromisoformat(b["start"]).date() for b in hw["blocks"]]
    assert len(days) == len(set(days)), hw["blocks"]
    # the planned heat pump load includes the larger legionella charge
    assert r["hot_water"]["kwh"] > 0


def test_legionella_not_planned_early_and_mode_entity_unchanged():
    raw = _with_last(synthetic_raw(), synthetic_raw()["now"] - 2 * 86400)
    r = planner.run(raw, _leg_options(), lang="en")
    leg = r["hot_water"]["legionella"]
    assert leg["planned_start"] is None and not leg["overdue"]
    assert all(b["kind"] == "normal" for b in r["hot_water"]["blocks"])
    # default mode (entity): identical blocks as before, no legionella planning
    r0 = planner.run(synthetic_raw(), dict(OPTIONS, **{P.DHW_MODE: "plan"}), lang="en")
    assert r0["hot_water"]["legionella"] == {"mode": "entity"}
    assert [b["start"] for b in r0["hot_water"]["blocks"]] == [b["start"] for b in r["hot_water"]["blocks"]]


def test_legionella_overdue_without_information_is_planned_within_a_day():
    raw = synthetic_raw()
    o = _leg_options()
    o.pop(P.LEGIONELLA_LAST_ENTITY)
    r = planner.run(raw, o, lang="nl")
    leg = r["hot_water"]["legionella"]
    assert leg["overdue"] and leg["last"] is None
    s = dt.datetime.fromisoformat(leg["planned_start"]).timestamp()
    assert s <= raw["now"] + 86400
    assert "legionella 61 °C" in r["hot_water"]["summary"]


def test_legionella_last_from_long_term_statistics():
    """no entity: the hourly tank maxima (restart-proof) give the last legionella temperature"""
    raw = synthetic_raw()
    now = raw["now"]
    th = np.arange((now - 9 * 86400) // 3600 * 3600, now, 3600)
    mx = np.where(np.abs(th - (now - 3 * 86400)) < 1800, 64.0, 50.0)
    raw["stats_tank_hour"] = {"sensor.tank_temperature": [dict(start=float(x) * 1000, max=float(v)) for x, v in zip(th, mx)]}
    o = _leg_options()
    o.pop(P.LEGIONELLA_LAST_ENTITY)
    r = planner.run(raw, o, lang="en")
    leg = r["hot_water"]["legionella"]
    assert leg["source"] == "statistics" and not leg["overdue"] and leg["planned_start"] is None
    last = dt.datetime.fromisoformat(leg["last"]).timestamp()
    assert abs(last - (now - 3 * 86400)) <= 2 * 3600


def test_running_legionella_charge_is_kept():
    raw = synthetic_raw()
    now = raw["now"]
    raw = _with_last(raw, now - 8 * 86400)
    prev = {"_dhw_blocks": [[now - 1800, now + 3600, "legionella"]]}
    r = planner.run(raw, _leg_options(), lang="en", previous=prev)
    hw = r["hot_water"]
    run_b = [b for b in hw["blocks"] if b.get("running")]
    assert len(run_b) == 1 and run_b[0]["kind"] == "legionella" and run_b[0]["setpoint"] == 61.0
    assert hw["legionella"]["running"]
    assert sum(1 for b in hw["blocks"] if b["kind"] == "legionella") == 1


def test_hot_charges_by_price_ratio():
    raw = synthetic_raw()
    r_off = planner.run(raw, dict(OPTIONS, **{P.DHW_MODE: "plan"}), lang="en")
    assert all(b["kind"] == "normal" for b in r_off["hot_water"]["blocks"])
    r_on = planner.run(synthetic_raw(), dict(OPTIONS, **{P.DHW_MODE: "plan", P.DHW_HOT_PRICE_RATIO: 1.0}), lang="en")
    hot = [b for b in r_on["hot_water"]["blocks"] if b["kind"] == "hot"]
    assert hot and all(b["setpoint"] == P.NUMBERS[P.DHW_HOT_TARGET][0] for b in hot)
    assert r_on["hot_water"]["kwh"] > r_off["hot_water"]["kwh"]


def test_legionella_interval_ten_days():
    """interval 10 d / earliest 5 d: nothing at 7 days, planned before the deadline at 9.6 days"""
    o = _leg_options(**{P.LEGIONELLA_INTERVAL: 10, P.LEGIONELLA_EARLIEST: 5})
    raw = synthetic_raw()
    now = raw["now"]
    r = planner.run(_with_last(raw, now - 7 * 86400), o, lang="en")
    leg = r["hot_water"]["legionella"]
    assert leg["planned_start"] is None and not leg["overdue"]
    assert abs(dt.datetime.fromisoformat(leg["due"]).timestamp() - (now + 3 * 86400)) < 120
    raw = synthetic_raw()
    r = planner.run(_with_last(raw, now - 9.6 * 86400), o, lang="en")
    leg = r["hot_water"]["legionella"]
    e = dt.datetime.fromisoformat(leg["planned_end"]).timestamp()
    assert leg["planned_start"] is not None and e <= now + 0.4 * 86400 + 1


def test_dhw_charge_model():
    """charge time / energy from the tank temperature, the target and the outdoor temperature (model sizing)"""
    p = P.normalise({})
    r = dhw_charge(p, 36.5, 61.0, [3.0])
    assert r["reached"] and 1.75 < r["hours"] < 2.1, r                  # measured: 36.5 -> 53.5 in 1.3 h at 3 degC, slower above
    assert abs(r["heat_kwh"] - (61 - 36.5) * p[P.DHW_TANK_CAPACITY]) < 0.02
    assert 2.8 < r["el_kwh"] < 4.0                                        # COP ~1.5 on average
    assert len(r["el"]) == len(r["heat"]) == r["slots"]
    assert r["slots"] == math.ceil(r["hours"] * (1 + p[P.DHW_CHARGE_MARGIN] / 100) / 0.25 - 1e-6)
    r50 = dhw_charge(p, 36.5, 50.0, [9.0])
    assert 0.8 < r50["hours"] < 1.1 and r50["slots"] in (4, 5)           # measured 36.5 -> 51.5 in 0.98 h at 9 degC
    # colder outside / hotter target / warmer start
    assert dhw_charge(p, 40, 50, [-5])["hours"] > dhw_charge(p, 40, 50, [10])["hours"]
    assert dhw_charge(p, 40, 61, [5])["hours"] > dhw_charge(p, 40, 50, [5])["hours"]
    assert dhw_charge(p, 45, 50, [5])["hours"] < dhw_charge(p, 35, 50, [5])["hours"]
    # COP falls with the tank temperature: more electricity per K near 61 than near 45
    lo, hi = dhw_charge(p, 40, 45, [5]), dhw_charge(p, 56, 61, [5], startup=False)
    assert hi["el_kwh"] > lo["el_kwh"] * 1.1
    # already at the target: one slot, no energy; unreachable: capped at the maximum
    z = dhw_charge(p, 52, 50, [5])
    assert z["hours"] == 0 and z["slots"] == 1 and z["el_kwh"] == 0
    cap = dhw_charge(P.normalise({P.DHW_MAX_CHARGE_HOURS: 1.0}), 20, 61, [-10])
    assert not cap["reached"] and cap["slots"] == 4
    # start temperature of a later charge
    assert dhw_start_temp(p, None, 1) == p[P.DHW_START_TEMP]
    assert 49 < dhw_start_temp(p, 50, 2) < 50
    assert dhw_start_temp(p, 50, 12) == p[P.DHW_START_TEMP]
    assert dhw_start_temp(p, 30, 12) == p[P.DHW_LOW] - p[P.DHW_HYST]   # the heat pump keeps low - hysteresis itself


def _blocks_h(r, kind):
    return [(dt.datetime.fromisoformat(b["end"]) - dt.datetime.fromisoformat(b["start"])).total_seconds() / 3600
            for b in r["hot_water"]["blocks"] if b["kind"] == kind and not b.get("running")]


def test_planned_charges_sized_from_tank_temperature():
    raw = _with_last(synthetic_raw(), synthetic_raw()["now"] - 6.5 * 86400)
    rm = planner.run(raw, _leg_options(), lang="en")
    raw = _with_last(synthetic_raw(), synthetic_raw()["now"] - 6.5 * 86400)
    rf = planner.run(raw, _leg_options(**{P.DHW_SIZING: "fixed"}), lang="en")
    # fixed sizing: the configured durations
    assert set(_blocks_h(rf, "normal")) == {P.NUMBERS[P.DHW_CHARGE_HOURS][0]}
    assert _blocks_h(rf, "legionella") == [P.NUMBERS[P.LEGIONELLA_CHARGE_HOURS][0]]
    # model sizing: every block length = simulated charge from its estimated start temperature
    p = P.normalise(_leg_options())
    for b in rm["hot_water"]["blocks"]:
        target = p[P.LEGIONELLA_SETPOINT] if b["kind"] == "legionella" else p[P.DHW_TARGET]
        h = (dt.datetime.fromisoformat(b["end"]) - dt.datetime.fromisoformat(b["start"])).total_seconds() / 3600
        lo = dhw_charge(p, b["start_temp"], target, [15.0])["slots"] * 0.25
        hi = dhw_charge(p, b["start_temp"], target, [0.0])["slots"] * 0.25
        assert lo - 1e-9 <= h <= hi + 1e-9, (b, lo, hi)
        assert abs(b["heat_kwh"] - max(0.0, target - b["start_temp"]) * p[P.DHW_TANK_CAPACITY]) < 0.05
        assert b["kwh"] > 0 and b["heat_kwh"] / b["kwh"] < 3.0
    # a legionella charge (to 61 degC) takes longer than a normal one (to 50 degC)
    assert min(_blocks_h(rm, "legionella")) > max(_blocks_h(rm, "normal"))
    # a colder tank now makes the legionella charge (within the next hours) longer
    raw = _with_last(synthetic_raw(), synthetic_raw()["now"] - 6.5 * 86400)
    raw["states"]["sensor.tank_temperature"]["s"] = "36"
    rc = planner.run(raw, _leg_options(), lang="en")
    leg_m = [b for b in rm["hot_water"]["blocks"] if b["kind"] == "legionella"][0]
    leg_c = [b for b in rc["hot_water"]["blocks"] if b["kind"] == "legionella"][0]
    if leg_m["start_temp"] > leg_c["start_temp"] + 1:
        assert _blocks_h(rc, "legionella")[0] >= _blocks_h(rm, "legionella")[0]
        assert leg_c["kwh"] > leg_m["kwh"]


def test_running_charge_extended_from_tank_temperature():
    raw = synthetic_raw()
    now = raw["now"]
    t0 = now // 900 * 900
    prev = {"_dhw_blocks": [[t0 - 1800, t0 + 900, "normal"]]}
    raw["states"]["sensor.tank_temperature"]["s"] = "38"          # far from 50: needs ~0.8 h more
    r = planner.run(raw, dict(OPTIONS, **{P.DHW_MODE: "plan"}), lang="en", previous=prev)
    run_b = [b for b in r["hot_water"]["blocks"] if b.get("running")][0]
    end = dt.datetime.fromisoformat(run_b["end"]).timestamp()
    assert end >= t0 + 2 * 900 and end <= t0 - 1800 + P.NUMBERS[P.DHW_MAX_CHARGE_HOURS][0] * 3600
    # almost at the target: the planned end is kept (never shortened)
    raw = synthetic_raw()
    raw["states"]["sensor.tank_temperature"]["s"] = "49.8"
    r = planner.run(raw, dict(OPTIONS, **{P.DHW_MODE: "plan"}), lang="en", previous=prev)
    run_b = [b for b in r["hot_water"]["blocks"] if b.get("running")][0]
    assert dt.datetime.fromisoformat(run_b["end"]).timestamp() == t0 + 900
    # fixed sizing: unchanged
    raw = synthetic_raw()
    raw["states"]["sensor.tank_temperature"]["s"] = "38"
    r = planner.run(raw, dict(OPTIONS, **{P.DHW_MODE: "plan", P.DHW_SIZING: "fixed"}), lang="en", previous=prev)
    run_b = [b for b in r["hot_water"]["blocks"] if b.get("running")][0]
    assert dt.datetime.fromisoformat(run_b["end"]).timestamp() == t0 + 900


def test_planned_heat_uses_charge_cop():
    """the published hot-water heat follows the charge model (heat/electric = charge COP), not the fixed hot-water COP"""
    r = planner.run(synthetic_raw(), dict(OPTIONS, **{P.DHW_MODE: "plan"}), lang="en")
    el = sum(r["dhw_kw"]) + sum(r["dhw_kw_tail"])
    heat = sum(r["dhw_heat_kw"]) + sum(r["dhw_heat_kw_tail"])
    assert el > 0 and 1.0 < heat / el < 3.0


def test_no_charge_planned_that_the_heat_pump_would_not_start():
    """the heat pump starts a charge only below setpoint - hysteresis: a warm tank (57 degC, legionella 61 - 4) gets no
    legionella charge in the next hours (even when that is the cheapest time) but a later one within the overdue window"""
    def warm(tank, last_days):
        raw = _with_last(synthetic_raw(), synthetic_raw()["now"] - last_days * 86400)
        now = raw["now"]
        raw["states"]["sensor.tank_temperature"]["s"] = str(tank)
        raw["stats_5min"]["sensor.tank_temperature"] = [dict(r, mean=tank, max=tank) for r in raw["stats_5min"]["sensor.tank_temperature"]]
        for x in raw["prices"]:                                  # cheapest right now
            if now - 900 <= x["start"] < now + 3 * 3600:
                x["price"] = 0.01
        return raw, now
    raw, now = warm(57, 8)                                         # overdue
    r = planner.run(raw, _leg_options(), lang="en")
    leg = r["hot_water"]["legionella"]
    assert leg["overdue"] and leg["planned_start"] is not None, leg
    s = dt.datetime.fromisoformat(leg["planned_start"]).timestamp()
    assert now + P.DHW_KNOWN_HOURS * 3600 - 900 < s <= now + 86400, leg
    lb = [b for b in r["hot_water"]["blocks"] if b["kind"] == "legionella"][0]
    assert lb["start_temp"] < 61 - 4
    # normal charges: none that would not start either (today counts as done: tank above 50 - 4)
    assert all(dt.datetime.fromisoformat(b["start"]).timestamp() >= now + P.DHW_KNOWN_HOURS * 3600 - 900
               for b in r["hot_water"]["blocks"]), r["hot_water"]["blocks"]
    # a cooler tank (below 61 - 4) may be charged now, at the cheap price
    raw, now = warm(55, 8)
    r = planner.run(raw, _leg_options(), lang="en")
    s = dt.datetime.fromisoformat(r["hot_water"]["legionella"]["planned_start"]).timestamp()
    assert s < now + 3 * 3600
    # deadline within the next hours and the tank too warm: nothing planned, the note says why
    raw, now = warm(57, 7 - 2 / 24)
    r = planner.run(raw, _leg_options(), lang="en")
    leg = r["hot_water"]["legionella"]
    assert not leg["overdue"] and leg["planned_start"] is None and "too warm" in (leg["note"] or ""), leg
    assert all(b["kind"] != "legionella" for b in r["hot_water"]["blocks"])


# ---------------------------------------------------------------------------------- hot water pause and start check
SP_E, PAUSE_E = "number.tank_setpoint", "input_datetime.dhw_pause"


def _dhw_raw(sp=39.0, sp_lc_ago=7200.0, pause=None, tank=40.0, last_days=3.0):
    raw = _with_last(synthetic_raw(), synthetic_raw()["now"] - last_days * 86400)
    now = raw["now"]
    tz = ZoneInfo(TZ)
    st = raw["states"]
    st["sensor.tank_temperature"]["s"] = str(tank)
    raw["stats_5min"]["sensor.tank_temperature"] = [dict(r, mean=tank, max=tank) for r in raw["stats_5min"]["sensor.tank_temperature"]]
    st[SP_E] = dict(s=str(sp), a={"unit_of_measurement": "°C"}, lc=now - sp_lc_ago)
    if pause is not None:
        st[PAUSE_E] = dict(s=dt.datetime.fromtimestamp(pause, tz).strftime("%Y-%m-%d %H:%M:%S"), a={}, lc=now - 3600)
    for x in raw["prices"]:                                  # cheapest right now
        if now - 900 <= x["start"] < now + 2 * 3600:
            x["price"] = 0.01
    return raw, now


def _check_opts(**extra):
    return _leg_options(**dict({P.DHW_SETPOINT_ENTITY: SP_E, P.DHW_PAUSE_ENTITY: PAUSE_E}, **extra))


def _starts(r):
    return [dt.datetime.fromisoformat(b["start"]).timestamp() for b in r["hot_water"]["blocks"]]


def test_dhw_pause_plans_charges_after_the_pause():
    """while the execution is paused no charge starts before the pause end (legionella overdue: first day after it);
    a past, unknown or missing pause changes nothing"""
    raw, now = _dhw_raw(last_days=12)
    pause = (now // 3600 + 6) * 3600
    raw["states"][PAUSE_E] = dict(s=dt.datetime.fromtimestamp(pause, ZoneInfo(TZ)).strftime("%Y-%m-%d %H:%M:%S"), a={}, lc=now)
    r = planner.run(raw, _check_opts(), lang="en")
    hw = r["hot_water"]
    assert hw["paused_until"] and _starts(r) and min(_starts(r)) >= pause, hw["blocks"]
    leg = hw["legionella"]
    assert leg["overdue"] and pause <= dt.datetime.fromisoformat(leg["planned_start"]).timestamp() <= pause + 86400
    assert sum(r["dhw_kw"][:int((pause - now) // 900)]) == 0
    base = planner.run(_dhw_raw(last_days=12)[0], _leg_options(), lang="en")
    assert min(_starts(base)) < pause                                 # without the pause the cheap slot now is used
    for val in ("2026-11-01 00:00:00", "unavailable", None):
        raw2, _ = _dhw_raw(last_days=12)
        if val is not None:
            raw2["states"][PAUSE_E] = dict(s=val, a={}, lc=now)
        r2 = planner.run(raw2, _check_opts(), lang="en")
        assert r2["hot_water"]["blocks"] == base["hot_water"]["blocks"] and r2["heat_kw"] == base["heat_kw"], val
    # the heat pump's own charge (tank below low - hysteresis) is still expected while paused
    raw, now = _dhw_raw(tank=34.0, pause=pause)
    r = planner.run(raw, _check_opts(), lang="en")
    assert r["dhw_kw"][0] > 0 and min(_starts(r)) >= pause


def test_started_charge_needs_evidence():
    """a charge of the previous plan whose start passed only runs (and is extended) with a raised setpoint, within the
    grace time, or once confirmed; without evidence it is planned again; no setpoint entity = as before"""
    t0 = synthetic_raw()["now"] // 900 * 900
    def run(age_min, sp, confirmed=False, opts=None, sp_state=None):
        raw, now = _dhw_raw(sp=sp)
        if sp_state is not None:
            raw["states"][SP_E]["s"] = sp_state
        a = now - age_min * 60
        prev = {"_dhw_blocks": [[a, t0 + 1800, "normal", confirmed, None]]}
        r = planner.run(raw, opts or _check_opts(), lang="en", previous=prev)
        return r, a
    r, a = run(40, 39.0)
    assert r["hot_water"]["start_check"]["state"] == "not_started"
    assert not any(b.get("running") for b in r["hot_water"]["blocks"]) and min(_starts(r)) >= t0
    r, a = run(40, 50.0)
    rb = [b for b in r["hot_water"]["blocks"] if b.get("running")]
    assert r["hot_water"]["start_check"]["state"] == "confirmed" and rb and rb[0]["confirmed"]
    assert r["_dhw_blocks"][0][3] is True
    r, a = run(10, 39.0)                                          # within the grace time
    assert r["hot_water"]["start_check"]["state"] == "waiting" and any(b.get("running") for b in r["hot_water"]["blocks"])
    r, a = run(40, 39.0, confirmed=True)                          # confirmed earlier: kept
    assert r["hot_water"]["start_check"]["state"] == "confirmed"
    r, a = run(40, 39.0, sp_state="unavailable")                  # no evidence available: as before
    assert r["hot_water"]["start_check"]["state"] == "unchecked" and any(b.get("running") for b in r["hot_water"]["blocks"])
    r_new, _ = run(40, 39.0, opts=_leg_options())                 # options not set: identical to before
    raw, now = _dhw_raw()
    prev_old = {"_dhw_blocks": [[now - 2400, t0 + 1800, "normal"]]}
    r_old = planner.run(raw, _leg_options(), lang="en", previous=prev_old)
    assert r_new["hot_water"]["blocks"] == r_old["hot_water"]["blocks"] and r_new["heat_kw"] == r_old["heat_kw"]
    # a paused execution: runs only while the setpoint is raised and the tank below it
    raw, now = _dhw_raw(sp=39.0, pause=t0 + 6 * 3600)
    r = planner.run(raw, _check_opts(), lang="en", previous={"_dhw_blocks": [[now - 600, t0 + 1800, "legionella", False, None]]})
    assert r["hot_water"]["start_check"]["state"] == "paused" and not any(b.get("running") for b in r["hot_water"]["blocks"])


def test_not_executed_charge_gets_no_new_grace():
    """a charge that was not executed and is planned again right away keeps its due time: no running flip-flop"""
    def force_now(raw):
        for x in raw["prices"]:                                  # only the current hour is cheap, no sun
            x["price"] = 0.01 if raw["now"] - 900 <= x["start"] < raw["now"] + 3600 else 0.6
        for e in ("sensor.pv_forecast_today", "sensor.pv_forecast_tomorrow"):
            for d in raw["states"][e]["a"]["detailedForecast"]:
                d["pv_estimate"] = 0.0
        return raw
    raw, now = _dhw_raw(sp=39.0)
    prev = {"_dhw_blocks": [[now - 2400, now + 1800, "normal", False, None]]}
    r1 = planner.run(force_now(raw), _check_opts(), lang="en", previous=prev)
    assert r1["hot_water"]["start_check"]["state"] == "not_started"
    first = r1["_dhw_blocks"][0]
    assert first[0] <= now and first[4] == now - 2400               # planned again now, due time carried
    raw2, _ = _dhw_raw(sp=39.0)
    raw2["now"] = now + 900 - 60
    r2 = planner.run(force_now(raw2), _check_opts(), lang="en", previous=r1)
    assert r2["hot_water"]["start_check"]["state"] == "not_started"
    assert not any(b.get("running") for b in r2["hot_water"]["blocks"])


def test_running_charge_restored_after_restart():
    """no previous plan: a raised setpoint with the tank below it is the running charge (legionella by its setpoint)"""
    raw, now = _dhw_raw(sp=50.0, sp_lc_ago=1200, tank=44.0)
    r = planner.run(raw, _check_opts(), lang="en")
    rb = [b for b in r["hot_water"]["blocks"] if b.get("running")]
    assert r["hot_water"]["start_check"]["state"] == "restored" and rb and rb[0]["kind"] == "normal"
    assert dt.datetime.fromisoformat(rb[0]["end"]).timestamp() > now
    raw, now = _dhw_raw(sp=61.0, sp_lc_ago=1200, tank=50.0)
    r = planner.run(raw, _check_opts(), lang="en")
    rb = [b for b in r["hot_water"]["blocks"] if b.get("running")]
    assert rb and rb[0]["kind"] == "legionella" and rb[0]["setpoint"] == 61.0 and r["hot_water"]["legionella"]["running"]
    for sp, ago, tank in ((39.0, 1200, 40.0), (50.0, 5 * 3600, 44.0), (50.0, 1200, 50.0)):
        raw, now = _dhw_raw(sp=sp, sp_lc_ago=ago, tank=tank)
        r = planner.run(raw, _check_opts(), lang="en")
        assert r["hot_water"]["start_check"]["state"] is None, (sp, ago, tank)


# ------------------------------------------------------------------ restart: running blocks from the plan log (0.3.12)
HA_E = "sensor.heating_active"


def _log_folder(tmp, lines, day=None, raw_tail=b""):
    """plan log folder with one gzip member per line like plan_log.write (lines: dicts or raw strings)"""
    import gzip
    import json
    import tempfile
    folder = tempfile.mkdtemp(dir=tmp)
    day = day or dt.date(2026, 11, 3)
    path = os.path.join(folder, f"plans-{day.isoformat()}.jsonl.gz")
    with open(path, "wb") as f:
        for x in lines:
            f.write(gzip.compress(((x if isinstance(x, str) else json.dumps(x)) + "\n").encode()))
        f.write(raw_tail)
    return folder


def _logged(created: dt.datetime, heat=None, dhw=None, **extra):
    return dict(created=created.isoformat(timespec="seconds"), _heat_blocks=heat if heat is not None else [[1.0, 2.0]],
                _dhw_blocks=dhw if dhw is not None else [], state_estimate=[25.0, 30.0, 2.0], battery={"soc": [9.9]}, **extra)


def test_plan_log_restore_reader(tmp_path=None):
    import gzip
    import tempfile
    from heat_planner import plan_log as L
    tz = ZoneInfo(TZ)
    now = dt.datetime(2026, 11, 3, 14, 7, tzinfo=tz)
    tmp = str(tmp_path or tempfile.mkdtemp())
    assert L.read_recent(os.path.join(tmp, "missing"), now) is None                 # no plan directory
    assert L.read_recent(_log_folder(tmp, []), now) is None                          # empty file
    empty = _log_folder(tmp, [])
    os.remove(os.path.join(empty, "plans-2026-11-03.jsonl.gz"))
    assert L.read_recent(empty, now) is None                                         # directory without files
    recent = now - dt.timedelta(minutes=7)
    good = _logged(recent, heat=[[10.0, 20.0]], dhw=[[30.0, 40.0, "normal", True, None]])
    r = L.read_recent(_log_folder(tmp, [_logged(now - dt.timedelta(minutes=22)), good]), now)
    assert r == {"_heat_blocks": [[10.0, 20.0]], "_dhw_blocks": [[30.0, 40.0, "normal", True, None]],
                 "created": good["created"], "_restored": True}                     # the last line, block lists only
    assert L.read_recent(_log_folder(tmp, [good, "{not json"]), now) is None         # corrupt last line
    assert L.read_recent(_log_folder(tmp, [good], raw_tail=b"\x00garbage"), now) is None
    trunc = gzip.compress(b'{"created": "x"}\n')[:-6]                               # interrupted last write
    assert L.read_recent(_log_folder(tmp, [good], raw_tail=trunc), now) is None
    folder = _log_folder(tmp, [good])                                                # not gzip at all
    with open(os.path.join(folder, "plans-2026-11-03.jsonl.gz"), "wb") as f:
        f.write(b"plain text\n")
    assert L.read_recent(folder, now) is None
    for bad in ({k: v for k, v in good.items() if k != "_heat_blocks"}, {k: v for k, v in good.items() if k != "created"},
                dict(good, created="yesterday"), dict(good, created=recent.replace(tzinfo=None).isoformat()),
                dict(good, _heat_blocks=[["a", 2]]), dict(good, _dhw_blocks=None), [1, 2],
                dict(good, _heat_blocks=[[float("-inf"), 20.0]]), dict(good, _dhw_blocks=[[float("nan"), 40.0]])):
        assert L.read_recent(_log_folder(tmp, [good, bad]), now) is None, bad
    # optional hot-water fields with wrong types are normalised (never break dhw_running)
    r = L.read_recent(_log_folder(tmp, [dict(good, _dhw_blocks=[[30, 40, 5, "yes", "soon"], [50, 60]])]), now)
    assert r["_dhw_blocks"] == [[30.0, 40.0, None, False, None], [50.0, 60.0, None, False, None]]
    # a gzip header inside the compressed data of the last line is skipped (the trailer CRC decides)
    noisy = dict(good, pad="\x1f\x8b\x08" * 50 + "".join(chr(33 + (i * 7919) % 90) for i in range(3000)))
    assert L.read_recent(_log_folder(tmp, [good, noisy]), now)["created"] == good["created"]
    assert L.read_recent(_log_folder(tmp, [_logged(now - dt.timedelta(minutes=31))]), now) is None   # too old
    assert L.read_recent(_log_folder(tmp, [_logged(now - dt.timedelta(minutes=31))]), now, 45) is not None
    assert L.read_recent(_log_folder(tmp, [_logged(now + dt.timedelta(minutes=10))]), now) is None   # from the future
    # shortly after midnight: yesterday's file
    mid = dt.datetime(2026, 11, 4, 0, 5, tzinfo=tz)
    y = _log_folder(tmp, [_logged(mid - dt.timedelta(minutes=12))], day=dt.date(2026, 11, 3))
    assert L.read_recent(y, mid)["created"] == (mid - dt.timedelta(minutes=12)).isoformat(timespec="seconds")
    # written by plan_log.write itself (numpy values, many lines)
    folder = os.path.join(tmp, "real")
    for i in range(40):
        L.write(folder, now, dict(_logged(now - dt.timedelta(minutes=40 - i), heat=[[np.float64(i), np.int64(i + 5)]]),
                                  tr=list(np.linspace(19, 21, 400))), 14)
    r = L.read_recent(folder, now)
    assert r["_heat_blocks"] == [[39.0, 44.0]] and set(r) == {"_heat_blocks", "_dhw_blocks", "created", "_restored"}


def _restart_case(heating_state, stats_max=None):
    """synthetic run 30 min into a heating block planned for 2 more hours, previous plan restored from the log"""
    raw = synthetic_raw()
    now = raw["now"]
    t0 = now // 900 * 900
    raw["states"][HA_E] = dict(s=str(heating_state), a={}, lc=now - 1800)
    if stats_max is not None:
        raw["stats_5min"][HA_E] = [dict(start=(t0 - 900 + k * 300) * 1000.0, mean=stats_max, max=stats_max) for k in range(3)]
    start, end = t0 - 2 * 900, t0 + 8 * 900
    prev = {"_heat_blocks": [[start, end]], "_dhw_blocks": [], "created": "x", "_restored": True}
    return planner.run(raw, dict(OPTIONS, **{P.HEATING_ACTIVE_ENTITY: HA_E}), previous=prev), start, end


def test_restored_running_block_needs_heating_now():
    r, start, end = _restart_case(35.0)                                # heat pump heats: block kept
    first = r["blocks"][0]
    assert dt.datetime.fromisoformat(first[0]).timestamp() == start and r["running_block"] is not None
    assert r["restored_plan"]["heating_block"][2] == "kept" and r["restored_plan"]["signal_source"] == "state"
    off, _, _ = _restart_case(0.0)                                     # heat pump not heating: as without a previous plan
    free = planner.run(synthetic_raw(), dict(OPTIONS, **{P.HEATING_ACTIVE_ENTITY: HA_E}))
    assert off["running_block"] is None and off["restored_plan"]["heating_block"][2] == "dropped"
    assert off["schedule"] == free["schedule"] and free["restored_plan"] is None
    # live state still unknown right after the restart: newest 5-minute statistic
    r, _, _ = _restart_case("unknown", stats_max=35.0)
    assert r["running_block"] is not None and r["restored_plan"]["signal_source"] == "statistics"
    r, _, _ = _restart_case("unavailable", stats_max=0.0)
    assert r["running_block"] is None
    r, _, _ = _restart_case("unknown")                                 # no signal at all: not kept
    assert r["running_block"] is None and r["restored_plan"]["heating_signal"] is None
    r, _, _ = _restart_case(0.0, stats_max=35.0)                       # placeholder 0 / defrost: heated minutes ago
    assert r["running_block"] is not None and r["restored_plan"]["signal_source"] == "statistics"
    # without a heating_active entity: the heat output (> 0.1 kW)
    raw = synthetic_raw()
    t0 = raw["now"] // 900 * 900
    hp = "sensor.heat_pump_heat_power"
    raw["stats_5min"][hp] = [dict(r, mean=0.0, max=0.0) if r["start"] / 1000 >= t0 - 1800 else r for r in raw["stats_5min"][hp]]
    prev = {"_heat_blocks": [[t0 - 1800, t0 + 7200]], "_dhw_blocks": [], "created": "x", "_restored": True}
    assert planner.run(raw, dict(OPTIONS), previous=prev)["running_block"] is None           # state 0 kW
    raw["states"][hp]["s"] = "6.2"
    assert planner.run(raw, dict(OPTIONS), previous=prev)["running_block"] is not None
    # a sensor in W without a unit: standby watts are not heating (unit guessed like the history)
    w = synthetic_raw()
    w["stats_5min"][hp] = [dict(r, mean=r["mean"] * 500, max=r["max"] * 500) for r in w["stats_5min"][hp]]   # 4000 W runs
    w["states"][hp] = dict(s="20", a={}, lc=w["now"] - 600)
    for r in w["stats_5min"][hp]:
        if r["start"] / 1000 >= t0 - 1800:
            r["mean"] = r["max"] = 0.0
    assert planner.heating_now(w, P.normalise(dict(OPTIONS))) == (False, "state")
    w["states"][hp]["s"] = "6500"
    assert planner.heating_now(w, P.normalise(dict(OPTIONS))) == (True, "state")
    # a plan kept in memory (no _restored) is trusted as before
    raw["states"]["sensor.heat_pump_heat_power"]["s"] = "0"
    assert planner.run(raw, dict(OPTIONS), previous={"_heat_blocks": [[t0 - 1800, t0 + 7200]]})["running_block"] is not None


def test_restored_running_charge_needs_raised_setpoint():
    """a restored hot-water charge runs on only with a raised setpoint and the tank below it; a hot-water charge inside
    the restored heating block keeps the block although space heating is off"""
    t0 = synthetic_raw()["now"] // 900 * 900
    def run(sp, tank, heat=None):
        raw, now = _dhw_raw(sp=sp, tank=tank, sp_lc_ago=1200)
        raw["states"][HA_E] = dict(s="0", a={}, lc=now - 600)
        prev = {"_heat_blocks": heat or [], "_dhw_blocks": [[now - 1200, t0 + 1800, "normal", False, None]], "created": "x",
                "_restored": True}
        return planner.run(raw, _check_opts(**{P.HEATING_ACTIVE_ENTITY: HA_E}), lang="en", previous=prev), now
    r, now = run(50.0, 44.0)
    rb = [b for b in r["hot_water"]["blocks"] if b.get("running")]
    assert r["hot_water"]["start_check"]["state"] == "confirmed" and rb
    assert dt.datetime.fromisoformat(rb[0]["start"]).timestamp() == now - 1200      # the logged charge, from its start
    for sp, tank in ((39.0, 40.0), (50.0, 50.0)):                                    # setpoint low / tank already there
        r, _ = run(sp, tank)
        assert r["hot_water"]["start_check"]["state"] is None
        assert not any(b.get("running") for b in r["hot_water"]["blocks"]), (sp, tank)
    r, now = run(50.0, 44.0, heat=[[now - 1200 - 900, t0 + 3 * 3600]])
    assert r["running_block"] is not None and r["restored_plan"]["heating_block"][2] == "kept"
    r, now = run(39.0, 40.0, heat=[[now - 1200 - 900, t0 + 3 * 3600]])
    assert r["running_block"] is None


def _reserve_case(prices, soc0, pv=None, feed=None, prev_reason=None, **opts):
    """battery-only case as in _battery_only, followed by the battery reserve rule of planner.run (t0 = now = 0):
    returns (normal plan, plan used, reserve info)"""
    from heat_planner.engine import optimizer as O
    from heat_planner.engine.model import Model
    base = {P.PLAN_BATTERY: True, P.BAT_CAPACITY: 7.0, P.BAT_CHARGE_KW: 3.0, P.BAT_DISCHARGE_KW: 3.0, P.BAT_MIN_SOC: 2.0}
    p = P.normalise(dict(base, **opts))
    pr = np.asarray(prices, float)
    n = len(pr)
    inp = dict(To=np.full(n, 5.0), PV=np.zeros(n) if pv is None else np.asarray(pv, float), E=np.full(n, 0.5), price=pr,
               feed=pr - 0.025 if feed is None else np.asarray(feed, float), peak=np.ones(n, bool), dhw=np.ones(n, bool),
               dhw_kw=np.zeros(n), hours=np.arange(n) * 0.25)
    model, bat = Model(p), O.battery_options(p)
    o = O.plan(p, model, inp, [20.0, 20.5, 0.0], battery=bat, soc0=soc0)
    o2, info = planner.apply_reserve(p, model, inp, [20.0, 20.5, 0.0], bat, soc0, o, 0.0, 0.0, "en", prev_reason=prev_reason)
    return o, o2, info


def test_reserve_holds_without_planned_charge():
    """battery_reserve_soc (default 30 %) / battery_reserve_hours (default 36 h): no charge planned within 36 h -> the battery
    is used down to the reserve and then holds; energy above the reserve is used as before"""
    d = P.normalise({})
    assert (d[P.BAT_RESERVE], d[P.BAT_RESERVE_HOURS]) == (30.0, 36.0)
    prices = np.r_[np.full(16, 0.40), 0.30 + 0.002 * np.random.default_rng(4).standard_normal(176)]
    o0, o, info = _reserve_case(prices, 4.2)
    assert o0["soc"].min() < 0.5 and np.diff(o0["soc"]).max() < 1e-9      # normal plan: empties the battery, never charges
    assert info["applied"] and info["replanned"] and info["reason"] == "no_charge_planned" and info["floor"] == 30.0
    assert info["stop_soc"] == 30.0
    assert o["soc"].min() >= 2.1 - 1e-9                                   # holds 30 % for the whole horizon
    assert o["soc"][16] <= 2.1 + 0.15                                     # and used the energy above it in the expensive hours
    assert info["given_up"] > 0 and info["runtime_s"] is not None
    assert np.diff(o["soc"]).max() < 1e-9                                 # no charging


def test_reserve_released_by_planned_charge():
    """a charge planned within the window keeps the normal plan (the battery may go below the reserve); with a window that
    ends before the charge the reserve applies"""
    prices = np.r_[np.full(16, 0.42), np.full(24, 0.30), np.full(12, 0.10), np.full(16, 0.42), np.full(124, 0.30)]
    o0, o, info = _reserve_case(prices, 4.2)
    assert o is o0 and info["reason"] == "charge_planned" and not info["applied"] and info["charge_kwh"] >= 0.5
    assert o0["soc"][:41].min() < 1.0                                     # below the reserve before the cheap charge
    o0, o, info = _reserve_case(prices, 4.2, **{P.BAT_RESERVE_HOURS: 6})  # charge at 10 h, window 6 h
    assert info["applied"] and o["soc"].min() >= 2.1 - 1e-9


def test_reserve_below_reserve_no_discharge_no_grid_charge():
    """below the reserve: no discharging at all and no grid charging up to the reserve (the floor is the current charge)"""
    prices = np.r_[np.full(16, 0.40), 0.30 + 0.002 * np.random.default_rng(5).standard_normal(176)]
    o0, o, info = _reserve_case(prices, 1.75)                              # 25 %
    assert np.diff(o0["soc"]).min() < -0.05                                # the normal plan discharges
    assert info["applied"] and info["floor"] == 25.0 and info["replanned"]
    assert np.allclose(o["soc"], 1.75) and np.abs(o["bat"]).max() < 1e-9   # holds exactly what it has
    assert info["stop_soc"] == 25.0
    # at or below the minimum: nothing to hold, no second run
    for soc0 in (0.14, 0.1):
        o0, o, info = _reserve_case(prices, soc0)
        assert o is o0 and info["reason"] == "at_minimum" and not info["applied"] and not info["replanned"], soc0
    # a (live) minimum at or above the reserve already keeps it: applied, no second run
    o0, o, info = _reserve_case(prices, 3.0, **{P.BAT_MIN_SOC: 35.0})
    assert o is o0 and info["reason"] == "covered_by_minimum" and info["applied"] and info["stop_soc"] == 35.0
    # solar surplus below the charge threshold (low feed-in: storing it pays) is still stored and used again, never below the start
    pv = np.zeros(192)
    pv[40:44] = 0.9                                                        # ~0.4 kWh surplus at 10 h
    o0, o, info = _reserve_case(prices, 1.75, pv=pv, feed=np.full(192, 0.05))
    assert info["applied"] and 0.1 < info["charge_kwh"] < 0.5, info
    assert np.diff(o["soc"]).max() > 0.05 and o["soc"].min() >= 1.75 - 1e-9 and o["soc"][-1] <= 1.75 + 0.15


def test_reserve_release_hysteresis():
    """released by a planned charge: stays released while at least RESERVE_KEEP_RELEASED_KWH is planned, applies again below"""
    prices = np.r_[np.full(16, 0.40), 0.30 + 0.002 * np.random.default_rng(4).standard_normal(176)]
    pv = np.zeros(192)
    pv[40:44] = 0.9
    feed = np.full(192, 0.05)
    o0, o, info = _reserve_case(prices, 4.2, pv=pv, feed=feed)
    kwh = info["charge_kwh"]
    assert planner.RESERVE_KEEP_RELEASED_KWH <= kwh < planner.RESERVE_MIN_CHARGE_KWH, info
    assert info["applied"]
    o0, o, info = _reserve_case(prices, 4.2, pv=pv, feed=feed, prev_reason="charge_planned")
    assert not info["applied"] and info["reason"] == "charge_planned" and o is o0
    o0, o, info = _reserve_case(prices, 4.2, prev_reason="charge_planned")   # nothing planned: applies again
    assert info["applied"]


def test_start_outside_the_soc_range_stays_feasible():
    """a charge below the minimum (e.g. a minimum raised by a live entity) is held: no grid charging up to the minimum and
    no broken plan; a charge above the maximum may only go down. Inside the range nothing changes."""
    prices = np.r_[np.full(16, 0.40), 0.30 + 0.002 * np.random.default_rng(6).standard_normal(176)]
    o = _battery_only(prices, 1.0, **{P.BAT_MIN_SOC: 30.0, P.BAT_RESERVE: 0})
    assert np.abs(o["bat"]).max() < 1e-9 and np.allclose(o["soc"], o["soc"][0]) and np.all(o["cost"] < 1e6)
    o = _battery_only(prices, 1.8, **{P.BAT_MIN_SOC: 30.0, P.BAT_RESERVE: 0})
    assert o["bat"].max() < 1e-9                                           # was: 1.5 kW grid charge in the first quarter
    o = _battery_only(prices, 7.0, **{P.BAT_MAX_SOC: 50.0, P.BAT_RESERVE: 0})
    assert o["bat"].max() < 1e-9 and o["soc"].min() >= 0.14 - 1e-9 and o["soc"][16] < 7.0 - 1.0


def test_reserve_off_is_unchanged():
    """reserve 0 = off: the plan is exactly the normal plan (0.3.12); a raised floor equal to the minimum changes nothing"""
    from heat_planner.engine import optimizer as O
    prices = np.r_[np.full(16, 0.40), 0.30 + 0.002 * np.random.default_rng(4).standard_normal(176)]
    o0, o, info = _reserve_case(prices, 4.2, **{P.BAT_RESERVE: 0})
    assert o is o0 and info["reason"] == "off" and not info["applied"]
    p = P.normalise({P.BAT_CAPACITY: 7.0, P.BAT_MIN_SOC: 2.0, P.BAT_CHARGE_KW: 3.0, P.BAT_DISCHARGE_KW: 3.0})
    bat = O.battery_options(p)
    assert O.soc_grid(O.with_floor(bat, bat["soc_min"]))[1] == O.soc_grid(bat)[1]
    assert O.with_floor(bat, 99.0)["soc_min"] == bat["soc_max"] and O.with_floor(bat, 0.0)["soc_min"] == bat["soc_min"]
    raw = synthetic_raw()
    opts = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CAPACITY: 7.0, P.BAT_MIN_SOC: 2.0})
    r_off = planner.run(raw, dict(opts, **{P.BAT_RESERVE: 0}))
    assert r_off["battery"]["reserve_applied"] is False and r_off["battery"]["reserve"]["reason"] == "off"


def test_reserve_price_crash_uses_energy_above_reserve():
    """full battery, prices fall from 0.40 to 0.20 and stay there (no charge worth planning): everything above the reserve is
    used before/after the crash, the reserve itself is kept"""
    crash = np.r_[np.full(8, 0.40), 0.20 + 0.01 * np.random.default_rng(1).standard_normal(200)]
    o0, o, info = _reserve_case(crash, 7.0)
    assert o0["soc"][-1] < 0.5 and info["replanned"]
    assert o["soc"].min() >= 2.1 - 1e-9 and o["soc"][-1] <= 2.1 + 0.15     # used down to the reserve
    assert o["soc"][8] <= 2.1 + 0.15                                      # sold before the crash like the normal plan
    assert abs(o["soc"][8] - 2.1 - max(o0["soc"][8] - 2.1, 0)) < 0.15     # ... down to the reserve instead of the minimum
    assert info["given_up"] > 0


def test_reserve_in_planner_run():
    """planner.run: the rule is exposed in the battery attributes and the plan holds the floor"""
    tz = ZoneInfo(TZ)
    now = dt.datetime(2026, 11, 3, 17, 7, tzinfo=tz).timestamp()          # expensive evening
    raw = synthetic_raw(now)
    raw["states"]["sensor.battery_energy"] = dict(s="5.0", a=dict(unit_of_measurement="kWh"))
    opts = dict(OPTIONS, **{P.PLAN_BATTERY: True, P.BAT_CAPACITY: 7.0, P.BAT_MIN_SOC: 2.0, P.BAT_CHARGE_KW: 3.0,
                            P.BAT_DISCHARGE_KW: 3.0, P.BAT_RESERVE_HOURS: 1})
    r = planner.run(raw, opts, lang="nl")
    b = r["battery"]
    assert b["reserve_applied"] is True and b["reserve"]["reason"] == "no_charge_planned", b["reserve"]
    assert b["reserve_stop_soc"] == 30.0 and b["reserve"]["replanned"]
    assert min(b["soc"]) >= 2.1 - 1e-3 and min(b["soc"] + b["soc_tail"]) >= 2.1 - 1e-3
    assert b["reserve"]["note"].startswith("geen lading gepland binnen 1 u")
    r2 = planner.run(raw, dict(opts, **{P.BAT_RESERVE: 0}), lang="nl")
    assert min(r2["battery"]["soc"]) < 2.1                                 # without the reserve the evening empties it


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
