"""Constants for the Heat Planner integration."""
from __future__ import annotations

from .engine import params as P

DOMAIN = "heat_planner"
DEFAULT_NAME = "Heat Planner"
PLATFORMS = ["number", "sensor"]
SERVICE_REPLAN = "replan"

# options exposed as number entities; changing only these re-runs the planner without reloading the entry
LIVE_NUMBERS: list[str] = [P.MIN_TEMP, P.MAX_TEMP, P.HARD_MIN_TEMP, P.NIGHT_MIN_TEMP, P.SAFETY_MARGIN]

# ---------------------------------------------------------------------------------------------- option groups (UI)
# entity fields: key -> (selector domain(s), device_class or None, multiple, required)
ENTITY_FIELDS: dict[str, tuple[list[str], str | None, bool, bool]] = {
    P.ROOM_TEMP_ENTITY: (["sensor"], "temperature", False, True),
    P.OUTDOOR_TEMP_ENTITY: (["sensor"], "temperature", False, True),
    P.WEATHER_ENTITY: (["weather"], None, False, True),
    P.HEAT_OUTPUT_ENTITY: (["sensor"], "power", False, False),
    P.HEATING_ACTIVE_ENTITY: (["sensor", "binary_sensor"], None, False, False),
    P.SUPPLY_TEMP_ENTITY: (["number", "sensor", "input_number"], None, False, False),
    P.IMPORT_ENERGY_ENTITY: (["sensor"], "energy", False, True),
    P.EXPORT_ENERGY_ENTITY: (["sensor"], "energy", False, False),
    P.PV_ENERGY_ENTITY: (["sensor"], "energy", False, False),
    P.HP_ENERGY_ENTITY: (["sensor"], "energy", False, False),
    P.BAT_CHARGE_ENERGY_ENTITY: (["sensor"], "energy", False, False),
    P.BAT_DISCHARGE_ENERGY_ENTITY: (["sensor"], "energy", False, False),
    P.PV_POWER_ENTITY: (["sensor"], "power", False, False),
    P.PV_FORECAST_ENTITIES: (["sensor"], None, True, False),
    P.PRICE_ENTITY: (["sensor"], None, False, True),
    P.PRICE_BREAKDOWN_ENTITY: (["sensor"], None, False, False),
    P.PEAK_ENTITY: (["binary_sensor", "sensor"], None, False, False),
    P.PRICE_FORECAST_ENTITY: (["sensor"], None, False, False),
    P.NET_METERING_ENTITY: (["input_boolean", "switch", "binary_sensor"], None, False, False),
    P.EXPORT_PRICE_ENTITY: (["sensor"], None, False, False),
    P.BATTERY_SOC_ENTITY: (["sensor"], None, False, False),
    P.BAT_CAPACITY_ENTITY: (["sensor", "number", "input_number"], None, False, False),
    P.BAT_CHARGE_POWER_ENTITY: (["number", "sensor", "input_number"], None, False, False),
    P.BAT_DISCHARGE_POWER_ENTITY: (["number", "sensor", "input_number"], None, False, False),
    P.BAT_LIVE_CHARGE_POWER_ENTITY: (["number", "sensor", "input_number"], None, False, False),
    P.BAT_LIVE_DISCHARGE_POWER_ENTITY: (["number", "sensor", "input_number"], None, False, False),
    P.BAT_MIN_SOC_ENTITIES: (["number", "sensor", "input_number"], None, True, False),
    P.BAT_MAX_SOC_ENTITY: (["number", "sensor", "input_number"], None, False, False),
    P.DHW_SCHEDULE_ENTITY: (["input_text", "sensor", "text"], None, False, False),
    P.DHW_TANK_ENTITY: (["sensor"], "temperature", False, False),
    P.DHW_LOW_ENTITY: (["input_number", "number", "sensor"], None, False, False),
    P.DHW_SETPOINT_ENTITY: (["number", "input_number", "sensor"], None, False, False),
    P.DHW_PAUSE_ENTITY: (["input_datetime", "sensor"], None, False, False),
    P.LEGIONELLA_ENTITY: (["script", "switch", "input_boolean", "binary_sensor"], None, False, False),
    P.LEGIONELLA_LAST_ENTITY: (["input_datetime", "sensor"], None, False, False),
}

# number fields: key -> (unit, step)
NUMBER_UI: dict[str, tuple[str | None, float | str]] = {
    P.MIN_TEMP: ("°C", 0.1), P.MAX_TEMP: ("°C", 0.1), P.HARD_MIN_TEMP: ("°C", 0.1), P.NIGHT_MIN_TEMP: ("°C", 0.1),
    P.NIGHT_START_HOUR: ("h", 1), P.NIGHT_END_HOUR: ("h", 1), P.MIN_BLOCK_HOURS: ("h", 0.25),
    P.START_COST: (None, 0.01), P.SAFETY_MARGIN: ("K", 0.1), P.MARGIN_PENALTY: (None, "any"), P.COMFORT_PENALTY: (None, "any"), P.TAIL_HOURS: ("h", 1), P.UPDATE_MINUTES: ("min", 1), P.PLAN_LOG_DAYS: ("d", 1),
    P.HEAT_LOSS: ("W/K", "any"), P.GROUND_LOSS: ("W/K", "any"), P.GROUND_TEMP: ("°C", "any"), P.AIR_CAPACITY: ("kWh/K", "any"),
    P.MASS_CAPACITY: ("kWh/K", "any"), P.COUPLING: ("W/K", "any"), P.GAIN_FRACTION: (None, "any"), P.GAIN_FIXED: ("kWh/d", "any"),
    P.SOLAR_GAIN: (None, "any"), P.SOLAR_TO_MASS: (None, "any"),
    P.HP_MAX_HEAT: ("kW", "any"), P.HP_KNEE_TEMP: ("°C", "any"), P.HP_HEAT_SLOPE: ("kW/K", "any"), P.HP_MIN_HEAT: ("kW", "any"),
    P.COP_BASE: (None, "any"), P.COP_TEMP: ("1/K", "any"), P.COP_LOAD: ("1/kW", "any"), P.COP_MIN: (None, "any"), P.COP_MAX: (None, "any"),
    P.START_RAMP: (None, "any"), P.HP_SUPPLY_SLOPE: ("kW/K", "any"), P.HP_SUPPLY_OFFSET: ("kW", "any"),
    P.HP_SUPPLY_OUTDOOR: ("kW/K", "any"),
    P.NET_METERING_FEE: ("/kWh", "any"), P.EXPORT_FIXED_COSTS: ("/kWh", "any"), P.VAT_PERCENT: ("%", "any"), P.EXPORT_FEE: ("/kWh", "any"),
    P.PEAK_SHARE: ("%", 1),
    P.BAT_CAPACITY: ("kWh", "any"), P.BAT_CHARGE_KW: ("kW", "any"), P.BAT_DISCHARGE_KW: ("kW", "any"), P.BAT_CHARGE_EFF: (None, "any"),
    P.BAT_DISCHARGE_EFF: (None, "any"), P.BAT_WEAR: ("/kWh", "any"), P.BAT_STANDBY: ("kW", "any"), P.BAT_MIN_MARGIN: ("/kWh", "any"),
    P.BAT_BAND_LOW: ("%", 1), P.BAT_BAND_HIGH: ("%", 1), P.BAT_BAND_PENALTY: ("/h/%", "any"), P.BAT_BAND_PENALTY_MAX: ("/h", "any"),
    P.BAT_RESERVE: ("%", 1), P.BAT_RESERVE_HOURS: ("h", 1), P.BAT_MIN_SOC: ("%", 1), P.BAT_MAX_SOC: ("%", 1),
    P.DHW_POWER: ("kW", "any"), P.DHW_CHARGE_HOURS: ("h", 0.25), P.DHW_COP_REF: (None, "any"), P.DHW_COP_SLOPE: ("1/K", "any"),
    P.DHW_TARGET: ("°C", 0.5), P.DHW_LOW: ("°C", 0.5), P.DHW_HYST: ("K", 0.5), P.DHW_PER_DAY: (None, 1), P.DHW_MIN_GAP: ("h", 0.25),
    P.LEGIONELLA_HOURS: ("h", 0.25),
    P.LEGIONELLA_TEMP: ("°C", 0.5), P.LEGIONELLA_SETPOINT: ("°C", 0.5), P.LEGIONELLA_INTERVAL: ("d", 0.5),
    P.LEGIONELLA_EARLIEST: ("d", 0.5), P.LEGIONELLA_CHARGE_HOURS: ("h", 0.25), P.LEGIONELLA_POWER: ("kW", "any"),
    P.DHW_HOT_PRICE_RATIO: (None, 0.05), P.DHW_HOT_TARGET: ("°C", 0.5),
    P.DHW_TANK_CAPACITY: ("kWh/K", "any"), P.DHW_HEAT_KW: ("kW", "any"), P.DHW_HEAT_TANK_SLOPE: ("kW/K", "any"),
    P.DHW_HEAT_OUTDOOR_SLOPE: ("kW/K", "any"), P.DHW_CHARGE_COP: (None, "any"), P.DHW_CHARGE_COP_TANK_SLOPE: ("1/K", "any"),
    P.DHW_CHARGE_COP_OUTDOOR_SLOPE: ("1/K", "any"), P.DHW_START_MINUTES: ("min", 1), P.DHW_CHARGE_MARGIN: ("%", 1),
    P.DHW_MAX_CHARGE_HOURS: ("h", 0.25), P.DHW_START_TEMP: ("°C", 0.5), P.DHW_START_GRACE: ("min", 1),
}

# config flow steps and options menu sections: step -> ordered keys
SECTIONS: dict[str, list[str]] = {
    "sources": [P.ROOM_TEMP_ENTITY, P.OUTDOOR_TEMP_ENTITY, P.WEATHER_ENTITY, P.FORECAST_BIAS, P.HEAT_OUTPUT_ENTITY,
                P.HEATING_ACTIVE_ENTITY],
    "energy": [P.IMPORT_ENERGY_ENTITY, P.EXPORT_ENERGY_ENTITY, P.PV_ENERGY_ENTITY, P.HP_ENERGY_ENTITY, P.BAT_CHARGE_ENERGY_ENTITY,
               P.BAT_DISCHARGE_ENERGY_ENTITY, P.PV_POWER_ENTITY, P.PV_FORECAST_ENTITIES],
    "prices": [P.PRICE_SOURCE, P.PRICE_ENTITY, P.PRICE_BREAKDOWN_ENTITY, P.PRICE_FORECAST_ENTITY, P.AVOID_PEAKS, P.PEAK_ENTITY, P.PEAK_SHARE,
               P.NET_METERING, P.NET_METERING_ENTITY, P.NET_METERING_FEE, P.EXPORT_PRICE_ENTITY, P.EXPORT_FIXED_COSTS,
               P.VAT_PERCENT, P.EXPORT_FEE],
    "comfort": [P.MIN_TEMP, P.MAX_TEMP, P.HARD_MIN_TEMP, P.NIGHT_MIN_TEMP, P.NIGHT_START_HOUR, P.NIGHT_END_HOUR, P.SAFETY_MARGIN, P.MARGIN_PENALTY, P.COMFORT_PENALTY, P.MIN_BLOCK_HOURS, P.START_COST, P.TAIL_HOURS,
                P.UPDATE_MINUTES, P.PLAN_LOG_DAYS],
    "building": [P.HEAT_LOSS, P.GROUND_LOSS, P.GROUND_TEMP, P.AIR_CAPACITY, P.MASS_CAPACITY, P.COUPLING, P.GAIN_FRACTION,
                 P.GAIN_FIXED, P.SOLAR_GAIN, P.SOLAR_TO_MASS],
    "heat_pump": [P.HP_MAX_HEAT, P.HP_KNEE_TEMP, P.HP_HEAT_SLOPE, P.HP_MIN_HEAT, P.SUPPLY_TEMP_ENTITY, P.HP_SUPPLY_SLOPE,
                  P.HP_SUPPLY_OFFSET, P.HP_SUPPLY_OUTDOOR, P.COP_BASE, P.COP_TEMP, P.COP_LOAD, P.COP_MIN, P.COP_MAX, P.START_RAMP],
    "battery": [P.PLAN_BATTERY, P.BATTERY_SOC_ENTITY, P.BAT_CAPACITY_ENTITY, P.BAT_CAPACITY, P.BAT_CHARGE_POWER_ENTITY,
                P.BAT_CHARGE_POWER_ATTR, P.BAT_CHARGE_KW, P.BAT_DISCHARGE_POWER_ENTITY, P.BAT_DISCHARGE_POWER_ATTR,
                P.BAT_DISCHARGE_KW, P.BAT_LIVE_CHARGE_POWER_ENTITY, P.BAT_LIVE_CHARGE_POWER_ATTR,
                P.BAT_LIVE_DISCHARGE_POWER_ENTITY, P.BAT_LIVE_DISCHARGE_POWER_ATTR, P.BAT_CHARGE_EFF,
                P.BAT_DISCHARGE_EFF, P.BAT_WEAR, P.BAT_STANDBY, P.BAT_MIN_MARGIN, P.BAT_BAND_LOW, P.BAT_BAND_HIGH,
                P.BAT_BAND_PENALTY, P.BAT_BAND_PENALTY_MAX, P.BAT_RESERVE, P.BAT_RESERVE_HOURS, P.BAT_MIN_SOC_ENTITIES, P.BAT_MIN_SOC, P.BAT_MAX_SOC_ENTITY, P.BAT_MAX_SOC, P.BAT_EXPORT],
    "hot_water": [P.DHW_MODE, P.DHW_SCHEDULE_ENTITY, P.DHW_TANK_ENTITY, P.DHW_SETPOINT_ENTITY, P.DHW_START_GRACE,
                  P.DHW_PAUSE_ENTITY, P.DHW_AT_HEAT_EDGES, P.LEGIONELLA_ENTITY, P.DHW_SIZING, P.DHW_TANK_CAPACITY,
                  P.DHW_HEAT_KW, P.DHW_HEAT_TANK_SLOPE, P.DHW_HEAT_OUTDOOR_SLOPE, P.DHW_CHARGE_COP, P.DHW_CHARGE_COP_TANK_SLOPE,
                  P.DHW_CHARGE_COP_OUTDOOR_SLOPE, P.DHW_START_MINUTES, P.DHW_CHARGE_MARGIN, P.DHW_MAX_CHARGE_HOURS, P.DHW_START_TEMP,
                  P.DHW_POWER, P.DHW_CHARGE_HOURS, P.DHW_COP_REF, P.DHW_COP_SLOPE, P.DHW_TARGET, P.DHW_LOW_ENTITY, P.DHW_LOW, P.DHW_HYST, P.DHW_PER_DAY, P.DHW_MIN_GAP,
                  P.LEGIONELLA_HOURS, P.LEGIONELLA_MODE, P.LEGIONELLA_LAST_ENTITY, P.LEGIONELLA_TEMP, P.LEGIONELLA_SETPOINT,
                  P.LEGIONELLA_INTERVAL, P.LEGIONELLA_EARLIEST, P.LEGIONELLA_CHARGE_HOURS, P.LEGIONELLA_POWER,
                  P.DHW_HOT_PRICE_RATIO, P.DHW_HOT_TARGET],
}
# the initial config flow asks only for the essentials; everything else starts at its default
SETUP_STEPS = {
    "user": SECTIONS["sources"],
    "energy": SECTIONS["energy"],
    "prices": [P.PRICE_SOURCE, P.PRICE_ENTITY, P.PRICE_BREAKDOWN_ENTITY, P.PRICE_FORECAST_ENTITY, P.PEAK_ENTITY, P.NET_METERING, P.NET_METERING_ENTITY,
               P.EXPORT_PRICE_ENTITY],
    "devices": [P.PLAN_BATTERY, P.BATTERY_SOC_ENTITY, P.DHW_MODE, P.DHW_SCHEDULE_ENTITY, P.DHW_TANK_ENTITY, P.LEGIONELLA_ENTITY],
}
SELECTS = {P.PRICE_SOURCE: list(P.PRICE_SOURCES), P.DHW_MODE: list(P.DHW_MODES), P.LEGIONELLA_MODE: list(P.LEGIONELLA_MODES),
           P.DHW_SIZING: list(P.DHW_SIZINGS)}
ALL_KEYS = set(P.ENTITY_KEYS) | set(P.ENTITY_LIST_KEYS) | set(P.NUMBERS) | set(P.BOOLEANS) | set(P.TEXTS) | set(P.OPTIONAL_TEXTS)
