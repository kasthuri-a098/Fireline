"""Shared configuration. Everything the 3 modules must agree on lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"

# ---- Problem-statement constants -------------------------------------------
GRID = 64          # 64 x 64 cells
CELL_M = 100       # metres per cell  (1 cell = 1 hectare)
STEP_MIN = 10      # minutes per simulation step

# ---- Vegetation codes (shared contract between ML and SIM) ------------------
VEG_NAMES = {0: "Rock/Water", 1: "Grassland", 2: "Scrub", 3: "Shola Forest", 4: "Plantation"}
FUEL_FACTOR = {0: 0.0, 1: 1.0, 2: 0.85, 3: 0.6, 4: 1.1}   # how readily each type burns

# ---- Simulation / firefighting parameters (UI can override) -----------------
SIM = dict(
    max_steps=144,      # 24 h
    n_units=5,          # firefighting units
    unit_speed=3.0,     # movement budget (cells / step, reduced on steep slopes)
    water_cap=6,        # drops per tank
    refill_steps=3,     # steps spent at base refilling
    cooldown_steps=1,   # steps between two drops
    base=(6, 6),        # (row, col) of fire station
    wet_duration=18,    # steps a doused cell stays hard to ignite (3 h)
    drop_radius=1,      # drop affects (2r+1)^2 cells
    n_ignitions=2,
)

# ---- 12th-HOUR MISSION: "THE WIND SHIFT" -------------------------------------
# Disruptions are injected INTO the running simulation (no restart).
DISRUPT = dict(
    step=72,            # step at which the disruption hits (72 x 10 min = hour 12)
    reverse=True,       # sudden wind reversal (direction + 180 deg)
    speed_mult=1.7,     # wind speed increase
    fail_unit=0,        # id of the unit that fails permanently (None = no failure)
    n_secondary=1,      # number of new ignitions in separate regions
)
# Scenario settings for the wind-shift mission (6 units, one of them fails => 5 remain)
SIM2 = dict(n_units=6, n_ignitions=2, max_steps=144)

# ---- Map / geography ---------------------------------------------------------
MAP_CENTER = (11.4102, 76.6950)     # (lat, lon) centre of the 6.4 km x 6.4 km study area: Ooty, Nilgiris
REAL_DIR = DATA_DIR / "real"        # real-world data (created by data_gen/fetch_real_data.py)
SIM["spotting"] = False             # ember spotting (short-range, wind driven) - toggle in the dashboard
THREAT_RADIUS = 5                   # cells (500 m): a settlement this close to active fire is "threatened"
PEOPLE_PER_HOME = 4.0


def resolve_data_dir(source=None):
    """Which dataset to use?  source: 'auto' | 'real' | 'synthetic' (or env FIRELINE_DATA).
    'auto' uses real data when data/real/ exists, otherwise the synthetic data."""
    import os
    source = (source or os.environ.get("FIRELINE_DATA", "auto")).lower()
    has_real = (REAL_DIR / "cells.csv").exists() and (REAL_DIR / "weather.csv").exists()
    if source == "synthetic":
        return DATA_DIR, "synthetic"
    if source == "real":
        if not has_real:
            raise FileNotFoundError("data/real/ not found. Run: python data_gen/fetch_real_data.py")
        return REAL_DIR, "real"
    return (REAL_DIR, "real") if has_real else (DATA_DIR, "synthetic")
