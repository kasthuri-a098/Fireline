"""MEMBER 2 - Physics-inspired fire spread (stochastic cellular automaton).

State per cell: 0 unburned | 1 burning | 2 burnt | 3 suppressed (extinguished by crew)
Ignition probability of a cell from each burning neighbour:
    p = BASE * fuel * dryness * slope_factor * wind_factor * distance_factor * (wet/rain damping)
  - slope_factor : exp(2.5 * gradient)        fire runs faster uphill
  - wind_factor  : exp(0.045 * wind_kmh * cos)  cos = angle between spread direction and wind
  - dryness      : falls with fuel moisture, rises with low humidity / high temperature

12th-hour additions:
  * two weather tracks: 'actual' (reality) and 'forecast' (what the original plan believed)
  * apply_weather_disruption(): changes the actual weather mid-run without touching fire state
  * project(): mean-field propagation forecast -> probability each cell ignites within N steps
"""
import numpy as np
from config import CELL_M

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
BASE = 0.14


def shift(a, dy, dx, fill=0):
    """out[r,c] = a[r-dy, c-dx]  (value of the neighbour 'behind' each cell)."""
    H, W = a.shape
    out = np.full_like(a, fill)
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        a[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


class FireModel:
    def __init__(self, cmap, weather, cfg):
        self.cfg = cfg
        self.elev, self.fuel, self.moist = cmap["elevation"], cmap["fuel"], cmap["moisture"]
        self.shape = self.fuel.shape
        keys = ["temp_c", "humidity_pct", "wind_speed_kmh", "wind_dir_deg", "rain_mm"]
        self.wx = {k: weather[k].to_numpy(float).copy() for k in keys}       # reality
        self.wx_fc = {k: v.copy() for k, v in self.wx.items()}               # original forecast
        self.state = np.zeros(self.shape, np.uint8)
        self.burn_left = np.zeros(self.shape, np.int16)
        self.wet_left = np.zeros(self.shape, np.int16)
        self.duration = (3 + 8 * self.fuel).astype(np.int16)
        ones = np.ones(self.shape)
        self.pre = []
        for dy, dx in DIRS:
            dist = np.hypot(dy, dx)
            valid = shift(ones, dy, dx, 0) > 0
            grad = np.where(valid, (self.elev - shift(self.elev, dy, dx, 0)) / (CELL_M * dist), 0)
            sf = np.exp(2.5 * np.clip(grad, -0.5, 0.5))
            self.pre.append((dy, dx, sf / dist, dy / dist, dx / dist))   # 1/dist = distance factor

    # ---------------- weather ----------------
    def weather_at(self, t, source="actual"):
        arr = self.wx if source == "actual" else self.wx_fc
        i = min(t, len(arr["temp_c"]) - 1)
        return {k: v[i] for k, v in arr.items()}

    def apply_weather_disruption(self, t0, reverse=True, speed_mult=1.0):
        """Change REAL weather from step t0 onward (forecast untouched). Fire state is preserved."""
        if reverse:
            self.wx["wind_dir_deg"][t0:] = (self.wx["wind_dir_deg"][t0:] + 180) % 360
        self.wx["wind_speed_kmh"][t0:] = self.wx["wind_speed_kmh"][t0:] * speed_mult

    # ---------------- fire ----------------
    def ignite(self, cells):
        for r, c in cells:
            if self.fuel[r, c] > 0 and self.state[r, c] == 0:
                self.state[r, c] = 1
                self.burn_left[r, c] = self.duration[r, c]

    def _prob(self, burning, target, w):
        """Ignition probability per cell. burning/target are float fields (0..1)."""
        m_eff = np.clip(self.moist + 0.002 * (50 - w["humidity_pct"]), 0.02, 0.45)
        dry = np.clip(1 - m_eff / 0.38, 0.03, 1.0) * (1 + 0.01 * (w["temp_c"] - 25))
        local = BASE * self.fuel * dry * target
        local = local * np.where(self.wet_left > 0, 0.05, 1.0)
        if w["rain_mm"] > 0.05:
            local = local * 0.3
        th = np.radians(w["wind_dir_deg"] + 180)       # direction wind is blowing TOWARD
        wy, wx = -np.cos(th), np.sin(th)               # (row, col) components; row grows southward
        keep = np.ones(self.shape)
        for dy, dx, sf_d, uy, ux in self.pre:
            src = shift(burning, dy, dx, 0)
            wf = np.exp(0.045 * w["wind_speed_kmh"] * (uy * wy + ux * wx))
            keep *= 1 - np.clip(local * sf_d * wf * src, 0, 0.95)
        return 1 - keep

    def spread_prob(self, t, source="actual"):
        """Probability that each unburned cell ignites during step t."""
        return self._prob((self.state == 1).astype(float), (self.state == 0).astype(float),
                          self.weather_at(t, source))

    def project(self, wx_fn, horizon=6):
        """Mean-field forecast: P(cell ignites within `horizon` steps) under the weather
        that wx_fn(k) believes for k steps ahead.  Used for vulnerable-region prediction."""
        b = (self.state == 1).astype(float)
        q = (self.state == 0).astype(float)
        for k in range(horizon):
            p = self._prob(b, q, wx_fn(k))
            q = q - p
            b = b + p
        return (self.state == 0).astype(float) - q

    def _spot(self, t, spot_u, new):
        """Ember spotting: burning cells occasionally throw embers 2-4 cells DOWNWIND (stronger wind =
        more embers). Short range on purpose (<5 cells) so a spot fire is still part of the same fire."""
        w = self.weather_at(t)
        p_e = 0.004 * w["wind_speed_kmh"] / 10.0                    # embers per burning cell per step
        th = np.radians(w["wind_dir_deg"] + 180)
        wy, wx = -np.cos(th), np.sin(th)
        H, W = self.shape
        for r, c in np.argwhere((self.state == 1) & (spot_u[..., 0] < p_e)):
            d = 2 + 2 * spot_u[r, c, 1]
            lat = (spot_u[r, c, 2] - 0.5) * 2
            rr, cc = int(round(r + d * wy - lat * wx)), int(round(c + d * wx + lat * wy))
            if 0 <= rr < H and 0 <= cc < W and self.state[rr, cc] == 0 and self.fuel[rr, cc] > 0 \
                    and self.wet_left[rr, cc] == 0 and spot_u[r, c, 3] < 0.6:
                new[rr, cc] = True

    def step(self, t, u, spot=None):
        """Advance one 10-min step with ACTUAL weather. u: uniform random field (common random numbers).
        spot: optional (H,W,4) random array; used only when cfg['spotting'] is on."""
        new = (u < self.spread_prob(t)) & (self.state == 0)
        if spot is not None and self.cfg.get("spotting"):
            self._spot(t, spot, new)
        burning = self.state == 1
        self.burn_left[burning] -= 1
        self.state[burning & (self.burn_left <= 0)] = 2
        self.state[new] = 1
        self.burn_left[new] = self.duration[new]
        self.wet_left = np.maximum(self.wet_left - 1, 0)

    def apply_drop(self, r, c, rad, wet_duration):
        """Crew drop: extinguish burning cells and make unburned cells hard to ignite."""
        r0, r1 = max(r - rad, 0), min(r + rad + 1, self.shape[0])
        c0, c1 = max(c - rad, 0), min(c + rad + 1, self.shape[1])
        sub, wet = self.state[r0:r1, c0:c1], self.wet_left[r0:r1, c0:c1]
        wet[sub == 0] = wet_duration
        sub[sub == 1] = 3

    def n_burning(self):
        return int((self.state == 1).sum())
