"""MEMBER 2 - Firefighting units + two strategies (Baseline vs Optimised)."""
import time
import numpy as np
from scipy.ndimage import uniform_filter, label, binary_dilation, distance_transform_edt
from scipy.optimize import linear_sum_assignment
from config import CELL_M


class Unit:
    def __init__(self, uid, base, cap):
        self.id, self.r, self.c = uid, base[0], base[1]
        self.water, self.cooldown, self.refill_left = cap, 0, 0
        self.dist_km, self.drops = 0.0, 0
        self.failed = False          # a failed unit is permanently unusable (cannot be reused)


def move_toward(u, tgt, model, speed):
    """Move along the grid with a terrain-dependent budget (steeper = slower)."""
    budget = speed
    while budget > 0 and (u.r, u.c) != tgt:
        dr, dc = np.sign(tgt[0] - u.r), np.sign(tgt[1] - u.c)
        nr, nc = u.r + dr, u.c + dc
        length = np.hypot(dr, dc)
        grad = abs(model.elev[nr, nc] - model.elev[u.r, u.c]) / (CELL_M * length)
        cost = length * (1 + 2 * min(grad, 0.5))
        if cost > budget:
            break
        budget -= cost
        u.r, u.c = nr, nc
        u.dist_km += length * CELL_M / 1000


def update_unit(u, tgt, model, cfg):
    """One step of a unit: refill / move / drop.  Returns True if it dropped water."""
    base = cfg["base"]
    if u.failed:
        return False
    if u.refill_left > 0:
        u.refill_left -= 1
        if u.refill_left == 0:
            u.water = cfg["water_cap"]
        return False
    if u.cooldown > 0:
        u.cooldown -= 1
    if u.water == 0 or tgt is None:
        tgt = base
    if (u.r, u.c) == tgt:
        if tgt == base:
            if u.water < cfg["water_cap"]:
                u.refill_left = cfg["refill_steps"]
            return False
        if u.water > 0 and u.cooldown == 0:
            model.apply_drop(u.r, u.c, cfg["drop_radius"], cfg["wet_duration"])
            u.water -= 1
            u.drops += 1
            u.cooldown = cfg["cooldown_steps"]
            return True
        return False
    move_toward(u, tgt, model, cfg["unit_speed"])
    return False


class BaselineStrategy:
    """Naive: every unit independently rushes to its NEAREST burning cell (no coordination)."""
    name = "baseline"

    def assign(self, units, model, risk, t):
        fire = np.argwhere(model.state == 1)
        out = []
        for u in units:
            if len(fire) == 0 or u.water == 0 or u.refill_left > 0 or u.failed:
                out.append(None)
                continue
            d = (fire[:, 0] - u.r) ** 2 + (fire[:, 1] - u.c) ** 2
            out.append(tuple(fire[d.argmin()]))
        return out


class OptimizedStrategy:
    """Risk-aware coordinated dispatch.
    1. Build a 'value' map: burning cells (weighted by predicted risk) + unburned cells that
       the physics model says are about to ignite (wind/slope aware) + high-risk neighbours.
    2. A drop covers a 3x3 patch -> score every cell by summed value in its patch.
    3. Pick well-separated candidate drop points and solve a Hungarian assignment
       (value - travel-time penalty) so units spread over the fire front instead of clumping.
    """
    name = "optimized"

    def __init__(self, lam=1.2, k_extra=6, sep=3):
        self.lam, self.k_extra, self.sep = lam, k_extra, sep

    def assign(self, units, model, risk, t):
        free = [i for i, u in enumerate(units) if u.water > 0 and u.refill_left == 0 and not u.failed]
        out = [None] * len(units)
        if not free or model.n_burning() == 0:
            return out
        # forecast ignition pressure now and 3 steps ahead (weather may change)
        p_now = model.spread_prob(t)
        p_fut = model.spread_prob(t + 3)
        burning = (model.state == 1)
        V = burning * (1.0 + 2.0 * risk) + 5.0 * np.maximum(p_now, p_fut) * (1 + risk)
        V = V * (model.state != 2) * (model.state != 3)
        S = uniform_filter(V, 3, mode="constant") * 9
        order = np.argsort(S, axis=None)[::-1]
        cands = []
        for flat in order:
            if S.flat[flat] <= 1e-6 or len(cands) >= len(free) + self.k_extra:
                break
            r, c = divmod(flat, S.shape[1])
            if all(max(abs(r - a), abs(c - b)) >= self.sep for a, b, _ in cands):
                cands.append((r, c, S[r, c]))
        if not cands:
            return out
        score = np.zeros((len(free), len(cands)))
        for i, ui in enumerate(free):
            u = units[ui]
            for j, (r, c, s) in enumerate(cands):
                steps = np.hypot(r - u.r, c - u.c) / model.cfg["unit_speed"]
                score[i, j] = s - self.lam * steps
        ri, ci = linear_sum_assignment(-score)
        for i, j in zip(ri, ci):
            out[free[i]] = (cands[j][0], cands[j][1])
        return out


# =============================================================================
#  12th-HOUR MISSION: Original (static) vs Adaptive (auto-replanning) strategy
# =============================================================================
def ang_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


class ProjectionStrategy:
    """Coordinated dispatch driven by a propagation FORECAST (model.project).

    adaptive=False  -> 'ORIGINAL' strategy: plans with the original forecast + original
                       risk map, never notices that reality changed.
    adaptive=True   -> 'ADAPTIVE' strategy: monitors reality; on a trigger (wind reversal /
                       wind-speed jump / unit failure / new isolated ignition) it
                         1. re-runs the ML model with the new weather (revised risk zones),
                         2. re-projects fire propagation under the observed wind,
                         3. segments the fire into separate fronts and guarantees every front
                            (esp. small new ones) is considered,
                         4. re-allocates the REMAINING units with a Hungarian assignment
                            (movement / capacity / cooldown rules still enforced by the units).
                       Before any trigger it behaves exactly like the original strategy,
                       so both start the disruption from the identical state.
    """

    def __init__(self, name, adaptive, risk0, risk_fn=None, lam=1.2, k_extra=6, sep=3,
                 horizon=10, front_bonus=5.0, w_arr=5.0, priority_bonus=1000.0):
        self.name, self.adaptive = name, adaptive
        self.risk, self.risk_fn = risk0.copy(), risk_fn
        self.lam, self.k_extra, self.sep, self.horizon, self.front_bonus = lam, k_extra, sep, horizon, front_bonus
        self.w_arr, self.priority_bonus = w_arr, priority_bonus
        self.priority_cells = []
        self.engaged, self.log = False, []
        self.n_alive, self.prev_ever = None, None
        self.n_fronts = 0
        self.belief = None

    def _detect(self, model, units, t):
        reasons = []
        obs, fc = model.weather_at(t), model.weather_at(t, "forecast")
        # what the CURRENT plan expects: the original forecast until the first weather replan,
        # afterwards the observed conditions at the last replan. Trigger only on a MISMATCH.
        exp = self.belief if self.belief is not None else fc
        if ang_diff(obs["wind_dir_deg"], exp["wind_dir_deg"]) > 45:
            reasons.append("wind direction reversal")
        if obs["wind_speed_kmh"] > 1.3 * exp["wind_speed_kmh"]:
            reasons.append("wind speed increase")
        alive = sum(not u.failed for u in units)
        if self.n_alive is not None and alive < self.n_alive:
            reasons.append("unit failure")
        self.n_alive = alive
        ever = model.state > 0
        if self.prev_ever is not None and self.prev_ever.any():
            far = distance_transform_edt(~self.prev_ever)
            newfire = (model.state == 1) & (far > 5)
            if newfire.any():
                reasons.append("secondary ignition")
                self.priority_cells += [tuple(x) for x in np.argwhere(newfire)]
        self.prev_ever = ever.copy()
        return reasons, obs

    def assign(self, units, model, risk_unused, t):
        t0 = time.perf_counter()
        pending = None
        if self.adaptive:
            reasons, obs = self._detect(model, units, t)
            wind_changed = any(r.startswith("wind") for r in reasons)
            if reasons:
                self.engaged = True
                pending = reasons
                if wind_changed:
                    self.belief = obs
                    if self.risk_fn is not None:
                        self.risk = self.risk_fn(obs)        # ML reassessment with new weather
        out = [None] * len(units)
        free = [i for i, u in enumerate(units) if u.water > 0 and u.refill_left == 0 and not u.failed]
        burning = model.state == 1
        if free and burning.any():
            if self.adaptive and self.engaged:
                obs_now = model.weather_at(t)
                wx_fn = lambda k: obs_now                     # persistence of OBSERVED weather
            else:
                wx_fn = lambda k: model.weather_at(t + k, "forecast")   # original forecast
            arr = model.project(wx_fn, self.horizon)
            V = burning * (1.0 + 2.0 * self.risk) + self.w_arr * arr * (1 + self.risk)
            V = V * ((model.state == 0) | burning)
            S = uniform_filter(V, 3, mode="constant") * 9
            cands, size = [], {}
            lab = None
            if self.adaptive and self.engaged:
                lab, n = label(binary_dilation(burning, iterations=2))
                fronts = []
                for f in range(1, n + 1):
                    m = lab == f
                    size[f] = max(int((burning & m).sum()), 1)
                    fronts.append((float((S * m).max()), f))
                prio = set()
                if self.priority_cells:
                    pm = np.zeros(burning.shape, bool)
                    for (pr, pc) in self.priority_cells:
                        pm[pr, pc] = True
                    pm = binary_dilation(pm, iterations=6) & burning
                    if pm.any():
                        prio = set(np.unique(lab[pm]).tolist()) - {0}
                    else:
                        self.priority_cells = []            # priority fire is out
                self.prio_labels = prio
                for _, f in sorted(fronts, reverse=True):
                    idx = np.argmax(np.where(lab == f, S, -1))
                    r, c = divmod(idx, S.shape[1])
                    cands.append((r, c, S[r, c]))
                self.n_fronts = n
            for flat in np.argsort(S, axis=None)[::-1]:
                if S.flat[flat] <= 1e-6 or len(cands) >= len(free) + self.k_extra:
                    break
                r, c = divmod(flat, S.shape[1])
                if all(max(abs(r - a), abs(c - b)) >= self.sep for a, b, _ in cands):
                    cands.append((r, c, S[r, c]))
            if cands:
                score = np.zeros((len(free), len(cands)))
                for i, ui in enumerate(free):
                    u = units[ui]
                    for j, (r, c, s) in enumerate(cands):
                        steps = np.hypot(r - u.r, c - u.c) / model.cfg["unit_speed"]
                        score[i, j] = s - self.lam * steps
                        if lab is not None and lab[r, c] > 0:        # small/new fronts are cheap to kill
                            score[i, j] += self.front_bonus / np.sqrt(size[lab[r, c]])
                            if lab[r, c] in self.prio_labels and j < len(fronts):
                                score[i, j] += self.priority_bonus   # guarantee a unit for the new fire
                ri, ci = linear_sum_assignment(-score)
                for i, j in zip(ri, ci):
                    out[free[i]] = (cands[j][0], cands[j][1])
        if pending:
            self.log.append(dict(step=t, hour=round(t / 6, 1), reasons=pending,
                                 replan_ms=round((time.perf_counter() - t0) * 1000, 1),
                                 fronts=self.n_fronts, units_available=sum(not u.failed for u in units)))
        return out
