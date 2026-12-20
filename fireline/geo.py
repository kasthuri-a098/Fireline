"""Grid <-> latitude/longitude helpers (equirectangular, accurate to a few metres over 6.4 km)."""
import math
import numpy as np
from config import GRID, CELL_M, MAP_CENTER


def cell_deg(lat0):
    return CELL_M / 110574.0, CELL_M / (111320.0 * math.cos(math.radians(lat0)))   # dlat, dlon per cell


def cell_to_latlon(r, c, center=MAP_CENTER):
    dlat, dlon = cell_deg(center[0])
    h = (GRID - 1) / 2
    return center[0] - (np.asarray(r) - h) * dlat, center[1] + (np.asarray(c) - h) * dlon


def latlon_to_cell(lat, lon, center=MAP_CENTER):
    dlat, dlon = cell_deg(center[0])
    h = (GRID - 1) / 2
    r = int(round(h - (lat - center[0]) / dlat))
    c = int(round(h + (lon - center[1]) / dlon))
    return int(np.clip(r, 0, GRID - 1)), int(np.clip(c, 0, GRID - 1))


def bbox(center=MAP_CENTER):
    """(south, west, north, east) of the study area."""
    (s, w), (n, e) = [cell_to_latlon(*p, center) for p in [(GRID - 0.5, -0.5), (-0.5, GRID - 0.5)]]
    return float(s), float(w), float(n), float(e)


def compass(deg):
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((deg % 360) / 22.5 + 0.5) % 16]
