"""MEMBER 3 - Map rendering: satellite-style terrain + smooth fire overlay + interactive Plotly layers."""
import base64
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import zoom, gaussian_filter
from config import CELL_M, VEG_NAMES, SIM
from geo import cell_to_latlon, compass

VEG_COL = np.array([[48, 86, 130], [128, 128, 74], [84, 100, 56], [26, 58, 36], [54, 84, 40]], float)
UNIT_COL = ["#ffd400", "#00e5ff", "#ff4081", "#76ff03", "#e040fb", "#ffffff", "#ff9100", "#1de9b6",
            "#f50057", "#64ffda", "#c6ff00", "#ea80fc"]


def _fractal(rng, shape, parts=((12, 1.0), (6, 0.6), (3, 0.35), (1.5, 0.2))):
    out = np.zeros(shape)
    for s, a in parts:
        n = gaussian_filter(rng.normal(size=shape), s)
        out += a * n / (n.std() + 1e-9)
    return out / (out.std() + 1e-9)


def _up(a, S, order=1):
    return zoom(np.asarray(a, float), S, order=order, mode="nearest")


def build_base(cmap, S=8, seed=3):
    """Pre-render the static terrain once (hillshade + vegetation + roads + contours)."""
    elev, veg = cmap["elevation"], cmap["veg_type"]
    G = elev.shape[0]
    N = G * S
    rng = np.random.default_rng(seed)
    e = _up(elev, S, 3) + 16 * _fractal(rng, (N, N), ((14, 1.0), (7, 0.8), (3.5, 0.55), (1.8, 0.3)))   # metres of relief detail
    x, y = np.gradient(e, CELL_M / S)
    x, y = x * 3.2, y * 3.2                                       # vertical exaggeration
    slope, aspect = np.pi / 2 - np.arctan(np.hypot(x, y)), np.arctan2(-x, y)
    az, alt = np.radians(315), np.radians(40)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    shade = np.clip(0.50 + 0.80 * hs, 0.30, 1.25)
    col = VEG_COL[veg] * (0.70 + 0.40 * cmap["veg_density"])[..., None]
    dry = np.clip((0.30 - cmap["moisture"]) / 0.25, 0, 1) * (cmap["fuel"] > 0)
    col = col * (1 - 0.25 * dry[..., None]) + 0.25 * dry[..., None] * np.array([185, 150, 85])
    col_hr = np.stack([_up(col[..., k], S) for k in range(3)], -1)
    tex = 1 + 0.17 * _fractal(rng, (N, N), ((2, 1.0), (1, 0.6), (5, 0.4)))
    img = np.clip(col_hr * tex[..., None] * shade[..., None], 0, 255).astype(np.uint8)
    # roads
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    rr, cc = np.nonzero(cmap["road"])
    segs = []
    for r, c in zip(rr, cc):
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < G and 0 <= c2 < G and cmap["road"][r2, c2]:
                segs.append(((c * S + S / 2, r * S + S / 2), (c2 * S + S / 2, r2 * S + S / 2)))
    for a, b in segs:
        d.line([a, b], fill=(40, 36, 32), width=max(3, S // 3 + 1))
    for a, b in segs:
        d.line([a, b], fill=(214, 200, 168), width=max(2, S // 5))
    lev = np.floor(e / 80)
    edge = np.zeros((N, N), bool)
    edge[1:, :] |= lev[1:, :] != lev[:-1, :]
    edge[:, 1:] |= lev[:, 1:] != lev[:, :-1]
    return dict(rgb=np.asarray(pil).astype(np.float32), contour=edge, edge_noise=_fractal(rng, (N, N), ((6, 1), (3, .6))),
                S=S, N=N, G=G)


def _alpha(field, lo, hi):
    return np.clip((field - lo) / (hi - lo), 0, 1)[..., None]


def compose(base, state, wet, layers, risk=None, arrival=None):
    """Blend risk / predicted spread / doused cells / fire onto the terrain. Returns uint8 image."""
    S, noise = base["S"], base["edge_noise"]
    img = base["rgb"].copy()
    if layers.get("contours", True):
        img[base["contour"]] *= 0.80
    if layers.get("risk") and risk is not None:
        rh = np.clip(_up(risk, S), 0, 1)
        lo, hi = np.array([255, 237, 160], float), np.array([189, 0, 38], float)
        c = lo + (hi - lo) * rh[..., None]
        a = (0.12 + 0.55 * rh)[..., None]
        img = img * (1 - a) + c * a
    if layers.get("spread") and arrival is not None:
        ah = np.clip(_up(arrival, S), 0, 1)
        c = np.array([40, 210, 255], float) * (1 - ah[..., None]) + np.array([255, 30, 200], float) * ah[..., None]
        a = np.clip(ah * 1.3, 0, 0.62)[..., None]
        img = img * (1 - a) + c * a
    if wet is not None and np.any(wet):
        wh = gaussian_filter(_up(wet, S), S * 0.4)
        a = 0.32 * _alpha(wh, 0.35, 0.6)
        img = img * (1 - a) + np.array([120, 195, 255]) * a
    if layers.get("fire", True):
        foot = gaussian_filter(_up(state > 0, S), S * 0.5) + 0.10 * noise
        a = 0.72 * _alpha(foot, 0.38, 0.56)                                  # burnt scar
        img = img * (1 - a) + np.array([110, 42, 22]) * a
        sup = gaussian_filter(_up(state == 3, S), S * 0.45) + 0.10 * noise
        a = 0.85 * _alpha(sup, 0.33, 0.52)                                   # extinguished by crews
        img = img * (1 - a) + np.array([90, 165, 235]) * a
        act_raw = _up(state == 1, S)
        if act_raw.any():
            glow = np.clip(gaussian_filter(act_raw, S * 1.6) * 1.6, 0, 0.5)[..., None]
            img = img + glow * np.array([255, 130, 30]) * 0.75               # heat glow
            act = gaussian_filter(act_raw, S * 0.45) + 0.12 * noise
            a = 0.94 * _alpha(act, 0.30, 0.48)
            core = np.clip((act - 0.62) / 0.3, 0, 1)[..., None]
            flame = np.array([255, 105, 8]) * (1 - core) + np.array([255, 215, 70]) * core
            flame = flame * (0.88 + 0.22 * np.clip(noise, -1.5, 1.5)[..., None] / 1.5 * 1.0)
            img = img * (1 - a) + flame * a
    return np.clip(img, 0, 255).astype(np.uint8)


def to_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=88)          # ~10x lighter than PNG for photo-like maps
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


_FONTS = {}


def _font(size, bold=False):
    key = (size, bold)
    if key not in _FONTS:
        names = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "Helvetica.ttc"] if bold
                 else ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc"])
        f = None
        for n in names:
            try:
                f = ImageFont.truetype(n, size)
                break
            except Exception:
                continue
        if f is None:
            try:
                f = ImageFont.load_default(size=size)
            except Exception:
                f = ImageFont.load_default()
        _FONTS[key] = f
    return _FONTS[key]


def _txt(d, xy, s, size=12, fill=(255, 255, 255), anchor="mm", bold=False):
    d.text(xy, s, font=_font(size, bold), fill=fill, anchor=anchor, stroke_width=2, stroke_fill=(0, 0, 0))


def _star(cx, cy, r):
    pts = []
    for i in range(10):
        a = -np.pi / 2 + i * np.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    return pts


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


STATUS_COL = [(46, 204, 113), (255, 179, 0), (255, 59, 48)]      # safe / threatened / burning-or-burnt


def draw_map(base, cmap, state, wet, layers, center, *, risk=None, arrival=None, units=None, settle=None,
             station=None, secondary=None, wind=None, trails=False, hotspots=None, out=768):
    """Full map picture: terrain + fire + axes (lat/lon) + units + villages + wind arrow + scale bar.
    units: dict(pos (n,2), failed (n,), water (n,), hist (k,n,2));  settle: DataFrame with a 'status' column."""
    G = base["G"]
    ml, mb, mt, mr = 74, 36, 10, 10
    k = out / G
    img = Image.fromarray(compose(base, state, wet, layers, risk, arrival)).resize((out, out), Image.BICUBIC)
    canvas = Image.new("RGB", (ml + out + mr, mt + out + mb), (15, 17, 21))
    canvas.paste(img, (ml, mt))
    d = ImageDraw.Draw(canvas)
    P = lambda r, c: (ml + (c + 0.5) * k, mt + (r + 0.5) * k)
    d.rectangle([ml - 1, mt - 1, ml + out, mt + out], outline=(70, 76, 88), width=1)
    h = (G - 1) / 2
    for t in (0, 16, 32, 48, 63):                                         # lat / lon axis labels
        x, _ = P(0, t)
        _, y = P(t, 0)
        d.line([(x, mt + out), (x, mt + out + 5)], fill=(150, 158, 172), width=1)
        d.line([(ml - 5, y), (ml, y)], fill=(150, 158, 172), width=1)
        d.text((x, mt + out + 18), f"{cell_to_latlon(h, t, center)[1]:.3f}°E", font=_font(11), fill=(154, 164, 178), anchor="mm")
        d.text((ml - 8, y), f"{cell_to_latlon(t, h, center)[0]:.3f}°N", font=_font(11), fill=(154, 164, 178), anchor="rm")
    if trails and units is not None and units.get("hist") is not None and len(units["hist"]) > 1:
        for i in range(units["pos"].shape[0]):
            pts = [P(*p) for p in units["hist"][:, i, :]]
            for j in range(len(pts) - 1):
                if j % 2 == 0:
                    d.line([pts[j], pts[j + 1]], fill=_hex(UNIT_COL[i % 12]), width=3)
    if settle is not None and len(settle):
        for _, s_ in settle.iterrows():
            x, y = P(s_.row, s_.col)
            col = STATUS_COL[int(s_.status)]
            d.rectangle([x - 8, y - 8, x + 8, y + 8], fill=(0, 0, 0))
            d.rectangle([x - 6, y - 6, x + 6, y + 6], fill=col)
            _txt(d, (x, y + 18), s_["name"], 11)
    if station is not None:
        x, y = P(*station)
        d.polygon(_star(x, y, 15), fill=(0, 0, 0))
        d.polygon(_star(x, y, 11), fill=(255, 255, 255))
        _txt(d, (x, y + 20), "Station", 11)
    for (hr, hc) in (hotspots or []):                                      # real satellite detections (NASA FIRMS)
        x, y = P(hr, hc)
        d.line([(x - 7, y), (x + 7, y)], fill=(255, 255, 255), width=4)
        d.line([(x, y - 7), (x, y + 7)], fill=(255, 255, 255), width=4)
        d.line([(x - 6, y), (x + 6, y)], fill=(255, 40, 40), width=2)
        d.line([(x, y - 6), (x, y + 6)], fill=(255, 40, 40), width=2)
    if units is not None:
        seen = {}
        for i in range(units["pos"].shape[0]):
            key = tuple(units["pos"][i])
            seen[key] = seen.get(key, 0) + 1
        idx = {}
        for i in range(units["pos"].shape[0]):
            key = tuple(units["pos"][i])
            j = idx[key] = idx.get(key, -1) + 1
            x, y = P(*key)
            x += (j - (seen[key] - 1) / 2) * 17                              # spread out units sharing a cell
            if units["failed"][i]:
                d.line([(x - 9, y - 9), (x + 9, y + 9)], fill=(0, 0, 0), width=8)
                d.line([(x + 9, y - 9), (x - 9, y + 9)], fill=(0, 0, 0), width=8)
                d.line([(x - 8, y - 8), (x + 8, y + 8)], fill=(255, 40, 40), width=4)
                d.line([(x + 8, y - 8), (x - 8, y + 8)], fill=(255, 40, 40), width=4)
                _txt(d, (x, y - 18), f"U{i + 1} FAILED", 11, (255, 90, 90), bold=True)
            else:
                for s_, col in ((12, (0, 0, 0)), (9, _hex(UNIT_COL[i % 12]))):
                    d.polygon([(x, y - s_), (x + s_, y), (x, y + s_), (x - s_, y)], fill=col)
                _txt(d, (x, y - 17), f"U{i + 1}", 11, bold=True)
    for (sr, sc) in (secondary or []):
        x, y = P(sr, sc)
        d.ellipse([x - 20, y - 20, x + 20, y + 20], outline=(255, 23, 68), width=4)
        _txt(d, (x, y + 32), "NEW FIRE", 12, (255, 82, 82), bold=True)
    # scale bar (1 km = 10 cells) + north arrow
    x0, y0 = ml + 18, mt + out - 22
    d.line([(x0, y0), (x0 + 10 * k, y0)], fill=(0, 0, 0), width=7)
    d.line([(x0, y0), (x0 + 10 * k, y0)], fill=(255, 255, 255), width=3)
    _txt(d, (x0 + 5 * k, y0 - 12), "1 km", 12)
    nx, ny = ml + 26, mt + 40
    d.polygon([(nx, ny - 18), (nx + 8, ny + 6), (nx, ny + 1), (nx - 8, ny + 6)], fill=(255, 255, 255), outline=(0, 0, 0))
    _txt(d, (nx, ny + 17), "N", 13, bold=True)
    if wind is not None:                                                  # wind arrow + label (top-right)
        spd, dfrom = wind
        cx, cy = ml + out - 78, mt + 62
        th = np.radians(dfrom + 180)
        ux, uy = np.sin(th), -np.cos(th)
        tail, head = (cx - ux * 32, cy - uy * 32), (cx + ux * 32, cy + uy * 32)
        d.rectangle([cx - 66, cy - 46, cx + 66, cy + 62], fill=(14, 16, 20), outline=(60, 66, 78))
        d.line([tail, head], fill=(0, 229, 255), width=5)
        px, py = -uy, ux
        d.polygon([head, (head[0] - ux * 15 + px * 8, head[1] - uy * 15 + py * 8),
                   (head[0] - ux * 15 - px * 8, head[1] - uy * 15 - py * 8)], fill=(0, 229, 255))
        d.text((cx, cy + 44), f"wind {spd:.0f} km/h", font=_font(12, True), fill=(0, 229, 255), anchor="mm")
        d.text((cx, cy + 58), f"from {compass(dfrom)}", font=_font(11), fill=(160, 170, 185), anchor="mm")
    return canvas
