"""MEMBER 3 - Dashboard look & feel (dark operations-centre style) + small HTML helpers."""
CSS = """
<style>
:root{--bg:#0f1115;--card:#1b1f27;--card2:#252a35;--line:#2c323d;--txt:#e8eaed;--mut:#9aa4b2;
      --red:#ff4d4f;--org:#ff8a3d;--grn:#2ecc71;--blu:#4cc9f0;--amb:#ffb300;}
.stApp{background:var(--bg);}
.block-container{padding-top:1rem;padding-bottom:2rem;max-width:1600px;}
[data-testid="stSidebar"]{background:#13161b;border-right:1px solid var(--line);}
[data-testid="stSidebar"] .stRadio label{font-size:0.95rem;}
header[data-testid="stHeader"]{background:transparent;}
h1,h2,h3{letter-spacing:-0.01em;}
.fl-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;}
.fl-crumb{color:var(--mut);font-size:.8rem;}
.fl-h1{font-size:1.55rem;font-weight:800;color:#fff;margin:0;}
.fl-pill{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.78rem;font-weight:700;margin-left:8px;}
.fl-pill.red{background:#4a1d1f;color:#ff7875;border:1px solid #7a2a2d;}
.fl-pill.grn{background:#143a26;color:#5fe39a;border:1px solid #1f6b43;}
.fl-pill.blu{background:#12303d;color:#6fd3f7;border:1px solid #1d5a73;}
.fl-pill.amb{background:#3d2e0a;color:#ffc94d;border:1px solid #6b5014;}
.fl-card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-bottom:12px;}
.fl-title{font-weight:700;font-size:.95rem;text-align:center;margin-bottom:10px;color:#fff;}
.fl-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.fl-tile{background:var(--card2);border-radius:10px;padding:9px 11px;}
.fl-lab{font-size:.62rem;letter-spacing:.07em;color:var(--mut);text-transform:uppercase;}
.fl-val{font-size:1.3rem;font-weight:800;margin-top:2px;line-height:1.15;}
.fl-sub{font-size:.68rem;color:var(--mut);}
.fl-row{display:flex;justify-content:space-between;padding:6px 2px;font-size:.86rem;border-bottom:1px solid #262b34;}
.fl-row:last-child{border-bottom:none;}
.fl-row span:first-child{color:#c9d1dc;}
.fl-story{background:#171b22;border-left:4px solid var(--org);border-radius:8px;padding:10px 14px;margin:8px 0;font-size:.92rem;line-height:1.45;}
.fl-legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.8rem;color:#c9d1dc;margin:4px 0 10px 2px;}
.fl-legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-2px;border:1px solid #000;}
.fl-help{background:#13202b;border:1px solid #1d3a4d;border-radius:10px;padding:10px 14px;font-size:.88rem;color:#cfe8f5;}
.fl-banner{background:#3a1315;border:1px solid #7a2a2d;color:#ffb3b5;border-radius:10px;padding:8px 14px;margin:6px 0;font-weight:600;}
.fl-logo{font-size:1.5rem;font-weight:900;color:#fff;margin-bottom:0;}
.fl-logo span{color:var(--org);}
.fl-badge{font-size:.74rem;padding:3px 10px;border-radius:8px;display:inline-block;}
.fl-badge.syn{background:#3d2e0a;color:#ffc94d;}
.fl-badge.real{background:#143a26;color:#5fe39a;}
div.stButton>button{border-radius:10px;font-weight:700;}
</style>
"""


def tile(label, value, color="#ffffff", sub=""):
    s = f'<div class="fl-sub">{sub}</div>' if sub else ""
    return f'<div class="fl-tile"><div class="fl-lab">{label}</div><div class="fl-val" style="color:{color}">{value}</div>{s}</div>'


def card(title, inner):
    return f'<div class="fl-card"><div class="fl-title">{title}</div>{inner}</div>'


def grid(tiles):
    return '<div class="fl-grid">' + "".join(tiles) + "</div>"


def rows(items):
    return "".join(f'<div class="fl-row"><span>{a}</span><b style="color:{c}">{v}</b></div>' for a, v, c in items)


def pill(text, kind="blu"):
    return f'<span class="fl-pill {kind}">{text}</span>'


LEGEND = (
    '<div class="fl-legend">'
    '<span><i style="background:#ff6a0a"></i>Active fire</span>'
    '<span><i style="background:#6e2a16"></i>Burnt area</span>'
    '<span><i style="background:#5aa5eb"></i>Put out by crews</span>'
    '<span><i style="background:#78c3ff"></i>Doused (hard to ignite)</span>'
    '<span><i style="background:#2ecc71"></i>Village safe</span>'
    '<span><i style="background:#ffb300"></i>Village threatened</span>'
    '<span><i style="background:#ff3b30"></i>Village burning/burnt</span>'
    '<span><i style="background:#ffd400;transform:rotate(45deg)"></i>Fire unit</span>'
    '<span><i style="background:#fff"></i>Fire station</span>'
    '</div>')
