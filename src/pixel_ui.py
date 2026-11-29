"""Pixel-kitchen look for the demo: CSS and small HTML builders. No model code in here."""
import base64
import html
from pathlib import Path

from src.sprites import sprite_uri, uri_for

FONT = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "press-start-2p.woff2"

DIET_LABEL = {
    "none": ("No diet", "bowl"), "vegetarian": ("Vegetarian", "carrot"), "vegan": ("Vegan", "greens"),
    "dairy_free": ("Dairy-free", "milk"), "gluten_free": ("Gluten-free", "flour"),
    "nut_free": ("Nut-free", "nut"),
}

# ----------------------------------------------------------------------------- chefs
CHEF = [
    "......kkkk......",
    "....kkwwwwkk....",
    "...kwwwwwwwwk...",
    "...kwwgwwgwwk...",
    "...kwwwwwwwwk...",
    "....kkkkkkkk....",
    "....kssssssk....",
    "....kskssksk....",
    "....kssssssk....",
    "....ksmmmmsk....",
    ".....kssssk.....",
    "...kkkaaaakkk...",
    "..kaaaaaaaaaak..",
    "..kaaabaabaaak..",
    "..kaaaaaaaaaak..",
    "..kaattttttaak..",
    "..kaaaaaaaaaak..",
    "...kkkkkkkkkk...",
]
_BASE = {"k": "#3a261e", "w": "#ffffff", "s": "#f4c490", "m": "#c0392b", "t": "#f2c230"}
CHEF_COLOURS = {
    "classic": {**_BASE, "g": "#d8d2c6", "a": "#d9453d", "b": "#a8322c"},
    "safe": {**_BASE, "g": "#8fd19e", "a": "#3fa34d", "b": "#2b7a37"},
}


def chef_svg(kind, px=5):
    pal = CHEF_COLOURS[kind]
    rects = []
    for y, row in enumerate(CHEF):
        for x, c in enumerate(row):
            if c != ".":
                rects.append(f'<rect x="{x}" y="{y}" width="1" height="1" fill="{pal[c]}"/>')
    w, h = len(CHEF[0]), len(CHEF)
    return (f'<svg class="chef-svg" viewBox="0 0 {w} {h}" width="{w * px}" height="{h * px}" '
            f'shape-rendering="crispEdges">{"".join(rects)}</svg>')


# ----------------------------------------------------------------------------- style
def style():
    font = base64.b64encode(FONT.read_bytes()).decode() if FONT.exists() else ""
    face = (f"@font-face{{font-family:'PixelFont';src:url(data:font/woff2;base64,{font}) format('woff2');}}"
            if font else "")
    return f"<style>{face}{CSS}</style>"


CSS = """
:root{--ink:#3a261e;--cream:#fff1cf;--paper:#fff9e8;--orange:#f08a24;--orange2:#c96a10;--red:#d9453d;
--green:#3fa34d;--blue:#4a8fd6;--shade:rgba(58,38,30,.28)}
body,gradio-app,.gradio-container,.main,.wrap{background:#f6d79b !important;}
.gradio-container{max-width:1040px !important;margin:0 auto !important;font-family:'PixelFont','Courier New',monospace !important;
 color:var(--ink) !important;background:
 repeating-linear-gradient(0deg,rgba(58,38,30,.045) 0 4px,transparent 4px 8px),#f6d79b !important;}
.gradio-container *{font-family:'PixelFont','Courier New',monospace;}
footer{display:none !important}
.gradio-container .block,.gradio-container .form,.gradio-container .gap{background:transparent !important;border:none !important;box-shadow:none !important}
.pxbox{position:relative;background:var(--paper);margin:10px 8px;
 box-shadow:0 -4px 0 0 var(--ink),0 4px 0 0 var(--ink),-4px 0 0 0 var(--ink),4px 0 0 0 var(--ink),8px 10px 0 0 var(--shade);}
.px{image-rendering:pixelated;image-rendering:crisp-edges;display:block}

/* header */
.hero{text-align:center;padding:22px 12px 16px}
.hero h1{font-size:30px;line-height:1.35;margin:0 0 10px;color:var(--ink);text-shadow:3px 3px 0 #fff4,4px 4px 0 var(--orange);letter-spacing:1px}
.hero p{font-size:11px;line-height:1.9;margin:0 auto;max-width:640px}
.hero .row{display:flex;justify-content:center;gap:10px;margin-bottom:14px}
.hero .row img{width:52px;height:52px;animation:bob 1.6s steps(2) infinite}
.hero .row img:nth-child(2n){animation-delay:.4s}.hero .row img:nth-child(3n){animation-delay:.8s}
@keyframes bob{50%{transform:translateY(-8px)}}

/* step labels */
.step,.step *{color:#fff6dd !important}
.step b{color:var(--orange) !important}
.badge,.badge *{color:#fff6dd !important}
.step{display:inline-block;background:var(--ink);font-size:12px;padding:9px 14px;margin:14px 8px 4px;letter-spacing:1px}
.step b{color:var(--orange)}
.hint{font-size:9px;line-height:1.8;margin:2px 10px 6px;opacity:.8}

/* gradio controls turned into pixel buttons */
.pxradio,.pxradio .block,.pxradio .form,.pxtext,.pxtext .block{background:transparent !important;border:none !important;box-shadow:none !important;padding:0 !important}
.pxradio .wrap{display:flex !important;flex-wrap:wrap;gap:10px;padding:6px 6px 10px !important}
.pxradio label{cursor:pointer;background:#fff !important;color:var(--ink) !important;font-size:11px !important;line-height:1.5;
 padding:12px 14px !important;border:none !important;border-radius:0 !important;margin:4px;
 box-shadow:0 -4px 0 0 var(--ink),0 4px 0 0 var(--ink),-4px 0 0 0 var(--ink),4px 0 0 0 var(--ink),6px 8px 0 0 var(--shade) !important;transition:transform .08s}
.pxradio label:hover{transform:translateY(-3px)}
.pxradio label.selected,.pxradio label:has(input:checked){background:var(--orange) !important;color:#fff !important;transform:translateY(2px);
 box-shadow:0 -4px 0 0 var(--ink),0 4px 0 0 var(--ink),-4px 0 0 0 var(--ink),4px 0 0 0 var(--ink),2px 3px 0 0 var(--shade) !important}
.pxradio label span{font-size:11px !important;color:inherit !important}
.pxradio input[type=radio]{display:none !important}
.pxtext textarea,.pxtext input{background:#fff !important;border:4px solid var(--ink) !important;border-radius:0 !important;font-size:11px !important;color:var(--ink) !important;box-shadow:none !important}
.pxtext label span,.pxtext .label-wrap span{font-size:9px !important;color:var(--ink) !important;background:transparent !important}
button.cook{background:var(--orange) !important;color:#fff !important;font-size:20px !important;padding:22px 18px !important;border:none !important;border-radius:0 !important;
 box-shadow:0 -6px 0 0 var(--ink),0 6px 0 0 var(--ink),-6px 0 0 0 var(--ink),6px 0 0 0 var(--ink),10px 12px 0 0 var(--shade) !important;
 text-shadow:3px 3px 0 var(--orange2);letter-spacing:2px;margin:18px 10px;transition:transform .08s}
button.cook:hover{transform:translateY(-4px);background:#ff9a35 !important}
button.cook:active{transform:translateY(4px)}

/* kitchen scene */
.scene,.plate{padding:18px 16px 20px}
.scene-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px}
.badge{display:flex;align-items:center;gap:8px;background:var(--ink);color:#fff6dd;font-size:10px;padding:8px 12px}
.badge img{width:26px;height:26px}
.rname{font-size:14px}
.tiles{display:flex;flex-wrap:wrap;gap:14px;justify-content:center}
.tile{width:112px;text-align:center;padding:10px 6px 8px;background:#fff;box-shadow:0 -3px 0 0 var(--ink),0 3px 0 0 var(--ink),-3px 0 0 0 var(--ink),3px 0 0 0 var(--ink)}
.tile img{width:78px;height:78px;margin:0 auto 6px}
.tile .n{font-size:8px;line-height:1.7;word-break:break-word}
.tile.missing{background:#ffe3df;animation:pulse 1.1s steps(2) infinite}
.tile.missing .n{color:var(--red)}
.tile .tag{display:inline-block;font-size:7px;background:var(--red);color:#fff;padding:3px 5px;margin-top:4px}
.tile.new{background:#e6ffe9;animation:glow .9s steps(2) infinite}
.tile.new .tag{background:var(--green)}
@keyframes pulse{50%{transform:scale(1.06);background:#ffc9c2}}
@keyframes glow{50%{background:#c6f7cd}}
.note{font-size:9px;text-align:center;margin-top:12px;line-height:1.8;color:var(--red)}

/* chefs and result shelves */
.shelves{display:grid;grid-template-columns:1fr 1fr;gap:6px}
@media(max-width:820px){.shelves{grid-template-columns:1fr}}
.shelf{padding:16px 14px 18px}
.shelf .head{display:flex;align-items:center;gap:14px;margin-bottom:12px}
.chef-svg{display:block;animation:bob 1.2s steps(2) infinite}
.shelf h3{font-size:13px;margin:0 0 6px;line-height:1.4}
.shelf .sub{font-size:8px;line-height:1.7;opacity:.8}
.dish{position:relative;display:flex;align-items:center;gap:12px;background:#fff;padding:8px 10px;margin:10px 4px;
 box-shadow:0 -3px 0 0 var(--ink),0 3px 0 0 var(--ink),-3px 0 0 0 var(--ink),3px 0 0 0 var(--ink);
 animation:pop .45s steps(4) both;transition:transform .1s}
.dish:hover{transform:translateY(-3px)}
.dish img{width:78px;height:78px;flex:none}
.dish .info{flex:1;min-width:0}
.dish .nm{font-size:10px;line-height:1.6;word-break:break-word;margin-bottom:8px}
.bar{height:12px;background:#eadfc2;box-shadow:0 0 0 3px var(--ink)}
.bar i{display:block;height:100%;background:var(--blue);background-image:repeating-linear-gradient(90deg,transparent 0 6px,#0003 6px 8px)}
.pct{font-size:8px;margin-top:7px}
.stamp{position:absolute;right:8px;top:8px;font-size:9px;padding:5px 7px;color:#fff;transform:rotate(7deg);box-shadow:3px 3px 0 var(--shade)}
.dish.ok .stamp{background:var(--green)} .dish.ok .bar i{background:var(--green);background-image:repeating-linear-gradient(90deg,transparent 0 6px,#0003 6px 8px)}
.dish.bad{background:#ffe3df;animation:pop .45s steps(4) both,shake .5s steps(2) .5s 3}
.dish.bad img{filter:saturate(.45)}
.dish.bad .stamp{background:var(--red);font-size:10px}
.dish.bad .bar i{background:var(--red);background-image:repeating-linear-gradient(90deg,transparent 0 6px,#0003 6px 8px)}
@keyframes pop{0%{transform:scale(.2);opacity:0}100%{transform:scale(1);opacity:1}}
@keyframes shake{25%{transform:translateX(-5px)}75%{transform:translateX(5px)}}
.verdict{margin:14px 4px 2px;padding:12px;font-size:10px;line-height:1.8;text-align:center;color:#fff}
.verdict.bad{background:var(--red)} .verdict.good{background:var(--green)} .verdict.neutral{background:#8a7a6a}
.empty{padding:26px 14px;text-align:center;font-size:11px;line-height:2}

/* celebration */
.plate{text-align:center;overflow:hidden}
.plate .big{font-size:22px;margin:18px 0 8px;animation:bob 1s steps(2) infinite}
.plate .big.oops{color:var(--red)}
.plate .small{font-size:10px;line-height:2;max-width:640px;margin:0 auto}
.stars{display:flex;justify-content:space-around}
.stars img{width:34px;height:34px;animation:twinkle 1s steps(2) infinite}
.stars img:nth-child(2n){animation-delay:.3s}.stars img:nth-child(3n){animation-delay:.6s}
@keyframes twinkle{50%{transform:scale(.55) rotate(18deg);opacity:.6}}
.fine{font-size:8px;line-height:2;text-align:center;opacity:.75;margin:14px 20px 26px}
/* Colab dark mode and Gradio themes set pale text; pin every colour */
.pxbox,.pxbox *,.hint,.fine,.empty,.empty *,.plate,.plate *,.tile,.tile *,.dish,.dish *,.shelf,.shelf *{color:var(--ink) !important;opacity:1}
.hint,.fine{color:var(--ink) !important}
.dish .stamp,.verdict,.verdict *,.tile .tag,.tile .tag *,.step,.step *,.badge,.badge *{color:#fff !important}
.hero,.hero *{color:var(--ink) !important}
.step b{color:var(--orange) !important}
.pxradio label.selected,.pxradio label.selected *,.pxradio label:has(input:checked) *{color:#fff !important}
"""


# ----------------------------------------------------------------------------- html builders
def esc(x):
    return html.escape(str(x))


def hero():
    row = "".join(f'<img class="px" src="{sprite_uri(n)}">' for n in ("butter", "egg", "milk", "tomato", "cheese", "chocolate"))
    return (f'{style()}<div class="hero pxbox"><div class="row">{row}</div><h1>PIXEL PANTRY</h1>'
            "<p>Ran out of an ingredient halfway through a recipe? Tell two chefs who you are cooking for. "
            "Both chefs pick the closest stand-in for it. Only one of them knows your diet.</p></div>")


def step(n, text):
    return f'<div class="step"><b>{n}</b> {esc(text)}</div>'


def tiles(ingredients, missing=None, swap=None):
    out = []
    for ing in ingredients:
        if ing == missing and swap:
            out.append(f'<div class="tile new"><img class="px" src="{uri_for(swap)}"><div class="n">{esc(swap)}</div>'
                       '<div class="tag">NEW!</div></div>')
        elif ing == missing:
            out.append(f'<div class="tile missing"><img class="px" src="{sprite_uri("mystery")}">'
                       f'<div class="n">{esc(ing)}</div><div class="tag">RAN OUT</div></div>')
        else:
            out.append(f'<div class="tile"><img class="px" src="{uri_for(ing)}"><div class="n">{esc(ing)}</div></div>')
    return "".join(out)


def scene(recipe_name, ingredients, missing, diet, unknown=()):
    label, icon = DIET_LABEL.get(diet, (diet, "bowl"))
    note = (f'<div class="note">The chefs do not know: {esc(", ".join(unknown))}</div>' if unknown else "")
    return (f'<div class="scene pxbox"><div class="scene-top"><div class="rname">{esc(recipe_name).upper()}</div>'
            f'<div class="badge"><img class="px" src="{sprite_uri(icon)}">COOKING FOR: {esc(label).upper()}</div></div>'
            f'<div class="tiles">{tiles(ingredients, missing)}</div>{note}</div>')


def _dish(row, i, show_stamp, top):
    name, pct, check = row
    bad = check != "ok"
    cls = "bad" if (bad and show_stamp) else ("ok" if show_stamp else "")
    stamp = ('<div class="stamp">NOPE!</div>' if bad else '<div class="stamp">SAFE</div>') if show_stamp else ""
    width = max(6, min(100, float(pct.rstrip("%")) / top * 100)) if top else 6
    return (f'<div class="dish {cls}" style="animation-delay:{i * 0.12:.2f}s"><img class="px" src="{uri_for(name)}">'
            f'<div class="info"><div class="nm">{esc(name)}</div><div class="bar"><i style="width:{width:.0f}%"></i></div>'
            f'<div class="pct">{esc(pct)} match</div></div>{stamp}</div>')


def _shelf(kind, title, sub, rows, diet):
    show = diet != "none"
    top = max((float(r[1].rstrip("%")) for r in rows), default=0)
    dishes = "".join(_dish(r, i, show, top) for i, r in enumerate(rows))
    broken = sum(1 for r in rows if r[2] != "ok")
    if not show:
        verdict = '<div class="verdict neutral">NO DIET SET, NOTHING TO BREAK</div>'
    elif broken:
        verdict = f'<div class="verdict bad">BROKE THE DIET {broken} OUT OF {len(rows)} TIMES!</div>'
    else:
        verdict = f'<div class="verdict good">{len(rows)} OUT OF {len(rows)} SAFE!</div>'
    return (f'<div class="shelf pxbox"><div class="head">{chef_svg(kind)}<div><h3>{esc(title)}</h3>'
            f'<div class="sub">{esc(sub)}</div></div></div>{dishes}{verdict}</div>')


def results(improved_rows, baseline_rows, diet):
    return ('<div class="shelves">'
            + _shelf("classic", "CHEF CLASSIC", "Picks a close stand-in. Has never heard of diets.", baseline_rows, diet)
            + _shelf("safe", "CHEF SAFE", "Picks a close stand-in and avoids food your diet forbids.", improved_rows, diet)
            + "</div>")


def empty(text):
    return f'<div class="empty pxbox">{esc(text)}</div>'


def plate(recipe_name, ingredients, missing, swap, is_bad, diet):
    label = DIET_LABEL.get(diet, (diet, ""))[0]
    stars = "".join(f'<img class="px" src="{sprite_uri("star")}">' for _ in range(7))
    if is_bad:
        big = '<div class="big oops">OH NO!</div>'
        small = (f"{esc(swap)} is on the {esc(label).lower()} no-go list. That is the kind of mistake the plain "
                 "model makes. Pick another swap.")
        stars = ""
    else:
        big = '<div class="big">DINNER SAVED!</div>'
        extra = f" It passes the {esc(label).lower()} rules." if diet != "none" else ""
        small = f"{esc(missing)} swapped for {esc(swap)}.{extra}"
    return (f'<div class="plate pxbox"><div class="stars">{stars}</div><div class="rname">{esc(recipe_name).upper()}</div>'
            f'<div class="tiles" style="margin-top:12px">{tiles(ingredients, missing, swap)}</div>{big}'
            f'<div class="small">{small}</div></div>')


def footer():
    return ('<div class="fine">Cooking-fun demo, not allergy or medical advice. Diet rules are keyword lists and can be wrong, '
            "so always read labels. Food sprites are made from Noto Color Emoji. Font: Press Start 2P.</div>")
