import base64
import html
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

# =========================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# =========================================================
st.set_page_config(
    page_title="Jaipur House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "asset"
MODEL_PATH = BASE_DIR / "jaipur_house_price_model.pkl"

PROPERTY_IMAGES = {
    "Apartment": ASSET_DIR / "apartment.png",
    "Independent House": ASSET_DIR / "house.png",
    "Villa": ASSET_DIR / "villa.png",
}
PROPERTY_NOTES = {
    "Apartment": "A flat in a shared building",
    "Independent House": "A standalone home on its own plot",
    "Villa": "A larger home with more open space",
}
LOCALITIES = ["Vaishali Nagar", "Mansarovar", "Jagatpura",
              "Malviya Nagar", "Tonk Road", "Ajmer Road"]

# =========================================================
# 2. ICONS (Lucide-style, embedded so nothing can break offline)
# =========================================================
ICON_PATHS = {
    "home": '<path d="M3 10.5 12 3l9 7.5V21H3z"/><path d="M9 21v-6h6v6"/>',
    "building": '<rect x="5" y="3" width="14" height="18" rx="1"/><path d="M9 7h1M14 7h1M9 11h1M14 11h1M10 21v-5h4v5"/>',
    "villa": '<path d="M2 21h20M4 21V10l6-5 6 5v11M16 12h4v9M8 21v-5h4v5"/>',
    "pin": '<path d="M12 21s7-6.2 7-11.5a7 7 0 0 0-14 0C5 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/>',
    "area": '<path d="M4 4h16v16H4zM4 9h3M4 14h3M9 20v-3M14 20v-3"/>',
    "bed": '<path d="M3 19V6M3 15h18v4M21 15v-3a3 3 0 0 0-3-3h-7v6"/><circle cx="7" cy="11" r="2"/>',
    "bath": '<path d="M3 12h18v3a5 5 0 0 1-5 5H8a5 5 0 0 1-5-5zM6 12V5a2 2 0 0 1 4 0M7 20l-1 2M17 20l1 2"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M8 3v4M16 3v4M3 10h18"/>',
    "car": '<path d="M4 17v-5l2-5h12l2 5v5zM4 12h16M7 17v2M17 17v2"/>',
    "chart": '<path d="M4 4v16h16M8 16v-4M12 16V8M16 16v-6"/>',
    "bolt": '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
    "shield": '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/><path d="m9 12 2 2 4-4"/>',
    "spark": '<path d="M12 3l2 7 7 2-7 2-2 7-2-7-7-2 7-2z"/>',
    "key": '<circle cx="8" cy="15" r="4"/><path d="m11 12 9-9M16 7l3 3"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5M12 7v5l4 2"/>',
    "rupee": '<path d="M6 4h12M6 9h12M6 4h3a5 5 0 0 1 0 10H6l9 7"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5M4 21h16"/>',
}


def icon(name, color="#B9A7FF", size=22):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICON_PATHS[name]}</svg>'
    )
    return (f'<img alt="" width="{size}" height="{size}" '
            f'src="data:image/svg+xml;utf8,{quote(svg)}">')


# =========================================================
# 3. IMAGE HELPERS
# =========================================================
@st.cache_data(show_spinner=False)
def encode_image(path_text, max_width, modified):
    """Return a compressed data URI so large PNG files do not slow the page."""
    with Image.open(path_text) as source:
        image = source.convert("RGBA")
    image.thumbnail((max_width, max_width))
    canvas = Image.new("RGBA", image.size, "#E9E7FB")
    canvas.alpha_composite(image)
    buffer = BytesIO()
    canvas.convert("RGB").save(buffer, "JPEG", quality=86, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def image_css(path, max_width=900):
    """CSS background value. Falls back to a gradient if the file is missing."""
    if path.exists():
        return f"url('{encode_image(str(path), max_width, path.stat().st_mtime)}')"
    return "linear-gradient(135deg,#2F6BFF,#5B2BC4)"


def skyline():
    """An original Pink City style skyline: arched facades, domes and flags."""
    parts = []
    heights = [46, 70, 56, 92, 120, 148, 120, 92, 60, 76, 50, 66]
    for i, h in enumerate(heights):
        x, top = i * 100, 180 - h
        parts.append(f'<path fill="url(#g)" d="M{x + 6} 180V{top}h88V180z"/>')
        parts.append(f'<path fill="url(#g)" d="M{x + 22} {top}q0-26 28-34q28 8 28 34z"/>')
        parts.append(f'<path stroke="#FFC76B" stroke-width="2" d="M{x + 50} {top - 34}v-14"/>')
        parts.append(f'<path fill="#FF7AC6" d="M{x + 50} {top - 48}l16 5-16 5z"/>')
        for y in range(top + 12, 160, 30):
            for wx in (x + 18, x + 44, x + 70):
                parts.append(f'<path fill="#FFD98A" opacity=".75" d="M{wx} {y + 18}v-11q6-11 12 0v11z"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 180" '
           'preserveAspectRatio="xMidYMax slice"><defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
           '<stop stop-color="#8B5CF6"/><stop offset="1" stop-color="#241A5C"/></linearGradient></defs>'
           + "".join(parts) + "</svg>")
    return "data:image/svg+xml;utf8," + quote(svg)


# =========================================================
# 4. DESIGN SYSTEM
# =========================================================
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Sora:wght@600;700&display=swap');
:root{--navy:#0E1540;--purple:#5B2BC4;--blue:#2F6BFF;--lavender:#CFC6FF;
 --paper:#F5F6FC;--line:#E1E3F3;--ink:#141A3D;--muted:#59618A;
 --shadow:0 14px 36px rgba(31,27,92,.10);}
html{scroll-behavior:smooth;}
.stApp{background:radial-gradient(900px 500px at 100% 10%,rgba(91,43,196,.09),transparent 65%),
 radial-gradient(700px 500px at 0% 60%,rgba(47,107,255,.08),transparent 65%),var(--paper);}
.stApp,.stApp p,.stApp label,.stApp button,.stApp input{font-family:'Manrope',sans-serif;}
.stApp h1,.stApp h2,.stApp h3{font-family:'Sora',sans-serif;color:var(--ink);letter-spacing:-.02em;}
header[data-testid="stHeader"],#MainMenu,footer{display:none;}
.block-container{max-width:1180px;padding:1.2rem 1.4rem 2rem;}

/* Screenshot-inspired top navigation and split hero */
.nav{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;
 margin:8px 0 34px;padding:16px 26px;border:1px solid rgba(160,171,255,.22);
 border-radius:23px;background:linear-gradient(110deg,rgba(17,25,57,.82),rgba(19,18,49,.82));
 box-shadow:0 12px 35px rgba(0,0,0,.16);backdrop-filter:blur(16px);}
.brand{display:flex;align-items:center;gap:14px;font:800 1.12rem 'Sora',sans-serif;color:#fff;}
.brand-mark{width:48px;height:48px;border-radius:15px;display:grid;place-items:center;
 background:linear-gradient(145deg,#347BFF,#8052E8);box-shadow:0 7px 22px #624ce866;}
.nav-badge{display:flex;align-items:center;gap:9px;padding:11px 18px;border:1px solid #8d83ef66;
 border-radius:30px;background:linear-gradient(110deg,#252653,#30275f);color:#DCD9FF;font-size:.86rem;font-weight:800;}
.nav-badge span{color:#FFB45F;font-size:1rem;}
.nav-links{display:none;}

.hero{position:relative;display:grid;grid-template-columns:1fr 1.03fr;align-items:center;gap:48px;
 min-height:430px;padding:0 0 10px;overflow:hidden;}
.hero-copy{position:relative;max-width:650px;animation:rise .9s ease both;}
.hero-kicker{display:inline-flex;align-items:center;gap:8px;margin-bottom:22px;padding:11px 17px;
 border:1px solid #26c5d366;border-radius:30px;background:linear-gradient(100deg,#123044aa,#20214aaa);
 color:#9DECF2;font-size:.83rem;font-weight:900;letter-spacing:.08em;text-transform:uppercase;}
.stApp .hero h1{color:#fff;font-size:clamp(2.8rem,5vw,4.65rem);font-weight:800;line-height:1.08;
 letter-spacing:-.055em;padding:0;margin:0 0 20px;}
.hero-gradient{background:linear-gradient(95deg,#5CA4FF 0%,#A18BFF 48%,#25D0E8 100%);
 -webkit-background-clip:text;background-clip:text;color:transparent;}
.hero-gradient-alt{background:linear-gradient(95deg,#27D1E6,#A66CFF 80%);
 -webkit-background-clip:text;background-clip:text;color:transparent;}
.stApp .hero p{color:#AEB8D7;font-size:1.08rem;line-height:1.9;max-width:610px;margin-bottom:0;}
.hero-visual{height:390px;min-height:300px;position:relative;overflow:hidden;border-radius:24px;
 border:1px solid rgba(194,190,255,.25);box-shadow:0 25px 65px rgba(0,0,0,.38);animation:rise 1.1s ease both;}
.hero-bg{position:absolute;inset:0;background-size:cover;background-position:center;animation:drift 18s ease-out both;
 transition:transform .8s ease;}
.hero-visual:hover .hero-bg{transform:scale(1.045);}
.hero-visual:after{content:"";position:absolute;inset:0;pointer-events:none;
 background:linear-gradient(0deg,rgba(8,12,31,.24),transparent 42%);}
@media(max-width:850px){.hero{grid-template-columns:1fr;gap:28px;}.hero-visual{height:320px;}.hero-copy{max-width:720px;}}

/* Section headings */
.section{margin:34px 0 6px;scroll-margin-top:16px;}
.stApp .section h2{font-size:clamp(1.45rem,3vw,2rem);padding:0;margin:0 0 4px;}
.stApp .section p{color:var(--muted);margin:0;}

/* Property cards: the arched top echoes a Jaipur jharokha window */
.pcard{background:#fff;border:2px solid var(--line);border-radius:120px 120px 20px 20px;padding:9px 9px 12px;
 text-align:center;box-shadow:var(--shadow);transition:transform .3s,border-color .3s,box-shadow .3s;}
.pcard:hover{transform:translateY(-5px);border-color:var(--lavender);}
.pcard.on{border-color:var(--purple);box-shadow:0 0 0 4px rgba(91,43,196,.16),var(--shadow);animation:pop .4s ease;}
.pimg{height:190px;border-radius:110px 110px 12px 12px;overflow:hidden;}
.pimg div{height:100%;background-size:cover;background-position:center;transition:transform .5s;}
.pcard:hover .pimg div{transform:scale(1.07);}
.pname{display:flex;gap:8px;justify-content:center;align-items:center;margin-top:12px;
 font:700 1.02rem 'Sora',sans-serif;color:var(--ink);}
.pnote{color:var(--muted);font-size:.84rem;margin-top:3px;}

/* Panels and inputs */
.st-key-form_panel,.st-key-result_panel{background:rgba(255,255,255,.82);backdrop-filter:blur(14px);
 border:1px solid #fff;border-radius:24px;padding:24px;box-shadow:var(--shadow);}
div[data-testid="stForm"]{border:0;padding:0;}
.group{display:flex;align-items:center;gap:8px;font-weight:700;color:var(--navy);
 border-bottom:1px solid var(--line);padding-bottom:7px;margin-top:6px;}
div[data-baseweb="select"]>div,div[data-testid="stNumberInputContainer"]{
 border-radius:12px;border:1px solid var(--line);background:#fff;}
div[data-testid="stRadio"] [role="radiogroup"]{gap:7px;}

/* Buttons */
.stButton button,.stDownloadButton button{border-radius:12px;font-weight:700;transition:transform .2s,box-shadow .2s;}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-2px);}
.stFormSubmitButton button{min-height:56px;border:0;border-radius:14px;color:#fff;
 background:linear-gradient(100deg,var(--blue),var(--purple),var(--blue));background-size:220% 100%;
 animation:shift 6s ease infinite alternate;box-shadow:0 12px 26px rgba(91,43,196,.35);transition:transform .2s;}
.stFormSubmitButton button:hover{transform:translateY(-3px);color:#fff;}
.stFormSubmitButton button p{font-weight:700;font-size:1.02rem;}
button:focus-visible,a:focus-visible{outline:3px solid var(--blue)!important;outline-offset:3px;}

/* Result */
.price-card{position:relative;overflow:hidden;text-align:center;color:#fff;padding:46px 18px 28px;
 border-radius:150px 150px 22px 22px;background:linear-gradient(150deg,var(--navy),#2B2A8F 45%,var(--purple));}
.price-card .lbl{color:var(--lavender);font-weight:600;}
.price{font:700 clamp(2rem,4.5vw,3rem) 'Sora',sans-serif;margin:8px 0;animation:reveal .9s ease both;}
.price-card .sub{color:#E4E0FF;font-size:.9rem;line-height:1.7;}
.confetti{position:absolute;top:-14px;width:8px;height:13px;border-radius:2px;opacity:0;
 animation:fall 2.4s ease-in forwards;}
.chips{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:12px;}
.chip{display:flex;gap:10px;align-items:center;background:#fff;border:1px solid var(--line);
 border-radius:14px;padding:11px;animation:rise .5s ease both;}
.chip b{display:block;color:var(--ink);font-size:.93rem;overflow-wrap:anywhere;}
.chip small{color:var(--muted);}
.chip:last-child:nth-child(odd){grid-column:1/-1;}
.empty{text-align:center;color:var(--muted);padding:70px 20px;border:2px dashed var(--lavender);
 border-radius:150px 150px 22px 22px;}
.empty b{display:block;color:var(--ink);margin:12px 0 4px;font-size:1.05rem;}
.note{margin-top:12px;padding:13px 15px;border-radius:13px;background:#FFF6E0;border:1px solid #F1D38A;
 color:#664A06;font-size:.86rem;line-height:1.6;}

.foot{margin-top:40px;border-radius:24px;padding:28px;text-align:center;color:var(--lavender);
 background:linear-gradient(120deg,var(--navy),#2B1E73);line-height:1.8;font-size:.9rem;}
.foot strong{display:block;color:#fff;font:700 1.15rem 'Sora',sans-serif;}

@keyframes rise{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes drift{from{transform:scale(1.1)}to{transform:scale(1)}}
@keyframes shift{from{background-position:0% 50%}to{background-position:100% 50%}}
@keyframes pop{50%{transform:scale(1.035)}}
@keyframes reveal{from{opacity:0;filter:blur(12px);transform:scale(.8)}to{opacity:1;filter:blur(0);transform:none}}
@keyframes fall{0%{opacity:1;transform:translateY(0) rotate(0)}100%{opacity:0;transform:translateY(300px) rotate(540deg)}}

@media(max-width:700px){
 .block-container{padding:.8rem .8rem 1.5rem;}
 .nav-links{display:none;}
 .nav{padding:13px 15px;margin-bottom:26px;border-radius:18px;}
 .brand{font-size:.92rem;gap:10px;}.brand-mark{width:42px;height:42px;}
 .nav-badge{font-size:.72rem;padding:9px 12px;}
 .hero{padding:0;min-height:0;gap:24px;}
 .stApp .hero h1{font-size:clamp(2.35rem,10vw,3.5rem);}
 .hero-visual{height:260px;border-radius:18px;}
 .pcard{border-radius:80px 80px 18px 18px;}
 .pimg{height:150px;border-radius:72px 72px 10px 10px;}
 .st-key-form_panel,.st-key-result_panel{padding:16px;}
}

/* PREMIUM MIDNIGHT BLUE + PURPLE THEME */
:root{
 --navy:#0A1030;--purple:#8B5CF6;--blue:#4385FF;--lavender:#CDBEFF;
 --paper:#080B1B;--line:rgba(174,180,255,.17);--ink:#F4F3FF;--muted:#A7ACCC;
 --shadow:0 18px 48px rgba(0,0,0,.32);
}
.stApp{
 background:radial-gradient(850px 550px at 95% 5%,rgba(139,92,246,.20),transparent 65%),
 radial-gradient(750px 550px at 0% 55%,rgba(67,133,255,.17),transparent 65%),
 linear-gradient(135deg,#070A18,#0B1027 58%,#100B27);color:var(--ink);
}
.stApp:before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
 background:radial-gradient(circle at 20% 20%,rgba(73,132,255,.07),transparent 25%),
 radial-gradient(circle at 80% 70%,rgba(161,91,255,.08),transparent 27%);
 animation:ambient 14s ease-in-out infinite alternate;}
.block-container{max-width:1240px;position:relative;z-index:1;}
.stApp h1,.stApp h2,.stApp h3{color:#F4F3FF;}
[data-testid="stMarkdownContainer"] p{color:#AEB4D6;}
.brand{color:#fff}
.section h2{background:linear-gradient(90deg,#fff,#BDAEFF 55%,#75D9FF);
 -webkit-background-clip:text;background-clip:text;color:transparent!important;}
.section p{color:#A7ACCC!important;}
.pcard{background:linear-gradient(145deg,#1B2244,#11172F);
 border-color:rgba(174,180,255,.17);color:#F4F3FF;}
.pname,.chip b,.empty b{color:#F4F3FF;}
.pnote,.chip small{color:#AEB4D6;}
.pcard:hover{border-color:#8B75F8;box-shadow:0 18px 45px #5436bd38;}
.st-key-form_panel,.st-key-result_panel{
 background:linear-gradient(145deg,rgba(24,30,60,.96),rgba(14,19,42,.97));
 border:1px solid rgba(174,180,255,.17);box-shadow:0 18px 48px rgba(0,0,0,.32);}
.group{color:#D8D0FF;border-color:rgba(174,180,255,.17);}
.stApp label{color:#D9DCF5!important;}
div[data-baseweb="select"]>div,div[data-testid="stNumberInputContainer"]{
 background:#151B38;border:1px solid #343C68;color:#fff;}
div[data-baseweb="select"] *{color:#F4F3FF!important;}
div[data-testid="stNumberInputContainer"] input{color:#fff!important;}
div[data-testid="stRadio"] [role="radiogroup"] label{background:#171E3D;border:1px solid #343C68;border-radius:10px;padding:5px 10px;}
.stFormSubmitButton button{
 background:linear-gradient(105deg,#347BFF,#7448E8,#B05CEB,#347BFF)!important;
 background-size:260% 100%!important;animation:gradientFlow 6s ease infinite;
 box-shadow:0 12px 30px #6548dc55;border:0!important;color:#fff!important;}
.stFormSubmitButton button:hover{transform:translateY(-4px) scale(1.01);box-shadow:0 16px 35px #6548dc77;}
.price-card{border:1px solid #B7A3FF66;
 background:radial-gradient(circle at 50% -20%,#7755DB,transparent 55%),linear-gradient(145deg,#101943,#28216D 55%,#542D9C);
 box-shadow:0 18px 45px #09091f88;}
.price{background:linear-gradient(90deg,#fff,#D4C7FF,#8BE5FF);
 -webkit-background-clip:text;background-clip:text;color:transparent;}
.chip{background:#171E3D;border-color:rgba(174,180,255,.17);transition:transform .2s,border-color .2s;}
.chip:hover{transform:translateY(-3px);border-color:#8B75F8;}
.chip b{color:#F5F3FF;}
.empty{background:linear-gradient(145deg,#171E3D,#10162F);border-color:#7165B9;color:#B7BBDD;}
.note{background:#28213A;border-color:#806A3B;color:#F3DFA8;}
.foot{background:linear-gradient(120deg,#0D1534,#2B1D61);border:1px solid rgba(174,180,255,.17);color:#BDBBE5;}
.foot strong{color:#fff;}
@keyframes ambient{from{transform:translate3d(-1%,0,0) scale(1)}to{transform:translate3d(1%,1%,0) scale(1.04)}}
@keyframes gradientFlow{0%{background-position:0% 50%}100%{background-position:100% 50%}}
@keyframes shine{0%,55%{left:-40%}100%{left:140%}}
.price-card:after{content:"";position:absolute;inset:-60% auto -60% -30%;width:35%;
 transform:rotate(25deg);background:linear-gradient(90deg,transparent,#ffffff18,transparent);
 animation:shine 5s ease-in-out infinite;}
@media(max-width:700px){.chips{grid-template-columns:1fr;}}

/* COLOUR, PHOTOS AND MOTION */
.stApp .section{margin-top:44px;}
.stApp .section h2{background:none;color:#fff!important;}
.section h2 .badge{width:46px;height:46px;display:inline-grid;vertical-align:middle;margin-right:12px;place-items:center;border-radius:14px;
 background:linear-gradient(145deg,#347BFF,#8052E8);box-shadow:0 0 0 0 #8B5CF688;animation:pulse 2.6s infinite;}
.section h2 .word{background:linear-gradient(90deg,var(--c1),var(--c2),var(--c3),var(--c1));background-size:300% 100%;
 -webkit-background-clip:text;background-clip:text;color:transparent;animation:flow 7s linear infinite;}
#properties{--c1:#5CD6FF;--c2:#A18BFF;--c3:#FF7AC6;}
#estimator{--c1:#FFC76B;--c2:#FF7AC6;--c3:#A18BFF;}
#history{--c1:#6EF3B8;--c2:#5CD6FF;--c3:#A18BFF;}
.hero-gradient,.hero-gradient-alt{background-size:250% 100%;animation:flow 5s linear infinite;
 background-image:linear-gradient(90deg,#5CA4FF,#A18BFF,#FF7AC6,#FFC76B,#25D0E8,#5CA4FF);}
.stApp .hero h1{color:#fff;}
.brand{background:linear-gradient(90deg,#fff,#8BE5FF,#D4A5FF,#fff);background-size:300% 100%;
 -webkit-background-clip:text;background-clip:text;animation:flow 8s linear infinite;}
.brand{color:transparent;}
.brand-mark{animation:bob 3.5s ease-in-out infinite;}
.nav-badge span{display:inline-block;animation:zap 1.8s ease-in-out infinite;}

/* Floating photos and icons over the hero */
.hero-visual{height:410px;}
.float{position:absolute;z-index:2;animation:bob 5s ease-in-out infinite;}
.orb{width:48px;height:48px;border-radius:50%;display:grid;place-items:center;background:#fff;box-shadow:0 0 28px #A18BFF;}
.orb.one{top:18px;left:18px;animation-delay:-1s;}
.orb.two{top:52px;right:22px;animation-delay:-3s;}

/* Colour and motion on the existing pieces */
.pcard{animation:rise .8s ease both;}
.pcard.on{animation:glow 2.4s ease-in-out infinite;}
.pname{color:#8BE5FF!important;}
.pname img{animation:bob 3s ease-in-out infinite;}
.group{color:#8BE5FF;}
.group img{animation:bob 3s ease-in-out infinite;}
.stApp [data-testid="stWidgetLabel"] p{color:#D4C7FF;font-weight:700;}
.price{background-image:linear-gradient(90deg,#FFD98A,#FF9AD2,#8BE5FF,#FFD98A);background-size:300% 100%;
 animation:reveal .9s ease both,flow 5s linear 1s infinite;}
.chip:nth-child(3n+1) b{color:#8BE5FF;}
.chip:nth-child(3n+2) b{color:#FFC76B;}
.chip:nth-child(3n) b{color:#FF9AD2;}
.chip:nth-child(2){animation-delay:.08s;}.chip:nth-child(3){animation-delay:.16s;}
.chip:nth-child(4){animation-delay:.24s;}.chip:nth-child(5){animation-delay:.32s;}
.chip:nth-child(6){animation-delay:.40s;}.chip:nth-child(7){animation-delay:.48s;}
.empty img{animation:bob 3s ease-in-out infinite;}

/* Readable buttons on the dark background */
.stApp button [data-testid="stMarkdownContainer"] p{color:inherit;}
.stButton button[kind="secondary"],.stDownloadButton button{background:#171E3D;color:#E6E2FF;border:1px solid #4A55A0;}
.stButton button[kind="secondary"]:hover,.stDownloadButton button:hover{border-color:#8B75F8;color:#fff;}
.stButton button[kind="primary"]{color:#fff;background:linear-gradient(105deg,#347BFF,#8052E8);border:0;}

[data-testid="stHeaderActionElements"]{display:none;}

/* Skyline footer */
.city{position:relative;height:200px;margin-top:46px;overflow:hidden;border-radius:24px 24px 0 0;
 background:linear-gradient(180deg,#0D1534,#3A2470);}
.city .sky{position:absolute;inset:20px 0 0;background-size:cover;background-position:center bottom;}
.city .sun{position:absolute;left:12%;top:22px;width:54px;height:54px;border-radius:50%;
 background:linear-gradient(#FFE29A,#FF8FB1);box-shadow:0 0 40px #FFB36B;animation:bob 6s ease-in-out infinite;}
.city .star{position:absolute;width:4px;height:4px;border-radius:50%;background:#fff;animation:twinkle 2s ease-in-out infinite;}
.stApp .foot{margin-top:0;border-radius:0 0 24px 24px;}
.foot strong{background:linear-gradient(90deg,#FFD98A,#FF9AD2,#8BE5FF);-webkit-background-clip:text;
 background-clip:text;color:transparent;}

@keyframes flow{to{background-position:300% 50%}}
@keyframes bob{50%{translate:0 -9px}}
@keyframes pulse{70%{box-shadow:0 0 0 13px #8B5CF600}100%{box-shadow:0 0 0 0 #8B5CF600}}
@keyframes zap{50%{transform:scale(1.35) rotate(12deg)}}
@keyframes glow{50%{box-shadow:0 0 0 5px #8B5CF655,0 0 38px #8B5CF6aa}}
@keyframes twinkle{50%{opacity:.2;transform:scale(.6)}}
@media(max-width:700px){
 .hero-visual{height:300px;}
 .orb{width:38px;height:38px;}
 .shot{width:200px;height:120px;}
}
@media(prefers-reduced-motion:reduce){
 *,*::before,*::after{animation:none!important;transition:none!important;}
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

# =========================================================
# 5. LOAD YOUR TRAINED PIPELINE
# =========================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.info(
        "Keep jaipur_house_price_model.pkl in the same folder as app.py. "
        "Also check that the scikit-learn version matches the one used in Colab."
    )
    st.stop()

# =========================================================
# 6. SESSION STATE AND SMALL HELPERS
# =========================================================
st.session_state.setdefault("prediction_history", [])
st.session_state.setdefault("prediction", None)
st.session_state.setdefault("property_details", None)
st.session_state.setdefault("property_type", "Independent House")


def select_property(name):
    st.session_state.property_type = name


def indian_number(value):
    """1234567 -> 12,34,567"""
    digits = str(int(round(value)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(groups + [tail])


def headline_price(lakhs):
    if lakhs >= 100:
        return f"₹{lakhs / 100:,.2f} Crore"
    return f"₹{lakhs:,.2f} Lakh"


def section(title, subtitle, anchor, icon_name):
    st.markdown(
        f'<div class="section" id="{anchor}"><h2><span class="badge">{icon(icon_name, "#FFFFFF", 24)}</span>'
        f'<span class="word">{title}</span></h2><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def group(title, icon_name):
    st.markdown(f'<div class="group">{icon(icon_name, size=19)}{title}</div>',
                unsafe_allow_html=True)


# =========================================================
# 7. NAVIGATION AND HERO
# =========================================================
hero_image = image_css(PROPERTY_IMAGES["Villa"], 1600)
st.markdown(
    f"""
<div class="nav">
<div class="brand"><span class="brand-mark">{icon("home", "#FFFFFF", 23)}</span>Jaipur House Price Prediction</div>
<div class="nav-badge"><span>⚡</span> Machine Learning Powered</div>
</div>
<div class="hero">
<div class="hero-copy">
<div class="hero-kicker">●&nbsp; Smart Property Price Estimation</div>
<h1>Discover Your<br>Home's <span class="hero-gradient">Estimated</span><br><span class="hero-gradient-alt">Value</span></h1>
<p>Explore properties in Jaipur and estimate their prices using a machine learning model. Enter a few property details and receive an instant educational price estimate.</p>
</div>
<div class="hero-visual"><div class="hero-bg" style="background-image:{hero_image}"></div>
<span class="float orb one">{icon("key", "#5B2BC4")}</span><span class="float orb two">{icon("spark", "#5B2BC4")}</span>
</div>
</div>
""",
    unsafe_allow_html=True,
)

# =========================================================
# 8. PROPERTY SELECTION
# =========================================================
section("Choose your property type", "Your choice is used in the price estimate.", "properties", "key")

type_icons = {"Apartment": "building", "Independent House": "home", "Villa": "villa"}
for column, (name, path) in zip(st.columns(3, gap="medium"), PROPERTY_IMAGES.items()):
    with column:
        selected = st.session_state.property_type == name
        st.markdown(
            f'<div class="pcard {"on" if selected else ""}">'
            f'<div class="pimg"><div style="background-image:{image_css(path)}"></div></div>'
            f'<div class="pname">{icon(type_icons[name])}{name}</div>'
            f'<div class="pnote">{PROPERTY_NOTES[name]}</div></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Selected" if selected else f"Select {name}",
            key=f"pick_{name}",
            icon=":material/check_circle:" if selected else None,
            type="primary" if selected else "secondary",
            on_click=select_property,
            args=(name,),
            width="stretch",
        )

property_type = st.session_state.property_type

# =========================================================
# 9. PREDICTION FORM
# =========================================================
section("Property details", "Enter the details, then predict the price.", "estimator", "rupee")
input_col, result_col = st.columns([1.1, 1], gap="medium")

with input_col:
    with st.container(key="form_panel"):
        with st.form("jaipur_property_form"):
            group("Location and size", "pin")
            left, right = st.columns(2)
            locality = left.selectbox(":material/location_on: Locality", LOCALITIES)
            area = right.number_input(
                ":material/square_foot: Area (sq. ft.)",
                min_value=450, max_value=5000, value=1200, step=50,
            )

            group("Rooms", "bed")
            bhk = st.radio(":material/bed: BHK", [1, 2, 3, 4, 5], index=2, horizontal=True)
            bathrooms = st.radio(":material/bathtub: Bathrooms", [1, 2, 3, 4, 5],
                                 index=1, horizontal=True)

            group("Age and parking", "calendar")
            left, right = st.columns(2)
            age = left.number_input(
                ":material/calendar_month: Property age (years)",
                min_value=0, max_value=50, value=5, step=1,
            )
            parking = right.radio(":material/directions_car: Parking available",
                                  ["Yes", "No"], horizontal=True)

            submitted = st.form_submit_button("Predict Property Price", width="stretch")

# Run the prediction before the result panel and history are drawn
celebrate = False
if submitted:
    input_data = pd.DataFrame(
        {
            "Locality": [locality],
            "Property_Type": [property_type],
            "Area_sqft": [area],
            "BHK": [bhk],
            "Bathrooms": [bathrooms],
            "Age_Years": [age],
            "Parking": [parking],
        }
    )
    try:
        with result_col, st.spinner("Calculating your estimate..."):
            time.sleep(0.7)
            prediction = float(model.predict(input_data)[0])

        if prediction < 0:
            st.warning("The model returned a negative estimate. Please review the details.")
        else:
            st.session_state.prediction = prediction
            st.session_state.property_details = input_data.copy()
            st.session_state.prediction_history.insert(
                0,
                {
                    "Estimated Price (Lakh)": round(prediction, 2),
                    "Locality": locality,
                    "Property Type": property_type,
                    "Area (Sqft)": area,
                    "BHK": bhk,
                    "Bathrooms": bathrooms,
                },
            )
            st.session_state.prediction_history = st.session_state.prediction_history[:10]
            celebrate = True
            st.toast("Price estimate ready", icon="🎉")
            st.balloons()
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

# =========================================================
# 10. PREDICTION RESULT
# =========================================================
with result_col:
    with st.container(key="result_panel"):
        if st.session_state.prediction is None:
            st.markdown(
                f'<div class="empty">{icon("chart", size=46)}<b>Your estimate will appear here</b>'
                "Fill in the details and select Predict Property Price.</div>",
                unsafe_allow_html=True,
            )
        else:
            details = st.session_state.property_details.iloc[0]
            prediction = st.session_state.prediction
            per_sqft = prediction * 100000 / max(float(details["Area_sqft"]), 1)

            confetti = ""
            if celebrate:
                colors = ["#FFFFFF", "#CFC6FF", "#2F6BFF", "#8EE7FF", "#FFD66B"]
                confetti = "".join(
                    f'<i class="confetti" style="left:{(i * 37) % 100}%;'
                    f'background:{colors[i % 5]};animation-delay:{(i % 8) * 0.12:.2f}s"></i>'
                    for i in range(32)
                )

            st.markdown(
                f'<div class="price-card">{confetti}'
                '<div class="lbl">✨ Estimated property price ✨</div>'
                f'<div class="price">{headline_price(prediction)}</div>'
                f'<div class="sub">₹{indian_number(prediction * 100000)}<br>'
                f"About ₹{indian_number(per_sqft)} per sq. ft.</div></div>",
                unsafe_allow_html=True,
            )

            summary = [
                ("pin", "Locality", details["Locality"]),
                (type_icons[details["Property_Type"]], "Property type", details["Property_Type"]),
                ("area", "Area", f"{indian_number(details['Area_sqft'])} sq. ft."),
                ("bed", "BHK", int(details["BHK"])),
                ("bath", "Bathrooms", int(details["Bathrooms"])),
                ("calendar", "Age", f"{int(details['Age_Years'])} years"),
                ("car", "Parking", details["Parking"]),
            ]
            chips = "".join(
                f'<div class="chip">{icon(name)}<div><small>{label}</small>'
                f"<b>{html.escape(str(value))}</b></div></div>"
                for name, label, value in summary
            )
            st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="note">This is a model estimate, not an official property valuation. '
            "The model was trained on a synthetic educational dataset.</div>",
            unsafe_allow_html=True,
        )

# =========================================================
# 11. PREDICTION HISTORY
# =========================================================
section("Prediction history", "Your 10 most recent estimates from this session.", "history", "history")
if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)
    st.dataframe(history_df, hide_index=True, width="stretch")
    st.download_button(
        "Download history as CSV",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="jaipur_house_prediction_history.csv",
        mime="text/csv",
        icon=":material/download:",
    )
else:
    st.info("No estimates yet. Your predictions will be listed here, ready to download.")

# =========================================================
# 12. FOOTER
# =========================================================
st.markdown(
    f'<div class="city"><span class="sun"></span>'
    + "".join(f'<i class="star" style="left:{(i * 29) % 97}%;top:{(i * 17) % 60 + 8}px;'
              f'animation-delay:{i * 0.23:.2f}s"></i>' for i in range(22))
    + f'<div class="sky" style="background-image:url(&quot;{skyline()}&quot;)"></div></div>'
    '<div class="foot"><strong>Jaipur House Price Prediction</strong>'
    "Built with Python, pandas, scikit-learn and Streamlit<br>"
    "A machine learning project for educational use</div>",
    unsafe_allow_html=True,
)
