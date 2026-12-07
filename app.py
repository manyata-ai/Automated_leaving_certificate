import os
import html
import importlib.util
import streamlit as st
from PIL import Image

import pipeline
import lc_docx

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("LC_MODEL", os.path.join(BASE, "models", "best.pt"))
def _why_not_ready():
    miss = [m for m in ("easyocr", "cv2") if not importlib.util.find_spec(m)]
    if miss:
        return "पॅकेज इन्स्टॉल नाहीत: " + ", ".join(miss)
    return ""
# best.pt is OPTIONAL: if present (and ultralytics installed) it is used, otherwise labels are read by OCR
USE_YOLO = os.path.exists(MODEL_PATH) and importlib.util.find_spec("ultralytics") is not None
AI_REASON = _why_not_ready()
AI_READY = AI_REASON == ""

st.set_page_config(page_title="LC स्मार्ट सहाय्यक", page_icon="🎓", layout="wide",
                   initial_sidebar_state="collapsed")


def H(s):
    """Join lines so Streamlit's markdown does not treat indented HTML as code."""
    return "".join(line.strip() for line in s.splitlines())


def esc(s):
    return html.escape(str(s)).replace("\n", "<br>")


# ------------------------------------------------------------------ styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"] { font-family:'Noto Sans Devanagari','Inter','Mangal','Segoe UI',sans-serif; }
.stApp { background: linear-gradient(180deg,#E9EEF7 0%,#F5F7FB 45%); }
.block-container { padding-top:1.1rem; padding-bottom:3rem; max-width:1280px; }
#MainMenu, footer { visibility:hidden; }

.hero { background:linear-gradient(110deg,#0B2545 0%,#13315C 55%,#1F4E8C 100%); color:#fff;
  border-radius:18px; padding:22px 28px; display:flex; justify-content:space-between; align-items:center;
  box-shadow:0 10px 28px rgba(11,37,69,.28); border-bottom:4px solid #E8891D; margin-bottom:18px; }
.hero-left { display:flex; align-items:center; gap:16px; }
.crest { width:54px; height:54px; border-radius:14px; background:rgba(255,255,255,.12);
  display:flex; align-items:center; justify-content:center; font-size:28px; border:1px solid rgba(255,255,255,.25); }
.hero-title { font-size:22px; font-weight:700; letter-spacing:.2px; line-height:1.25; }
.hero-sub { font-size:14px; opacity:.85; margin-top:2px; }
.hero-pill { background:rgba(232,137,29,.18); border:1px solid rgba(232,137,29,.6); color:#FFD9A8;
  padding:7px 14px; border-radius:999px; font-size:12.5px; font-weight:600; white-space:nowrap; }

.stepper { display:flex; gap:10px; margin:2px 0 18px 0; }
.step { flex:1; display:flex; align-items:center; gap:12px; padding:12px 16px; border-radius:14px;
  background:#fff; border:1px solid #DDE3EE; color:#6B778C; }
.step .num { width:30px; height:30px; border-radius:50%; background:#E7EBF3; color:#6B778C;
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:14px; }
.step .lbl { font-weight:600; font-size:14.5px; }
.step.active { background:#0B2545; border-color:#0B2545; color:#fff; box-shadow:0 6px 16px rgba(11,37,69,.22); }
.step.active .num { background:#E8891D; color:#fff; }
.step.done { border-color:#BFE3CB; background:#F1FAF4; color:#1E7B45; }
.step.done .num { background:#2E9E5B; color:#fff; }

[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid #DDE3EE !important;
  border-radius:16px !important; box-shadow:0 2px 10px rgba(20,40,80,.05); }
h3 { color:#0B2545; font-weight:700; }
.card-title { font-size:16.5px; font-weight:700; color:#0B2545; margin-bottom:2px; }
.card-sub { font-size:13px; color:#6B778C; margin-bottom:6px; }

.metric-row { display:flex; gap:12px; margin-bottom:14px; }
.metric { flex:1; background:#fff; border:1px solid #DDE3EE; border-radius:14px; padding:14px 18px; }
.metric .v { font-size:28px; font-weight:700; color:#0B2545; line-height:1.1; }
.metric .t { font-size:12.5px; color:#6B778C; margin-top:4px; font-weight:500; }
.metric.warn .v { color:#C77700; } .metric.bad .v { color:#C62828; } .metric.good .v { color:#1E7B45; }

.banner { border-radius:12px; padding:12px 16px; font-size:14px; margin-bottom:14px; font-weight:500; }
.banner.demo { background:#FFF4E0; border:1px solid #F5C77E; color:#8A5200; }
.banner.ok { background:#EAF7EF; border:1px solid #B7E1C5; color:#1E7B45; }

ol.how { padding-left:20px; margin:6px 0 0 0; color:#34415A; font-size:14.5px; line-height:1.9; }
.tip { background:#F2F6FF; border-left:4px solid #1F4E8C; border-radius:8px; padding:10px 14px;
  font-size:13.5px; color:#34415A; margin-top:12px; }

.stTextInput input { border-radius:10px; border:1px solid #CBD3E1; background:#FBFCFE; }
.stTextInput input:focus { border-color:#E8891D; box-shadow:0 0 0 2px rgba(232,137,29,.2); }
.stTextInput label p { font-size:13.5px; font-weight:600; color:#2B3A55; }

.stButton > button, [data-testid="stDownloadButton"] button, [data-testid^="stBaseButton"] {
  border-radius:12px; font-weight:600; padding:.65rem 1.3rem; }
[data-testid="stBaseButton-primary"], [data-testid="stDownloadButton"] button[kind="primary"],
.stButton > button[kind="primary"] { background:#E8891D; border:none; color:#fff;
  box-shadow:0 6px 14px rgba(232,137,29,.35); }
[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover { background:#D07510; }

.paper { background:#F5EDCF; border:2px solid #3A2F1E; border-radius:6px; padding:22px 24px;
  box-shadow:0 10px 26px rgba(58,47,30,.25); color:#1E1A14; font-family:'Noto Sans Devanagari','Mangal',serif; }
.paper .sn { text-align:center; color:#B01C2E; font-weight:700; font-size:21px; }
.paper .sa { text-align:center; font-size:12px; margin-bottom:2px; }
.paper .st { text-align:center; font-weight:700; font-size:14.5px; margin:4px 0 10px 0; }
.paper table { width:100%; border-collapse:collapse; margin-bottom:8px; }
.paper td { border:1.5px solid #3A2F1E; padding:5px 9px; font-size:13.5px; vertical-align:top; }
.paper td.l { background:#EBDFB5; font-weight:700; width:38%; }
.paper .top td { text-align:center; font-weight:700; font-size:12.5px; background:#F5EDCF; }
.paper .cert { color:#B01C2E; font-weight:700; font-size:12.5px; margin-top:12px; }
.paper .sig { display:flex; justify-content:space-between; margin-top:34px; font-weight:700; font-size:13px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ data
GROUPS = [
    ("🧑‍🎓 विद्यार्थ्याची माहिती", "student_name father_name mother_name gender dob dob_words caste "
     "place_of_birth nationality mother_tongue medium blood_group".split()),
    ("🆔 क्रमांक", "serial_no gr_no roll_no uid_number admission_number".split()),
    ("🏫 शाळेची माहिती", "previous_school admission_date_std class application_date".split()),
    ("📤 शाळा सोडताना भरायची माहिती", "progress conduct leaving_date class_since reason".split()),
    ("📞 संपर्क", "phone_number address".split()),
]
LABELS = {
    "student_name": "विद्यार्थ्याचे पूर्ण नाव", "father_name": "वडिलांचे नाव", "mother_name": "आईचे नाव",
    "gender": "लिंग", "dob": "जन्मतारीख (अंकी)", "dob_words": "जन्मतारीख (अक्षरी)", "caste": "जात",
    "place_of_birth": "जन्मस्थान", "nationality": "राष्ट्रीयत्व", "mother_tongue": "मातृभाषा",
    "medium": "माध्यम", "blood_group": "रक्तगट", "serial_no": "अनुक्रमांक", "gr_no": "जनरल रजि. क्र.",
    "roll_no": "हजेरी क्रमांक", "uid_number": "आधार क्रमांक", "admission_number": "प्रवेश क्रमांक",
    "previous_school": "मागील शाळेचे नाव", "admission_date_std": "प्रवेशाचा दिनांक व इयत्ता",
    "class": "इयत्ता", "application_date": "अर्ज दिनांक", "progress": "प्रगती", "conduct": "वर्तणूक",
    "leaving_date": "शाळा सोडल्याचा दिनांक", "class_since": "कोणत्या इयत्तेत व कधीपासून",
    "reason": "शाळा सोडण्याचे कारण", "phone_number": "पालकांचा मोबाईल", "address": "पूर्ण पत्ता",
}
LONG = {"student_name", "father_name", "mother_name", "dob_words", "previous_school", "class_since",
        "reason", "address", "admission_date_std"}
ALL_FIELDS = [f for _, fs in GROUPS for f in fs]
ICON = {"ok": "🟢", "check": "🟡", "missing": "🔴", "edited": "✅"}

ss = st.session_state
ss.setdefault("step", 1)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ शाळेची माहिती")
    school_name = st.text_input("शाळेचे नाव", value="भारत विद्यालय, पुणे", key="school_name")
    school_addr = st.text_input("पत्ता", value="पुणे, महाराष्ट्र", key="school_addr")
    st.markdown("---")
    if AI_READY:
        st.success("AI मॉडेल तयार आहे ✅")
    else:
        st.warning("डेमो मोड - मॉडेल जोडलेले नाही")
        st.caption("`easyocr` इन्स्टॉल करा.")


@st.cache_resource(show_spinner=False)
def get_reader():
    import easyocr
    return easyocr.Reader(["mr", "en"], gpu=False)


@st.cache_resource(show_spinner=False)
def get_models(path):
    return pipeline.load_models(path)


# ------------------------------------------------------------------ header + stepper
st.markdown(H(f"""
<div class="hero">
  <div class="hero-left">
    <div class="crest">🎓</div>
    <div>
      <div class="hero-title">शाळा सोडल्याचा दाखला · स्मार्ट सहाय्यक</div>
      <div class="hero-sub">{esc(school_name)}</div>
    </div>
  </div>
  <div class="hero-pill">प्रवेश फॉर्म स्कॅन करा → तपासा → दाखला तयार</div>
</div>"""), unsafe_allow_html=True)


def stepper(cur):
    items = [("१", "फॉर्म अपलोड"), ("२", "तपासा व दुरुस्त करा"), ("३", "दाखला डाउनलोड")]
    out = ""
    for i, (n, t) in enumerate(items, 1):
        cls = "active" if i == cur else ("done" if i < cur else "")
        num = "✓" if i < cur else n
        out += f'<div class="step {cls}"><div class="num">{num}</div><div class="lbl">{t}</div></div>'
    st.markdown(f'<div class="stepper">{out}</div>', unsafe_allow_html=True)


stepper(ss.step)

DEMO_BANNER = ('<div class="banner demo">⚠️ <b>AI वाचन बंद आहे:</b> ' + html.escape(AI_REASON) +
               '. फोटोमधून माहिती वाचली गेली नाही — खालील रकाने रिकामे आहेत, स्वतः भरा.</div>')


# ------------------------------------------------------------------ actions
def run_scan(img):
    if AI_READY:
        if USE_YOLO:
            yolo, reader = get_models(MODEL_PATH)
            data, confs, boxes = pipeline.read_form(img, yolo, reader)
        else:
            reader = get_reader()
            data, confs, boxes = pipeline.read_form_ocr(img, reader)
        ss.annotated = pipeline.draw_boxes(img, boxes)
        ss.demo = False
    else:
        data, confs, boxes = {}, {}, []
        ss.annotated = img
        ss.demo = True
    ss.orig, ss.confs = dict(data), confs
    for f in ALL_FIELDS:
        ss[f"f_{f}"] = data.get(f, "")
    ss.step = 2


def status(f):
    cur = (ss.get(f"f_{f}") or "").strip()
    orig = (ss.orig.get(f) or "").strip()
    if cur and cur != orig:
        return "edited", "तुम्ही दुरुस्त केले"
    return pipeline.assess(f, cur, ss.confs.get(f))


def reset_all():
    for k in list(ss.keys()):
        if k not in ("school_name", "school_addr"):
            del ss[k]
    ss.step = 1


# ================================================================== STEP 1
if ss.step == 1:
    if not AI_READY:
        st.markdown(DEMO_BANNER, unsafe_allow_html=True)
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="card-title">प्रवेश अर्जाचा फोटो / स्कॅन निवडा</div>'
                        '<div class="card-sub">JPG किंवा PNG · फॉर्म सरळ, पूर्ण व स्पष्ट दिसला पाहिजे</div>',
                        unsafe_allow_html=True)
            up = st.file_uploader("फाईल निवडा", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if up is not None:
                img = Image.open(up).convert("RGB")
                st.image(img, caption="निवडलेला फॉर्म", width="stretch")
                if st.button("🔍  माहिती वाचा", type="primary", width="stretch"):
                    with st.spinner("फॉर्म वाचत आहे… (थोडा वेळ लागू शकतो)"):
                        run_scan(img)
                    st.rerun()
    with right:
        with st.container(border=True):
            st.markdown('<div class="card-title">कसे वापरावे?</div>', unsafe_allow_html=True)
            st.markdown(H("""
            <ol class="how">
              <li>भरलेल्या प्रवेश अर्जाचा फोटो/स्कॅन अपलोड करा</li>
              <li>सिस्टीम माहिती आपोआप वाचते</li>
              <li>पिवळ्या 🟡 व लाल 🔴 जागा तपासून दुरुस्त करा</li>
              <li>दाखला (Word) डाउनलोड करून प्रिंट काढा</li>
            </ol>
            <div class="tip">💡 फोटो प्रकाशात, सरळ कोनातून घ्या. सावली किंवा वाकडा फोटो टाळा.</div>
            """), unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="card-title">महत्त्वाचे</div>'
                        '<div class="card-sub">सिस्टीम माहिती वाचण्यात मदत करते. दाखला प्रिंट करण्यापूर्वी '
                        'माहिती स्वतः तपासणे व मुख्याध्यापकांची सही आवश्यक आहे.</div>',
                        unsafe_allow_html=True)

# ================================================================== STEP 2
elif ss.step == 2:
    if ss.get("demo"):
        st.markdown(DEMO_BANNER, unsafe_allow_html=True)

    sts = {f: status(f)[0] for f in ALL_FIELDS}
    n_ok = sum(1 for s in sts.values() if s in ("ok", "edited"))
    n_chk = sum(1 for s in sts.values() if s == "check")
    n_mis = sum(1 for s in sts.values() if s == "missing")
    st.markdown(H(f"""
    <div class="metric-row">
      <div class="metric good"><div class="v">{n_ok}/{len(ALL_FIELDS)}</div><div class="t">🟢 बरोबर वाचलेली माहिती</div></div>
      <div class="metric warn"><div class="v">{n_chk}</div><div class="t">🟡 तपासायची</div></div>
      <div class="metric bad"><div class="v">{n_mis}</div><div class="t">🔴 रिकामी - हाताने भरा</div></div>
    </div>"""), unsafe_allow_html=True)

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="card-title">अपलोड केलेला फॉर्म</div>'
                        '<div class="card-sub">रंगीत चौकटी = सिस्टीमने ओळखलेली क्षेत्रे</div>',
                        unsafe_allow_html=True)
            st.image(ss.annotated, width="stretch")
    with right:
        for title, fields in GROUPS:
            with st.container(border=True):
                st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
                longs = [f for f in fields if f in LONG]
                shorts = [f for f in fields if f not in LONG]
                for f in longs:
                    s, why = status(f)
                    st.text_input(f"{ICON[s]} {LABELS[f]}", key=f"f_{f}", help=why or None)
                for i in range(0, len(shorts), 2):
                    cols = st.columns(2)
                    for c, f in zip(cols, shorts[i:i + 2]):
                        s, why = status(f)
                        with c:
                            st.text_input(f"{ICON[s]} {LABELS[f]}", key=f"f_{f}", help=why or None)

    b1, b2, _ = st.columns([1, 1.4, 2.6])
    if b1.button("←  नवीन फॉर्म", width="stretch"):
        reset_all()
        st.rerun()
    if b2.button("दाखला तयार करा  →", type="primary", width="stretch"):
        ss.final = {f: (ss.get(f"f_{f}") or "").strip() for f in ALL_FIELDS}
        ss.step = 3
        st.rerun()

# ================================================================== STEP 3
else:
    final = ss.final
    if ss.get("demo"):
        st.markdown(DEMO_BANNER, unsafe_allow_html=True)

    top = "".join(f"<td>{esc(l)}: {esc(v)}</td>" for l, v in lc_docx.top_for(final))
    rows = "".join(f'<tr><td class="l">{esc(l)}</td><td>{esc(v)}</td></tr>' for l, v in lc_docx.rows_for(final))
    paper = H(f"""
    <div class="paper">
      <div class="sn">{esc(school_name)}</div>
      <div class="sa">{esc(school_addr)}</div>
      <div class="st">शाळा सोडल्याचा दाखला (Leaving Certificate)</div>
      <table class="top"><tr>{top}</tr></table>
      <table>{rows}</table>
      <div class="cert">वरील माहिती जनरल रजिस्टरनुसार बरोबर असल्याचे प्रमाणित करण्यात येते.</div>
      <div class="sig"><span>वर्गशिक्षक</span><span>लिपिक</span><span>मुख्याध्यापक</span></div>
    </div>""")

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.markdown(paper, unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown('<div class="banner ok">✅ दाखला तयार आहे. डाउनलोड करून प्रिंट काढा.</div>',
                        unsafe_allow_html=True)
            gr = (final.get("gr_no") or "new").translate(str.maketrans("०१२३४५६७८९", "0123456789"))
            docx_bytes = lc_docx.build_lc(final, school_name, school_addr)
            st.download_button("⬇️  दाखला डाउनलोड करा (Word)", data=docx_bytes,
                               file_name=f"Leaving_Certificate_{gr}.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                               type="primary", width="stretch")
            st.markdown('<div class="card-sub" style="margin-top:10px">Word मध्ये उघडून आवश्यक असल्यास '
                        'बदल करा, मग प्रिंट काढा.</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="card-title">प्रिंट करण्यापूर्वी</div>', unsafe_allow_html=True)
            st.markdown("- ☐ नाव, जन्मतारीख, जात पुन्हा तपासा\n"
                        "- ☐ जनरल रजिस्टरशी जुळवा\n"
                        "- ☐ वर्गशिक्षक, लिपिक, मुख्याध्यापक सही")
        c1, c2 = st.columns(2)
        if c1.button("←  दुरुस्ती करा", width="stretch"):
            for f in ALL_FIELDS:
                ss[f"f_{f}"] = final.get(f, "")
            ss.step = 2
            st.rerun()
        if c2.button("नवीन फॉर्म", width="stretch"):
            reset_all()
            st.rerun()
