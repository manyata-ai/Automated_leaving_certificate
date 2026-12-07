"""YOLO (field detection) + EasyOCR (Marathi reading) pipeline.
Logic is taken from the training notebook (cell 20), wrapped into functions."""
import re
import difflib
import importlib.util
from PIL import Image, ImageDraw, ImageFont

MR_DIGITS = "०१२३४५६७८९"
EN_DIGITS = "0123456789"
to_mr = str.maketrans(EN_DIGITS, MR_DIGITS)
to_en = str.maketrans(MR_DIGITS, EN_DIGITS)

date_fields = ["dob", "application_date"]
text_date_fields = ["class_since", "admission_date_std", "leaving_date"]
number_fields = ["gr_no", "roll_no", "serial_no", "uid_number", "phone_number", "class"]
alnum_fields = ["admission_number"]
no_clean_fields = date_fields + number_fields + alnum_fields + ["blood_group"]

VALID = {
    "conduct": ["उत्तम", "चांगली", "चांगले", "समाधानकारक"],
    "gender": ["मुलगा", "मुलगी"],
    "medium": ["मराठी", "इंग्रजी", "हिंदी"],
    "nationality": ["भारतीय"],
    "mother_tongue": ["मराठी", "हिंदी", "उर्दू"],
    "progress": ["चांगली", "उत्तम", "समाधानकारक"],
}

LOW_CONF = 0.25


def ai_available():
    return all(importlib.util.find_spec(m) for m in ("ultralytics", "easyocr", "cv2"))


def load_models(model_path, use_gpu=False):
    from ultralytics import YOLO
    import easyocr
    yolo = YOLO(model_path)
    reader = easyocr.Reader(["mr", "en"], gpu=use_gpu)
    return yolo, reader


# ---------------- cleaning helpers ----------------
def clean_text(t):
    t = re.sub(r"[^\u0900-\u097FA-Za-z0-9\s.,/\-()+]", " ", t)
    t = t.replace("़", "")
    tokens = t.split()
    junk = lambda x: x in {"0", "O", "०", "7", ".", ",", "-", "|", "*"}
    while tokens and junk(tokens[0]):
        tokens.pop(0)
    while tokens and junk(tokens[-1]):
        tokens.pop()
    t = " ".join(tokens)
    t = re.sub(r"\s+7\s+", " - ", t)
    t = re.sub(r"(\s*-\s*){2,}", " - ", t)
    return t.strip()


def fix_date(s):
    s = s.translate(to_mr)
    s = re.sub(r"[^०-९-]", "", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    digits = s.replace("-", "")
    if len(digits) == 8 and digits.translate(to_en)[:2] in ("19", "20"):
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"
    if len(digits) == 8:
        return f"{digits[:2]}-{digits[2:4]}-{digits[4:]}"
    return s


def fix_number(s):
    return re.sub(r"[^०-९]", "", s.translate(to_mr))


def fix_alnum(s):
    s = s.translate(to_mr)
    m = re.search(r"A([०-९]{8,12})", s)
    return "A" + m.group(1) if m else re.sub(r"[^A०-९]", "", s)


def fix_address(a):
    a = re.sub(r"[%|]", "", a)
    m = re.search(r"[\s\-,]*([०-९]{6})\s*$", a)
    if m:
        a = a[: m.start()].rstrip(" -,") + " - " + m.group(1)
    return a.strip()


# ---------------- OCR ----------------
def _ocr_field(cv2, reader, img_crop, name):
    allow = None
    if name in date_fields:
        allow = MR_DIGITS + "-"
    elif name in number_fields:
        allow = MR_DIGITS
    elif name in alnum_fields:
        allow = "A" + MR_DIGITS
    elif name == "blood_group":
        allow = "ABO+-"

    if name in date_fields or name in number_fields or name in alnum_fields or name in text_date_fields:
        gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    else:
        resized = cv2.resize(img_crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

    kwargs = dict(detail=1, decoder="beamsearch", beamWidth=10)
    if allow:
        kwargs["allowlist"] = allow
    raw = reader.readtext(resized, **kwargs)
    raw.sort(key=lambda r: r[0][0][0])
    text = " ".join(r[1] for r in raw)
    conf = min([r[2] for r in raw], default=0.0)
    return text, conf


def read_form(pil_img, yolo, reader, det_conf=0.25):
    """Returns (data, confs, boxes). boxes: name -> (x1, y1, x2, y2, det_conf)"""
    import cv2
    import numpy as np

    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    results = yolo.predict(source=img, conf=det_conf, imgsz=1024, verbose=False)

    data, confs, boxes = {}, {}, {}
    best = {}
    for box in results[0].boxes:  # keep only the most confident box per class
        name = yolo.names[int(box.cls[0])]
        c = float(box.conf[0])
        if name not in best or c > best[name][1]:
            best[name] = (box, c)

    for name, (box, c) in best.items():
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        pad = 2 if (name in date_fields or name in number_fields) else 5
        if name in alnum_fields or name == "class":
            pad = 10
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
        if name == "reason":
            x2 = min(img.shape[1], x2 + 15)
        crop = img[y1:y2, x1:x2]
        boxes[name] = (x1, y1, x2, y2, c)
        text, conf = _ocr_field(cv2, reader, crop, name)
        data[name] = text
        confs[name] = conf

    # ---- cleanup ----
    for f in list(data):
        if f not in no_clean_fields:
            data[f] = clean_text(data[f])
    for f in date_fields:
        if f in data:
            data[f] = fix_date(data[f])
    for f in text_date_fields:
        if f in data:
            data[f] = re.sub(r"[.:|]+", "", data[f]).strip()
    for f in number_fields:
        if f in data:
            data[f] = fix_number(data[f])
    for f in alnum_fields:
        if f in data:
            data[f] = fix_alnum(data[f])
    if len(data.get("uid_number", "")) == 13:
        data["uid_number"] = data["uid_number"][1:]
    if "blood_group" in data:
        m = re.search(r"(AB|A|B|O)\s*([+\-])", data["blood_group"].upper())
        if m:
            data["blood_group"] = m.group(1) + m.group(2)
    if "address" in data:
        data["address"] = fix_address(data["address"])
    for f, choices in VALID.items():
        if f in data:
            m = difflib.get_close_matches(data[f], choices, n=1, cutoff=0.5)
            if m:
                data[f] = m[0]
                confs[f] = 1.0

    # the form has two "mother name" boxes; model has a second class for it
    if "mother_names" in data:
        if not data.get("mother_name"):
            data["mother_name"] = data["mother_names"]
            confs["mother_name"] = confs.get("mother_names", 0.0)
        data.pop("mother_names")
        confs.pop("mother_names", None)
        boxes.pop("mother_names", None)
    return data, confs, boxes


# ---------------- checks shown in the UI ----------------
DATE_RE = re.compile(r"^([०-९]{4}-[०-९]{2}-[०-९]{2}|[०-९]{2}-[०-९]{2}-[०-९]{4})$")


def assess(name, value, conf):
    """-> ('ok' | 'check' | 'missing', reason)"""
    v = (value or "").strip()
    if not v or v == "❌ EMPTY":
        return "missing", "रिकामे - हाताने भरा"
    if name == "phone_number" and len(v) != 10:
        return "check", "मोबाईल नंबर 10 अंकी नाही"
    if name == "uid_number" and len(v) != 12:
        return "check", "आधार नंबर 12 अंकी नाही"
    if name == "class" and len(v) not in (1, 2):
        return "check", "इयत्ता तपासा"
    if name == "dob" and not DATE_RE.match(v):
        return "check", "जन्मतारीख फॉरमॅट तपासा"
    if conf is not None and conf < LOW_CONF:
        return "check", "वाचन अस्पष्ट - तपासा"
    return "ok", ""


# ---------------- drawing ----------------
def draw_boxes(pil_img, boxes):
    img = pil_img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    palette = ["#E8891D", "#1E88E5", "#43A047", "#8E24AA", "#E53935", "#00897B", "#6D4C41"]
    for i, (name, (x1, y1, x2, y2, c)) in enumerate(boxes.items()):
        col = palette[i % len(palette)]
        d.rectangle([x1, y1, x2, y2], outline=col, width=2)
    return img


# ---------------- sample data for DEMO mode ----------------
DEMO_DATA = {
    "serial_no": "२३०९३४", "gr_no": "१२१२८", "roll_no": "३८३५", "uid_number": "४५२६९७५५३१९६",
    "student_name": "शिवम गणेश गायकवाड", "father_name": "गणेश रामचंद्र गायकवाड",
    "mother_name": "मनीषा गणेश गायकवाड", "caste": "हिंदू - मराठा", "place_of_birth": "पुणे",
    "nationality": "भारतीय", "mother_tongue": "मराठी", "medium": "मराठी", "gender": "मुलगा",
    "blood_group": "A-", "dob": "२०१८-१२-१८", "dob_words": "अठरा डिसेंबर दोन हजार अठरा",
    "admission_number": "A२०२६०६०६००१", "previous_school": "नवभारत विद्यालय, पुणे",
    "admission_date_std": "जून-२०२६ / इयत्ता २", "progress": "उत्तम", "conduct": "चांगली",
    "leaving_date": "३१ मार्च २०२७", "class_since": "इयत्ता २ - जून-२०२६ पासून",
    "reason": "उत्तीर्ण होऊन वरच्या वर्गात", "phone_number": "९९०८३८६३७९",
    "address": "फ्लॅट क्र. १८, खराडी, पुणे - ४११०१४", "class": "२", "application_date": "२०२६-०६-०६",
}


def demo_read():
    data = dict(DEMO_DATA)
    confs = {k: 0.9 for k in data}
    # make the demo show the review feature
    confs["caste"] = 0.18
    data["phone_number"] = "९९०८३८६३७"
    return data, confs, {}


# =====================================================================
#  NO-MODEL MODE: read the whole page with EasyOCR and match the printed
#  labels ("अनुक्रमांक :", "आईचे नाव :" ...). Works without best.pt.
# =====================================================================
# (label printed on the form, field, occurrence-number)  occurrence = nth time that label appears
FORM_LABELS = [
    ("अर्ज दिनांक", "application_date", 1),
    ("अनुक्रमांक", "serial_no", 1),
    ("विद्यार्थ्याचे पूर्ण नाव", "student_name", 1),
    ("आईचे नाव", "mother_name", 1),
    ("जन्मतारीख (अक्षरी)", "dob_words", 1),
    ("जन्मतारीख", "dob", 1),
    ("लिंग", "gender", 1),
    ("इयत्ता", "class", 1),
    ("प्रवेश क्रमांक", "admission_number", 1),
    ("प्रवेशाचा दिनांक व इयत्ता", "admission_date_std", 1),
    ("हजेरी क्रमांक (Roll No)", "roll_no", 1),
    ("रक्तगट", "blood_group", 1),
    ("माध्यम", "medium", 1),
    ("मातृभाषा", "mother_tongue", 1),
    ("जात", "caste", 1),
    ("जन्मस्थळ", "place_of_birth", 1),
    ("राष्ट्रीयत्व", "nationality", 1),
    ("GR क्रमांक", "gr_no", 1),
    ("आधार क्रमांक", "uid_number", 1),
    ("वडिलांचे नाव", "father_name", 1),
    ("आईचे नाव", "_mother_dup", 2),
    ("पालकांचा मोबाईल क्रमांक", "phone_number", 1),
    ("पूर्ण पत्ता", "address", 1),
    ("मागील शाळेचे नाव", "previous_school", 1),
    ("शाळा सोडण्याचे कारण", "reason", 1),
    ("प्रगती", "progress", 1),
    ("वर्तणूक", "conduct", 1),
    ("शाळा सोडल्याचा दिनांक", "leaving_date", 1),
    ("कोणत्या इयत्तेत व कधीपासून शिकत आहे", "class_since", 1),
]
_SEP = ":;|!ःः"


def _norm(s):
    return re.sub(r"[\s:;|!.,\-_]+", "", s)


def _group_rows(items):
    """items: list of (x1, y1, x2, y2, text, conf) -> list of rows (left-to-right)"""
    items = sorted(items, key=lambda t: (t[1] + t[3]) / 2)
    rows = []
    for it in items:
        cy = (it[1] + it[3]) / 2
        h = max(1, it[3] - it[1])
        for r in rows:
            if abs(r["cy"] - cy) < 0.6 * max(h, r["h"]):
                r["items"].append(it)
                r["cy"] = sum((i[1] + i[3]) / 2 for i in r["items"]) / len(r["items"])
                r["h"] = max(r["h"], h)
                break
        else:
            rows.append({"cy": cy, "h": h, "items": [it]})
    for r in rows:
        r["items"].sort(key=lambda t: t[0])
    rows.sort(key=lambda r: r["cy"])
    return rows


def _match_label(text):
    """text = one row. Returns (label_index, value_text) or None"""
    cut = None
    for i, ch in enumerate(text):
        if ch in _SEP:
            cut = i
            break
    best = (0.0, None, None)
    for idx, (lab, _f, _n) in enumerate(FORM_LABELS):
        L = _norm(lab)
        if cut is not None:
            left = _norm(text[:cut])
            sc = difflib.SequenceMatcher(None, left, L).ratio()
            val = text[cut + 1:]
        else:
            head = _norm(text)[: len(L) + 2]
            sc = difflib.SequenceMatcher(None, head[: len(L)], L).ratio() * 0.9
            # value = what remains after about len(L) characters of the raw text
            n, k = 0, 0
            while k < len(text) and n < len(L):
                if _norm(text[k]):
                    n += 1
                k += 1
            val = text[k:]
        if sc > best[0]:
            best = (sc, idx, val)
    if best[0] < 0.62:
        return None
    return best[1], best[2].strip(" " + _SEP + "._-")


def read_form_ocr(pil_img, reader, max_side=2400):
    import numpy as np
    img = pil_img.convert("RGB")
    sc = 1.0
    if max(img.size) > max_side:
        sc = max_side / max(img.size)
        img = img.resize((int(img.width * sc), int(img.height * sc)))
    res = reader.readtext(np.array(img), detail=1, paragraph=False)
    items = []
    for box, text, conf in res:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((min(xs), min(ys), max(xs), max(ys), text, float(conf)))
    data, confs, boxes, seen = {}, {}, {}, {}
    for row in _group_rows(items):
        text = " ".join(i[4] for i in row["items"])
        m = _match_label(text)
        if not m:
            continue
        idx, val = m
        lab, field, occ = FORM_LABELS[idx]
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] != occ and not (lab == "आईचे नाव" and seen[lab] == 2):
            continue
        if field == "_mother_dup":
            if not data.get("mother_name"):
                field = "mother_name"
            else:
                continue
        if field in data:
            continue
        data[field] = val
        confs[field] = sum(i[5] for i in row["items"]) / len(row["items"])
        x1 = min(i[0] for i in row["items"]); y1 = min(i[1] for i in row["items"])
        x2 = max(i[2] for i in row["items"]); y2 = max(i[3] for i in row["items"])
        boxes[field] = (int(x1 / sc), int(y1 / sc), int(x2 / sc), int(y2 / sc), confs[field])
    data = postprocess(data, confs)
    return data, confs, boxes


def postprocess(data, confs):
    for f in list(data):
        if f not in no_clean_fields:
            data[f] = clean_text(data[f])
    for f in date_fields:
        if f in data:
            data[f] = fix_date(data[f])
    for f in text_date_fields:
        if f in data:
            data[f] = re.sub(r"[.:|]+", "", data[f]).strip()
    for f in number_fields:
        if f in data:
            data[f] = fix_number(data[f])
    for f in alnum_fields:
        if f in data:
            data[f] = fix_alnum(data[f])
    if len(data.get("uid_number", "")) == 13:
        data["uid_number"] = data["uid_number"][1:]
    if "blood_group" in data:
        m = re.search(r"(AB|A|B|O)\s*([+\-])", data["blood_group"].upper())
        if m:
            data["blood_group"] = m.group(1) + m.group(2)
    if "address" in data:
        data["address"] = fix_address(data["address"])
    for f, choices in VALID.items():
        if f in data:
            m = difflib.get_close_matches(data[f], choices, n=1, cutoff=0.5)
            if m:
                data[f] = m[0]
                confs[f] = 1.0
    return data
