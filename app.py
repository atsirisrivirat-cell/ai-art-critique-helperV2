
# -*- coding: utf-8 -*-
# AI Art Critique Helper — Streamlit (FULL, CLEAN UI, FontFix, NumPy2)
# Author: ครูอัตสิริ ศรีวิราช

import io, json, math
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

# Optional imports
try:
    import cv2  # type: ignore
except Exception:
    cv2 = None
try:
    import matplotlib
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib import font_manager
except Exception:
    matplotlib = None
    plt = None
    font_manager = None

# ------------------------------
# Page
# ------------------------------
st.set_option('client.showErrorDetails', True)
st.set_page_config(page_title='AI Art Critique Helper (Thai)', layout='wide')

# Title & credit (as requested)
st.title('AI Art Critique Helper — ตัวช่วยวิจารณ์งานศิลป์ด้วย AI')
st.caption('พัฒนาโปรแกรมโดย ครูอัตสิริ ศรีวิราช')

# ------------------------------
# Thai font helper (for Matplotlib) — FIXED
# ------------------------------
def use_thai_font():
    """Set a Thai-capable font for Matplotlib if available; return chosen name or None."""
    if matplotlib is None or font_manager is None:
        return None
    try:
        available = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:
        return None  # fail silently; Streamlit UI still shows Thai via browser font
    candidates = [
        "Leelawadee UI", "Tahoma", "TH Sarabun New", "Sarabun",
        "Angsana New", "Cordia New", "Browallia New",
        "Noto Sans Thai", "Noto Sans", "Arial Unicode MS"
    ]
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None

# ------------------------------
# Helpers
# ------------------------------
def load_image(file) -> np.ndarray:
    img = Image.open(file).convert('RGB')
    return np.array(img)

def pil_from_np(np_img: np.ndarray) -> Image.Image:
    return Image.fromarray(np_img.astype(np.uint8))

def to_gray(np_img: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    return np.array(Image.fromarray(np_img).convert('L'))

def to_hsv(np_img: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.cvtColor(np_img, cv2.COLOR_RGB2HSV)
    return np.array(Image.fromarray(np_img).convert('HSV'))

def normalize_score(value: float, lo: float, hi: float, clamp: Tuple[float, float]=None) -> float:
    v = float(value)
    if clamp:
        v = max(clamp[0], min(clamp[1], v))
    if hi == lo: return 50.0
    s = (v - lo) / (hi - lo)
    return float(np.clip(s, 0, 1) * 100)

def bell_score(x: float, center: float, width: float) -> float:
    return float(np.clip(math.e ** (-((x - center) / max(width, 1e-6))**2), 0, 1) * 100)

def entropy_from_hist(hist: np.ndarray) -> float:
    p = hist.astype(np.float64); p = p / (p.sum() + 1e-8)
    nz = p[p > 0]; H = -(nz * np.log2(nz)).sum()
    H_max = np.log2(len(p)) if len(p) > 0 else 1
    return float((H / H_max) if H_max > 0 else 0)

# ------------------------------
# Lightweight filters (no OpenCV required)
# ------------------------------
def conv2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    pad_h, pad_w = kh//2, kw//2
    img_p = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    out = np.zeros_like(img, dtype=np.float64)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            region = img_p[y:y+kh, x:x+kw]
            out[y, x] = float((region * kernel).sum())
    return out

def edges_mag(gray: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        g = cv2.GaussianBlur(gray, (3,3), 0)
        gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
        return np.hypot(gx, gy)
    sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float64)
    sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float64)
    gx = conv2d(gray, sobel_x)
    gy = conv2d(gray, sobel_y)
    return np.hypot(gx, gy)

def laplacian_var(gray: np.ndarray) -> float:
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lap = conv2d(gray, np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float64))
    return float(lap.var())

# ------------------------------
# Metrics
# ------------------------------
def composition_metrics(rgb: np.ndarray) -> Dict[str, float]:
    h, w, _ = rgb.shape
    gray = to_gray(rgb)
    edge_mag = edges_mag(gray)
    yy, xx = np.mgrid[0:h, 0:w]
    wsum = edge_mag.sum() + 1e-8
    cx = float((xx * edge_mag).sum() / wsum)
    cy = float((yy * edge_mag).sum() / wsum)
    thirds = [(w/3, h/3), (2*w/3, h/3), (w/3, 2*h/3), (2*w/3, 2*h/3)]
    dmin = float(min(np.hypot(cx - tx, cy - ty) for (tx, ty) in thirds))
    dmax = float(np.hypot(w/3, h/3))
    thirds_score = (1 - (dmin / (dmax + 1e-8))) * 100
    left = edge_mag[:, :w//2].sum(); right = edge_mag[:, w//2:].sum()
    top = edge_mag[:h//2, :].sum(); bottom = edge_mag[h//2:, :].sum()
    lr_balance = 1 - abs(left - right) / (left + right + 1e-8)
    tb_balance = 1 - abs(top - bottom) / (top + bottom + 1e-8)
    balance_score = float(np.clip(0.5 * (lr_balance + tb_balance), 0, 1) * 100)
    rng = float(np.ptp(edge_mag))  # NumPy 2.0 compatible
    edge_norm = (edge_mag - edge_mag.min()) / (rng + 1e-8)
    low_edge = (edge_norm < 0.15).mean()
    neg_space_score = bell_score(low_edge, center=0.35, width=0.25)
    return {
        'thirds_score': float(np.clip(thirds_score, 0, 100)),
        'balance_score': balance_score,
        'neg_space_ratio': float(low_edge),
        'neg_space_score': float(np.clip(neg_space_score, 0, 100)),
        'centroid_x': cx, 'centroid_y': cy,
    }

def color_metrics(rgb: np.ndarray) -> Dict[str, float]:
    hsv = to_hsv(rgb)
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    bins = 36
    hist, _ = np.histogram(h, bins=bins, range=(0, 255))
    hue_entropy = entropy_from_hist(hist)
    sat_std = float(s.std() / 255.0)
    val_std = float(v.std() / 255.0)
    peak_idx = np.argsort(hist)[-2:]; peak_idx.sort()
    complement_like = abs(peak_idx[1] - peak_idx[0]) >= (bins//2 - 2)
    return {'hue_entropy': hue_entropy,'sat_std': sat_std,'val_std': val_std,'complement_like': bool(complement_like)}

def technique_metrics(rgb: np.ndarray) -> Dict[str, float]:
    gray = to_gray(rgb)
    lap_var = laplacian_var(gray)
    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    contrast = float(luminance.std())
    mag = edges_mag(gray)
    edge_density = float((mag > (mag.mean() + mag.std())).mean())
    return {'lap_var': lap_var, 'contrast': contrast, 'edge_density': edge_density}

# ------------------------------
# Scoring (AI/heuristics)
# ------------------------------
@dataclass
class RubricWeights:
    composition: float = 0.34
    creativity: float = 0.33
    technique: float = 0.33

def score_composition(cm: Dict[str, float]):
    comp_score = 0.45*cm['thirds_score'] + 0.35*cm['balance_score'] + 0.20*cm['neg_space_score']
    return float(comp_score), {'thirds': cm['thirds_score'], 'balance': cm['balance_score'], 'negative_space': cm['neg_space_score']}

def score_creativity(colm: Dict[str, float]):
    hue_score = colm['hue_entropy'] * 100
    sat_score = normalize_score(colm['sat_std'], 0.05, 0.22, clamp=(0.0, 0.35))
    val_score = normalize_score(colm['val_std'], 0.05, 0.22, clamp=(0.0, 0.35))
    creativity = 0.55*hue_score + 0.25*sat_score + 0.20*val_score
    return float(creativity), {'hue_entropy': hue_score, 'sat_var': sat_score, 'val_var': val_score}

def score_technique(tm: Dict[str, float]):
    sharp_score = normalize_score(tm['lap_var'], 80, 1500, clamp=(0, 4000))
    contrast_score = bell_score(tm['contrast'], center=60, width=35)
    edge_score = bell_score(tm['edge_density'], center=0.09, width=0.07)
    tech = 0.55*sharp_score + 0.30*contrast_score + 0.15*edge_score
    return float(tech), {'sharpness': sharp_score, 'contrast': contrast_score, 'edge_control': edge_score}

def level_from_score(s: float) -> str:
    return 'ดีมาก (4)' if s >= 85 else ('ดี (3)' if s >= 70 else ('พอใช้ (2)' if s >= 55 else 'ปรับปรุง (1)'))

# Feedback
def feedback_composition(cm: Dict[str, float]) -> str:
    msgs = []
    msgs.append('จุดโฟกัสวางได้ค่อนข้างดี สอดคล้องกฎสามส่วน' if cm['thirds_score'] >= 60 else 'ลองขยับจุดสนใจเข้าใกล้จุดตัดกฎสามส่วน หรือใช้เส้นนำสายตาช่วยเน้นจุดโฟกัส')
    msgs.append('น้ำหนักภาพสมดุลพอเหมาะ ทำให้มองสบาย' if cm['balance_score'] >= 60 else 'ปรับถ่วงน้ำหนักซ้าย-ขวา/บน-ล่าง ให้ใกล้เคียงกันมากขึ้นเพื่อความสมดุล')
    msgs.append('การใช้พื้นที่ว่างช่วยเน้นตัวแบบได้ดี' if cm['neg_space_score'] >= 55 else 'ลองจัดพื้นที่ว่าง (Negative Space) ให้ชัดเจนขึ้น เพื่อลดความอึดอัดขององค์ประกอบ')
    return ' • '.join(msgs)

def feedback_creativity(colm: Dict[str, float]) -> str:
    msgs = []
    msgs.append('มีความหลากหลายทางสีที่น่าสนใจ' if colm['hue_entropy']*100 >= 45 else 'สำรวจการใช้โทนสีเพิ่ม (Analogous/Triad) เพื่อเพิ่มความหลากหลายทางอารมณ์')
    if colm['sat_std'] < 0.08: msgs.append('เพิ่มความต่างระดับความอิ่มสีในบางจุด เพื่อสร้างจุดเน้น')
    if colm.get('complement_like', False): msgs.append('มีแนวโน้มคู่สีตรงข้าม ช่วยสร้างความตึงเครียดเชิงสร้างสรรค์')
    return ' • '.join(msgs) or 'สำรวจแนวคิด/โทนสี/วัสดุให้หลากหลายขึ้น'

def feedback_technique(tm: Dict[str, float]) -> str:
    msgs = []
    msgs.append('ความคมชัดโดยรวมดี ช่วยให้รายละเอียดเด่นชัด' if tm['lap_var'] >= 120 else 'ฝึกควบคุมความคมชัดของเส้น/ขอบ และการลงน้ำหนักให้ชัดเจนขึ้น')
    if tm['contrast'] < 35: msgs.append('เพิ่มความแตกต่างของแสงเงา (ค่าแสงเข้ม-อ่อน) ให้กว้างขึ้น')
    elif tm['contrast'] > 110: msgs.append('ลดการกดดำ/ขาวจัดเกินไป เพื่อคงรายละเอียดในส่วนสว่าง/มืด')
    return ' • '.join(msgs)

# ------------------------------
# Visualization
# ------------------------------
def draw_thirds_and_centroid(rgb: np.ndarray, cx: float, cy: float) -> Image.Image:
    img = pil_from_np(rgb)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for x in [w/3, 2*w/3]: draw.line([(x, 0), (x, h)], fill=(255, 255, 0), width=2)
    for y in [h/3, 2*h/3]: draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=2)
    r = max(4, int(min(w, h)*0.01))
    draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(255, 0, 0), width=3)
    return img

def radar_chart(categories: Dict[str, float]):
    if plt is None:
        st.info("เลี่ยงใช้กราฟเรดาร์เนื่องจากไม่พบ Matplotlib")
        return
    use_thai_font()
    labels = list(categories.keys())
    values = list(categories.values()) + [list(categories.values())[0]]
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist() + [0]
    fig = plt.figure(figsize=(4.5, 4.5))
    ax = plt.subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.plot(angles, values, linewidth=2); ax.fill(angles, values, alpha=0.1)
    ax.set_xticks(np.linspace(0, 2*np.pi, len(labels), endpoint=False)); ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks([25,50,75,100]); ax.set_yticklabels(["25","50","75","100"], fontsize=8)
    ax.set_ylim(0,100)
    st.pyplot(fig)

# ------------------------------
# Sidebar (weights + student info only)
# ------------------------------
with st.sidebar:
    st.header('ตั้งค่า/น้ำหนักคะแนน (AI)')
    w_comp = st.slider('น้ำหนัก: องค์ประกอบศิลป์', 0.0, 1.0, 0.34, 0.01)
    w_crea = st.slider('น้ำหนัก: ความคิดสร้างสรรค์', 0.0, 1.0, 0.33, 0.01)
    w_tech = st.slider('น้ำหนัก: เทคนิค', 0.0, 1.0, 0.33, 0.01)
    total_w = w_comp + w_crea + w_tech
    if abs(total_w - 1.0) > 1e-6: st.warning(f'ค่าน้ำหนักรวม = {total_w:.2f} (ควร = 1.00)')

    st.markdown('---')
    st.subheader('ข้อมูลนักเรียน (ไม่บังคับ)')
    student_name = st.text_input('ชื่อ-สกุลนักเรียน')
    student_class = st.text_input('ชั้น/เลขที่')
    work_title = st.text_input('ชื่อผลงาน')
    teacher_note = st.text_area('ข้อคิดเห็นเพิ่มเติมของครู (Manual)')

# ------------------------------
# Main area
# ------------------------------
st.markdown("""
**วิธีใช้งาน:** อัปโหลดภาพผลงาน (JPG/PNG) → ระบบจะวิเคราะห์ *องค์ประกอบศิลป์ / ความคิดสร้างสรรค์ / เทคนิค* ให้คะแนน 0–100 และสรุปคำแนะนำ
""")

uploaded = st.file_uploader('อัปโหลดภาพผลงาน (JPG/PNG)', type=['jpg','jpeg','png'])
col_a, col_b = st.columns([1,1])

if uploaded is not None:
    rgb = load_image(uploaded)
    with col_a:
        st.subheader('ภาพต้นฉบับ'); st.image(rgb, use_container_width=True)

    # Heuristic metrics & scores (AI)
    cm = composition_metrics(rgb)
    colm = color_metrics(rgb)
    tm = technique_metrics(rgb)
    comp_score, comp_break = score_composition(cm)
    crea_score, crea_break = score_creativity(colm)
    tech_score, tech_break = score_technique(tm)

    # Final = AI only (no rubric UI)
    wsum = (w_comp + w_crea + w_tech) if (w_comp + w_crea + w_tech) > 0 else 1
    wcomp, wcrea, wtech = w_comp/wsum, w_crea/wsum, w_tech/wsum
    composition_final = comp_score
    creativity_final  = crea_score
    technique_final   = tech_score
    overall = wcomp*composition_final + wcrea*creativity_final + wtech*technique_final

    # Annotated guide
    annotated = draw_thirds_and_centroid(rgb, cm['centroid_x'], cm['centroid_y'])
    with col_b:
        st.subheader('ไกด์องค์ประกอบ (กฎสามส่วน + จุดโฟกัสประมาณ)')
        st.image(annotated, use_container_width=True)

    st.markdown('---')
    st.subheader('สรุปผลการประเมิน (0–100)')
    g1,g2,g3,g4 = st.columns([1,1,1,1])
    g1.metric('องค์ประกอบศิลป์', f'{composition_final:.1f}', level_from_score(composition_final))
    g2.metric('ความคิดสร้างสรรค์', f'{creativity_final:.1f}', level_from_score(creativity_final))
    g3.metric('เทคนิค', f'{technique_final:.1f}', level_from_score(technique_final))
    g4.metric('คะแนนรวม (ถ่วงน้ำหนัก)', f'{overall:.1f}', level_from_score(overall))

    st.markdown('### เรดาร์ชาร์ต')
    radar_chart({'องค์ประกอบศิลป์': composition_final, 'ความคิดสร้างสรรค์': creativity_final, 'เทคนิค': technique_final})

    st.markdown('### คำแนะนำแบบเฉพาะด้าน (AI แนะนำ)')
    st.write(f'**องค์ประกอบศิลป์:** {feedback_composition(cm)}')
    st.write(f'**ความคิดสร้างสรรค์:** {feedback_creativity(colm)}')
    st.write(f'**เทคนิค:** {feedback_technique(tm)}')

    # Export
    st.markdown('---'); st.subheader('ดาวน์โหลดผลการประเมิน')
    results = {
        'student_name': student_name, 'student_class': student_class, 'work_title': work_title,
        'scores': {
            'composition': round(composition_final,1),
            'creativity':  round(creativity_final,1),
            'technique':   round(technique_final,1),
            'overall':     round(overall,1),
        },
        'weights': {'composition': round(wcomp,2), 'creativity': round(wcrea,2), 'technique': round(wtech,2)},
        'feedback': {'composition': feedback_composition(cm), 'creativity': feedback_creativity(colm), 'technique': feedback_technique(tm), 'teacher_note': teacher_note},
    }
    json_bytes = json.dumps(results, ensure_ascii=False, indent=2).encode('utf-8')
    st.download_button('📥 ดาวน์โหลด JSON ผลประเมิน', data=json_bytes, file_name='ai_art_critique_result.json', mime='application/json')

    # Optional CSV
    try:
        import pandas as pd  # type: ignore
        import io as _io
        df = pd.DataFrame([{
            'student_name': student_name, 'student_class': student_class, 'work_title': work_title,
            'composition': round(composition_final,1),
            'creativity':  round(creativity_final,1),
            'technique':   round(technique_final,1),
            'overall':     round(overall,1),
            'feedback_composition': feedback_composition(cm),
            'feedback_creativity':  feedback_creativity(colm),
            'feedback_technique':   feedback_technique(tm),
            'teacher_note': teacher_note,
        }])
        csv_buf = _io.StringIO(); df.to_csv(csv_buf, index=False)
        st.download_button('📥 ดาวน์โหลด CSV', data=csv_buf.getvalue().encode('utf-8-sig'), file_name='ai_art_critique_result.csv', mime='text/csv')
    except Exception as e:
        st.warning(f'ข้ามการส่งออก CSV: {e}')
else:
    st.info('โปรดอัปโหลดภาพผลงานของนักเรียน (JPG/PNG) เพื่อเริ่มวิเคราะห์')
