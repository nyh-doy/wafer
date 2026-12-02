"""
app.py — 웨이퍼맵 불량 패턴 분류 (Streamlit)

실행:  streamlit run app.py      (best_model.pt 와 같은 폴더에서)
설치:  pip install -r requirements.txt

구성
  wafer_model.py      모델 · 전처리 · Grad-CAM · 영역 분석
  wafer_knowledge.py  논문의 공정 기인 분석 결과
  wafer_report.py     PDF 보고서
  wafer_painter/      64×64 웨이퍼 그리기 컴포넌트
"""
import inspect
import os
from html import escape as esc

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import wafer_knowledge as K
import wafer_model as M
import wafer_report as R

# ------------------------------------------------------------------
# 디자인 토큰 (발표 PPT와 같은 팔레트)
# ------------------------------------------------------------------
ACCENT, ACCENT_SOFT = "#22B59B", "#3ACCAD"
MINT_BG, CORAL, LIGHT = "#E2F6F2", "#F16951", "#DCE3E8"
TEAM = "7조"
TAGLINE = "AI 기반 Wafer Map 불량 패턴 자동 분류"

st.set_page_config(page_title="웨이퍼맵 불량 패턴 분류", page_icon="🔬", layout="wide")

CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.css');
@import url('https://fonts.googleapis.com/css2?family=Geologica:wght@400;600&display=swap');

.stApp { background:#ffffff; color:#2B2F33; }
.stApp, .stMarkdown, [data-testid="stSidebar"] { font-family:'Pretendard','Noto Sans KR',sans-serif; }
.stApp p, .stApp label, .stApp li { color:#2B2F33; }
.block-container { max-width:1180px; padding-top:2.2rem; }
[data-testid="stSidebar"] { background:#F5F8FA; border-right:1px solid #DCE3E8; }
#MainMenu, footer { visibility:hidden; }

.page-head { display:flex; gap:18px; align-items:stretch; margin-bottom:22px; }
.accent-bar { width:7px; border-radius:4px; background:#3ACCAD; flex:none; }
.ph-title { font-family:'Geologica','Pretendard',sans-serif; font-size:2.25rem; font-weight:400;
            line-height:1.15; color:#2B2F33 !important; }
.ph-sub { font-size:1.2rem; font-weight:500; margin-top:4px; color:#2B2F33 !important; }
.ph-desc { font-size:.9rem; margin-top:8px; color:#555 !important; }
.pill { display:inline-block; background:#E2F6F2; color:#22B59B !important; border-radius:999px;
        padding:3px 14px; font-size:.8rem; font-weight:500; margin:12px 8px 0 0; }

.sec-title { font-size:1.08rem; font-weight:600; margin:4px 0 14px 0; display:flex;
             align-items:center; gap:10px; color:#2B2F33 !important; }
.sec-no { display:inline-flex; align-items:center; justify-content:center; min-width:34px; height:24px;
          padding:0 10px; border-radius:999px; background:#22B59B; color:#fff !important;
          font-family:'Geologica',sans-serif; font-size:.8rem; }

.mint-card { background:#E2F6F2; border-radius:18px; padding:20px 24px; margin-bottom:14px; }
.mc-label { font-size:.75rem; letter-spacing:.14em; text-transform:uppercase; color:#22B59B !important; }
.mc-value { font-family:'Geologica','Pretendard',sans-serif; font-size:2.4rem; font-weight:600;
            color:#22B59B !important; line-height:1.2; margin:2px 0; }
.mc-sub { font-size:.88rem; color:#555 !important; }
.stat-row { display:flex; gap:30px; flex-wrap:wrap; margin-top:14px; }
.stat-num { font-family:'Geologica','Pretendard',sans-serif; font-size:1.95rem; font-weight:400;
            color:#22B59B !important; line-height:1.2; }
.stat-num.bad { color:#F16951 !important; }
.stat-label { font-size:.82rem; color:#555 !important; }

.note-card { background:#FDEDEA; border-radius:14px; padding:12px 16px; font-size:.88rem;
             color:#2B2F33 !important; margin-bottom:14px; }
.ok-card { background:#E2F6F2; border-radius:14px; padding:12px 16px; font-size:.88rem;
           color:#2B2F33 !important; margin-bottom:14px; }
.cap { font-size:.78rem; color:#8A96A3 !important; margin:2px 0 16px 0; }

.legend { font-size:.85rem; margin:2px 0 10px 0; color:#555; }
.lg { margin-right:14px; white-space:nowrap; }
.lg i { display:inline-block; width:12px; height:12px; margin-right:6px; border-radius:3px;
        vertical-align:-1px; }

.tbl { width:100%; border-collapse:separate; border-spacing:0; font-size:.88rem; margin-bottom:4px; }
.tbl th { background:#22B59B; color:#fff !important; font-weight:500; padding:9px 12px; text-align:center; }
.tbl th:first-child { border-top-left-radius:10px; }
.tbl th:last-child { border-top-right-radius:10px; }
.tbl td { padding:8px 12px; text-align:center; border-bottom:1px solid #DCE3E8; color:#2B2F33 !important; }
.tbl tbody tr:nth-child(even) td { background:#F5F8FA; }
.tbl tr.hl td { background:#FDEDEA !important; color:#F16951 !important; font-weight:600; }
.tbl tr.hlm td { background:#E2F6F2 !important; color:#15897a !important; font-weight:600; }
.tbl td.l, .tbl th.l { text-align:left; }

.chk { display:flex; gap:12px; margin:10px 0; align-items:flex-start; font-size:.93rem;
       color:#2B2F33; line-height:1.55; }
.chk-dot { flex:none; width:22px; height:22px; border-radius:50%; background:#3ACCAD;
           color:#fff; text-align:center; font-size:.78rem; line-height:22px; margin-top:2px; }

.kv { display:grid; grid-template-columns:118px 1fr; gap:0; border-radius:14px; overflow:hidden;
      border:1px solid #DCE3E8; margin-bottom:14px; font-size:.9rem; }
.kv dt { background:#E2F6F2; color:#22B59B; font-weight:600; padding:10px 14px;
         border-bottom:1px solid #fff; }
.kv dd { margin:0; padding:10px 14px; border-bottom:1px solid #DCE3E8; color:#2B2F33; }
.kv dt:last-of-type, .kv dd:last-of-type { border-bottom:none; }

.fam { display:inline-block; border-radius:999px; padding:4px 14px; font-size:.82rem;
       font-weight:600; color:#fff; }

.fbars { margin:2px 0 10px; }
.fbar { display:grid; grid-template-columns:76px 1fr 46px 26px; align-items:center;
        gap:10px; font-size:.86rem; padding:4px 0; color:#2B2F33; }
.fb-name { white-space:nowrap; }
.fb-track { background:#F0F3F6; border-radius:5px; height:14px; overflow:hidden; }
.fb-track i { display:block; height:100%; border-radius:5px; }
.fb-val { text-align:right; font-variant-numeric:tabular-nums; color:#4a5560; }
.fb-fam { text-align:right; font-size:.76rem; font-weight:600; }
.fb-legend { display:flex; gap:14px; flex-wrap:wrap; font-size:.78rem; color:#555;
             margin-top:6px; }
.fb-legend i { display:inline-block; width:10px; height:10px; border-radius:3px;
               margin-right:5px; vertical-align:-1px; }

.verdict { background:#E2F6F2; border-radius:18px; padding:16px 22px; display:flex;
           align-items:center; gap:26px; flex-wrap:wrap; }
.v-main { display:flex; align-items:baseline; gap:10px; }
.v-lab { font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#22B59B; }
.v-name { font-family:'Geologica','Pretendard',sans-serif; font-size:1.7rem; font-weight:600;
          color:#22B59B; line-height:1.1; }
.v-prob { font-size:1.05rem; font-weight:600; color:#15897a; }
.v-rest { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
.v-meta { font-size:.85rem; color:#4a5560; }

.steps { display:flex; gap:8px; flex-wrap:wrap; margin:4px 0 12px; }
.step { background:#F5F8FA; border:1px solid #DCE3E8; border-radius:10px; padding:7px 13px;
        font-size:.85rem; color:#2B2F33; }

[data-baseweb="tab-highlight"] { background-color:#22B59B !important; }
[data-baseweb="tab-list"] button p { font-size:.98rem; font-weight:500; }
[data-baseweb="tab-list"] button[aria-selected="true"] p { color:#22B59B !important; }
.stDownloadButton button { background:#22B59B; border:none; border-radius:999px; }
.stDownloadButton button p { color:#fff !important; }
[data-testid="stAlert"] { background:#E2F6F2; border-radius:14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(f"""
<div class="page-head">
  <div class="accent-bar"></div>
  <div>
    <div class="ph-title">Wafer Map Classifier</div>
    <div class="ph-sub">웨이퍼맵 불량 패턴 자동 분류</div>
    <div class="ph-desc">WM-811K로 학습한 CNN이 불량 패턴을 분류하고,
      어느 부분을 보고 판단했는지와 그 패턴이 어떤 공정에서 생기는지까지 함께 보여줍니다</div>
    <div><span class="pill">{esc(TAGLINE)}</span><span class="pill">{esc(TEAM)}</span></div>
  </div>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# 화면 조각
# ------------------------------------------------------------------
def section(no, title):
    st.markdown(f'<div class="sec-title"><span class="sec-no">{no}</span>{esc(title)}</div>',
                unsafe_allow_html=True)


def cap(text):
    st.markdown(f'<div class="cap">{esc(text)}</div>', unsafe_allow_html=True)


def stat_card(items, label=None):
    cells = "".join(
        f'<div><div class="stat-num{" bad" if bad else ""}">{esc(str(num))}</div>'
        f'<div class="stat-label">{esc(lab)}</div></div>' for num, lab, bad in items)
    head = f'<div class="mc-label">{esc(label)}</div>' if label else ""
    st.markdown(f'<div class="mint-card">{head}<div class="stat-row">{cells}</div></div>',
                unsafe_allow_html=True)


def html_table(df, hl=None, hl_mint=None, left_cols=()):
    head = "".join(f'<th class="l">{esc(str(c))}</th>' if c in left_cols
                   else f"<th>{esc(str(c))}</th>" for c in df.columns)
    rows = ""
    for i, row in enumerate(df.itertuples(index=False)):
        cls = ""
        if hl is not None and i == hl:
            cls = ' class="hl"'
        elif hl_mint is not None and i == hl_mint:
            cls = ' class="hlm"'
        tds = "".join(f'<td class="l">{esc(str(v))}</td>' if df.columns[j] in left_cols
                      else f"<td>{esc(str(v))}</td>" for j, v in enumerate(row))
        rows += f"<tr{cls}>{tds}</tr>"
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True)


def check_list(lines):
    st.markdown("".join(f'<div class="chk"><span class="chk-dot">✓</span><span>{esc(t)}</span></div>'
                        for t in lines), unsafe_allow_html=True)


def style_chart(chart):
    return (chart.configure_view(strokeWidth=0)
                 .configure_axis(labelColor="#555", titleColor="#8A96A3", domainColor=LIGHT,
                                 tickColor=LIGHT, gridColor="#EEF2F5"))


def legend_row():
    items = zip(M.DISPLAY_COLORS, ["웨이퍼 바깥", "정상 die", "불량 die"])
    html = "".join(
        f'<span class="lg"><i style="background:rgb({int(c[0])},{int(c[1])},{int(c[2])})"></i>{n}</span>'
        for c, n in items)
    st.markdown(f'<div class="legend">{html}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_gradcam(arr_bytes, class_idx):
    """재실행할 때마다 Grad-CAM을 다시 계산하지 않도록 캐시한다."""
    a = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(64, 64)
    return M.compute_gradcam(a, class_idx)


@st.cache_data(show_spinner=False, max_entries=6)
def cached_pdf(orig_png, arr_bytes, probs_bytes, top, normal, defect, total):
    """같은 웨이퍼에 대해 PDF를 매번 새로 만들지 않도록 캐시한다."""
    from io import BytesIO
    from PIL import Image

    a = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(64, 64)
    pr = np.frombuffer(probs_bytes, dtype=np.float32)
    zs = M.zone_yield(a) if total else []
    sm = R.build_summary(normal / total * 100, defect, zs, M.CLASSES[top]) if total else []
    c = M.compute_gradcam(a, top)
    ev = M.cam_evidence(a, c)
    orig = Image.open(BytesIO(orig_png))
    return R.build_pdf(orig, a, pr, top, normal, defect, total, zs, sm, c, ev)


def png_bytes(img):
    from io import BytesIO
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------
# 입력: 업로드 또는 직접 그리기
# ------------------------------------------------------------------
_PAINTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wafer_painter")
# 폴더가 빠진 채 배포돼도 앱 전체가 멈추지 않게 한다 (그리기 기능만 꺼진다)
_painter = None
if os.path.isfile(os.path.join(_PAINTER_DIR, "index.html")):
    _painter = components.declare_component("wafer_painter", path=_PAINTER_DIR)

st.sidebar.markdown("### 입력 방법")
mode = st.sidebar.radio("입력 방법", ["이미지 업로드", "직접 그리기"],
                        label_visibility="collapsed")

arr = None
orig_img = None

if mode == "이미지 업로드":
    file = st.sidebar.file_uploader("웨이퍼맵 이미지 (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if file is not None:
        from PIL import Image
        orig_img = Image.open(file)
        arr = M.image_to_wafer_array(orig_img)
    st.sidebar.markdown("**입력 이미지 색상 기준**")
    st.sidebar.caption("보라: 웨이퍼 바깥 / 청록: 정상 die / 노랑: 불량 die")
else:
    st.sidebar.caption("오른쪽 캔버스에 직접 칠하세요. 64 × 64로 고정되어 있어 "
                       "학습할 때와 같은 크기로 바로 분류됩니다.")

st.sidebar.markdown("---")
st.sidebar.markdown("**분류 대상 패턴**")
st.sidebar.caption(" · ".join(M.CLASSES))
st.sidebar.markdown("**모델 성능 (테스트 4,578장)**")
st.sidebar.caption(f"정확도 {K.MODEL_ACC*100:.2f}% · macro F1 {K.MODEL_MACRO_F1:.4f}")

YIELD_GOOD, YIELD_WARN = R.YIELD_GOOD, R.YIELD_WARN

# 그리기 모드는 본문 맨 위에 캔버스를 둔다
if mode == "직접 그리기" and _painter is None:
    st.error("그리기 기능 파일(wafer_painter/index.html)을 찾지 못했습니다. "
             "GitHub 저장소에 wafer_painter 폴더가 올라가 있는지 확인하세요. "
             "그동안은 '이미지 업로드'로 사용할 수 있습니다.")
elif mode == "직접 그리기":
    section("00", "웨이퍼에 직접 그리기 · 64 × 64 고정")
    # 재실행으로 iframe이 새로 떠도 그림이 날아가지 않도록 직전 상태를 넘겨준다
    drawn = _painter(key="painter", restore=st.session_state.get("painter_grid"), default=None)
    if drawn and drawn.get("grid"):
        st.session_state["painter_grid"] = drawn["grid"]
    saved = st.session_state.get("painter_grid")
    if saved:
        arr = M.grid_string_to_array(saved, 64)
        orig_img = M.display_image(arr, 256)
    else:
        st.info("캔버스에 불량 die를 칠하거나 예시 패턴 버튼을 누르면 바로 분석됩니다.")


# ------------------------------------------------------------------
# 추론
# ------------------------------------------------------------------
ready = arr is not None and arr.size > 0
probs = top = second = None
normal = defect = total = 0
cam_top = None
evidence = None
zones = []
summary = []

if ready:
    probs = M.predict(arr)
    order = np.argsort(probs)[::-1]
    top, second = int(order[0]), int(order[1])
    pred = M.CLASSES[top]
    normal, defect = int((arr == 1).sum()), int((arr == 2).sum())
    total = normal + defect
    ratio = defect / total * 100 if total else 0.0

    if total:
        zones = M.zone_yield(arr)
        summary = R.build_summary(normal / total * 100, defect, zones, pred)
    try:
        cam_top = cached_gradcam(arr.tobytes(), top)
        evidence = M.cam_evidence(arr, cam_top)
    except Exception as e:
        st.sidebar.warning(f"Grad-CAM 계산 중 오류가 났어요: {e}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**보고서**")
    try:
        st.sidebar.download_button(
            "PDF 보고서 다운로드",
            data=cached_pdf(png_bytes(orig_img), arr.tobytes(),
                            probs.astype(np.float32).tobytes(),
                            top, normal, defect, total),
            file_name="wafer_report.pdf", mime="application/pdf")
        st.sidebar.caption("예측 패턴의 공정 기인과 신뢰도 수치 비교가 함께 들어갑니다.")
    except ImportError:
        st.sidebar.caption("PDF 기능을 쓰려면 `pip install reportlab` 후 다시 실행하세요.")
    except Exception as e:
        st.sidebar.warning(f"PDF 생성 중 오류가 났어요: {e}")


# 그리기 모드에서는 캔버스 바로 아래에 결과를 한 줄로 보여준다.
# 스크롤하지 않고도 "무슨 패턴인지"를 바로 알 수 있게 하기 위함이다.
if mode == "직접 그리기" and ready:
    _p = K.PATTERNS[M.CLASSES[top]]
    _fam = K.family_of(M.CLASSES[top])
    _conf = R.confidence_label(probs[top])
    st.markdown(f"""
<div class="verdict">
  <div class="v-main">
    <span class="v-lab">예측 패턴</span>
    <span class="v-name">{esc(M.CLASSES[top])}</span>
    <span class="v-prob">{probs[top]*100:.1f}%</span>
  </div>
  <div class="v-rest">
    <span class="fam" style="background:{_fam['color']}">{esc(_fam['code'])} · {esc(_fam['name'])}</span>
    <span class="v-meta">신뢰도 {esc(_conf)}</span>
    <span class="v-meta">2순위 {esc(M.CLASSES[second])} {probs[second]*100:.1f}%</span>
    <span class="v-meta">이 패턴 F1 {_p['f1']:.3f}</span>
    <span class="v-meta">불량 die {defect:,} / {total:,}</span>
  </div>
</div>""", unsafe_allow_html=True)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)


def need_input():
    if mode == "이미지 업로드":
        st.info("왼쪽 사이드바에서 웨이퍼맵 이미지를 업로드하세요.")
    else:
        st.info("위 캔버스에 불량 die를 칠하거나 예시 패턴 버튼을 눌러 보세요.")


tabs = st.tabs(["분류 결과", "판단 근거", "공정 기인", "불량 분포 · 수율", "모델 정보"])

# ------------------------------------------------------------------
# 탭 1: 분류 결과
# ------------------------------------------------------------------
with tabs[0]:
    if not ready:
        need_input()
    else:
        left, right = st.columns([1.05, 1], gap="large")

        with left:
            section("01", "입력 및 전처리")
            a, b = st.columns(2)
            with a:
                st.image(orig_img, width=240)
                cap("그림 1. 입력 이미지")
            with b:
                st.image(M.display_image(arr), width=240)
                cap("그림 2. 전처리된 웨이퍼맵 (64×64)")
            legend_row()
            cap("64×64로 줄일 때 최근접 이웃을 씁니다. 셀 값 0·1·2는 범주형 상태라서 "
                "선형 보간을 쓰면 정상(1)과 불량(2) 사이에 존재하지 않는 1.5가 생깁니다.")

        with right:
            section("02", "분류 결과")
            conf = R.confidence_label(probs[top])
            st.markdown(f"""
<div class="mint-card">
  <div class="mc-label">Prediction</div>
  <div class="mc-value">{esc(M.CLASSES[top])}</div>
  <div class="mc-sub">{esc(K.PATTERNS[M.CLASSES[top]]["shape"])}</div>
  <div class="stat-row">
    <div><div class="stat-num">{probs[top]*100:.1f}%</div><div class="stat-label">예측 확률</div></div>
    <div><div class="stat-num{' bad' if conf == '낮음' else ''}">{conf}</div>
         <div class="stat-label">신뢰도</div></div>
    <div><div class="stat-num">{esc(M.CLASSES[second])}</div>
         <div class="stat-label">2순위 ({probs[second]*100:.1f}%)</div></div>
  </div>
</div>""", unsafe_allow_html=True)

            if probs[top] - probs[second] < 0.2:
                st.markdown(
                    f'<div class="note-card"><b>확인 필요</b> · 2순위 {esc(M.CLASSES[second])}'
                    f'({probs[second]*100:.1f}%)와 확률 차이가 작아 해석에 주의가 필요합니다.</div>',
                    unsafe_allow_html=True)

            df = pd.DataFrame({"패턴": M.CLASSES, "확률": probs})
            df["is_top"] = [i == top for i in range(len(M.CLASSES))]
            df = df.sort_values("확률", ascending=False)
            base = alt.Chart(df).encode(
                y=alt.Y("패턴:N", sort=None, title=None),
                x=alt.X("확률:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", title=None)))
            bars = base.mark_bar(cornerRadiusEnd=4).encode(
                color=alt.condition("datum.is_top", alt.value(ACCENT), alt.value(LIGHT)))
            labels = base.mark_text(align="left", dx=4, color="#555").encode(
                text=alt.Text("확률:Q", format=".1%"))
            st.altair_chart(style_chart((bars + labels).properties(height=290)))
            cap("그림 3. 패턴별 예측 확률")

# ------------------------------------------------------------------
# 탭 2: 판단 근거 (Grad-CAM)
# ------------------------------------------------------------------
with tabs[1]:
    if not ready:
        need_input()
    elif cam_top is None:
        st.warning("Grad-CAM을 계산하지 못했습니다. 사이드바의 오류 메시지를 확인해 주세요.")
    else:
        pred = M.CLASSES[top]
        section("03", "어느 부분을 보고 판단했는가")

        target = st.selectbox("근거를 확인할 패턴", M.CLASSES, index=top,
                              help="기본값은 모델이 예측한 패턴입니다. 다른 패턴을 고르면 "
                                   "그 패턴이라고 판단할 만한 영역을 보여줍니다.")
        t_idx = M.CLASSES.index(target)
        cam = cam_top if t_idx == top else cached_gradcam(arr.tobytes(), t_idx)
        ev = evidence if t_idx == top else M.cam_evidence(arr, cam)
        if t_idx != top:
            st.markdown(f'<div class="note-card"><b>참고</b> · 모델의 예측은 {esc(pred)}이고, '
                        f'지금은 {esc(target)}({probs[t_idx]*100:.1f}%) 기준으로 본 결과입니다.</div>',
                        unsafe_allow_html=True)

        g1, g2, g3 = st.columns(3, gap="medium")
        with g1:
            st.image(M.display_image(arr), width=250)
            cap("그림 4. 전처리된 웨이퍼맵")
        with g2:
            st.image(M.gradcam_overlay(arr, cam), width=250)
            cap(f"그림 5. Grad-CAM 히트맵 ({target} 기준)")
            st.markdown(
                '<div style="width:250px"><div style="height:10px;border-radius:5px;'
                'background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#ffff00,#ff0000,#7f0000)">'
                '</div><div style="display:flex;justify-content:space-between;font-size:.76rem;'
                'color:#8A96A3"><span>영향 낮음</span><span>영향 높음</span></div></div>',
                unsafe_allow_html=True)
        with g3:
            st.image(M.gradcam_focus(arr, cam), width=250)
            cap("그림 6. 주목한 곳만 또렷하게")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        verdict, zone_msg = K.cam_zone_verdict(target, ev["hot_zone"]) if ev["hot_zone"] else ("n/a", "")
        msg = R.build_evidence_msg(target, ev, total > 0)
        box = "ok-card" if verdict == "match" else ("note-card" if verdict == "mismatch" else "ok-card")
        st.markdown(f'<div class="{box}"><b>해석</b> · {esc(msg)}</div>', unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            stat_card([
                (f"{ev['hot_share']:.0f}%", "주목 영역이 웨이퍼에서 차지하는 비율", False),
                (f"{ev['hot_defect_rate']:.0f}%", "주목 영역 중 불량 die 비율", False),
                (f"{ev['coverage']:.0f}%", "불량 die 중 주목 영역에 든 비율", False),
            ], label="Attention")
            cap("Grad-CAM 값은 이미지마다 최댓값을 1로 맞춘 상대적 중요도이고, "
                "8×8 feature map을 늘려서 그린 것이라 경계가 흐릿합니다.")
        with c2:
            prof = pd.DataFrame(ev["zone_profile"])
            hot_i = int(prof["평균 중요도"].idxmax())
            show = pd.DataFrame({
                "영역": prof["영역"],
                "평균 중요도": [f"{v:.3f}" for v in prof["평균 중요도"]],
                "주목 die 수": prof["주목 die 수"],
                "영역 die 수": prof["영역 die 수"],
            })
            html_table(show, hl_mint=hot_i)
            cap("표 1. 영역별 Grad-CAM 중요도 — 영역마다 die 수가 달라 평균으로 비교했습니다.")

        if zone_msg:
            st.markdown("**예측 패턴과 주목 위치가 맞는지**")
            check_list([zone_msg])

        st.markdown("**해석 방법**")
        check_list([
            "히트맵이 붉은 곳이 모델이 크게 본 자리입니다. 그 자리가 예측 패턴의 위치와 맞으면 "
            "(예: Edge-Ring이면 가장자리) 올바른 근거로 판단한 것입니다.",
            "그림 6에서 또렷하게 남은 영역에 불량 die가 실제로 모여 있는지 보세요. "
            "엉뚱한 곳만 또렷하면 배경이나 전처리 영향을 받았을 수 있습니다.",
            "확률 차이가 작은 패턴끼리는 위 선택 상자로 바꿔 가며 비교하면 "
            "모델이 무엇 때문에 헷갈렸는지 볼 수 있습니다.",
        ])

# ------------------------------------------------------------------
# 탭 3: 공정 기인
# ------------------------------------------------------------------
with tabs[2]:
    if not ready:
        need_input()
    else:
        pred = M.CLASSES[top]
        p = K.PATTERNS[pred]
        fam = K.family_of(pred)
        section("04", "이 패턴은 어떤 공정에서 생기는가")

        st.markdown(
            f'<span class="fam" style="background:{fam["color"]}">'
            f'{esc(fam["code"])} · {esc(fam["name"])}</span>'
            f'<span style="margin-left:10px;color:#8A96A3;font-size:.86rem">'
            f'기하 결정성 {esc(fam["determinism"])}</span>', unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        colL, colR = st.columns([1.15, 1], gap="large")

        with colL:
            st.markdown(f"""
<dl class="kv">
  <dt>패턴 형태</dt><dd>{esc(p["shape"])}</dd>
  <dt>발생 원리</dt><dd>{esc(fam["principle"])}</dd>
  <dt>우선 점검</dt><dd>{esc(p["check"])}</dd>
</dl>""", unsafe_allow_html=True)

            if p["steps"]:
                st.markdown("**관련 공정 단계**")
                st.markdown('<div class="steps">' +
                            "".join(f'<span class="step">{esc(s)}</span>' for s in p["steps"]) +
                            "</div>", unsafe_allow_html=True)

            st.markdown("**거론되는 원인 후보**")
            check_list(p["causes"])
            st.markdown('<div class="note-card">공정 기인은 논문에서 정리한 문헌상의 원인 '
                        '후보입니다. 이미지만으로 원인을 확정할 수는 없으니 해당 로트의 '
                        '공정 이력과 함께 확인하세요.</div>', unsafe_allow_html=True)

        with colR:
            st.markdown("**이 예측을 얼마나 믿어도 되는가**")
            fmean = K.family_mean_f1(p["family"])
            rows = [
                (f"{pred} F1", f"{p['f1']:.3f}", f"전체 macro F1 {K.MODEL_MACRO_F1:.4f}",
                 f"{p['f1']-K.MODEL_MACRO_F1:+.3f}"),
                (f"{pred} F1", f"{p['f1']:.3f}", f"계열 {fam['code']} 평균 {fmean:.3f}",
                 f"{p['f1']-fmean:+.3f}"),
                ("F1 순위", f"9개 중 {p['rank']}위", "1위 Edge-Ring 0.983",
                 f"{p['f1']-0.983:+.3f}"),
                ("테스트 표본 수", f"{p['test_n']:,}장", f"전체 {K.TEST_TOTAL:,}장",
                 f"{p['test_n']/K.TEST_TOTAL*100:.1f}%"),
                ("학습 클래스 가중치", f"{p['weight']:.2f}", "평균 1.00", f"{p['weight']-1:+.2f}"),
            ]
            if p["precision"] is not None:
                rows.append(("정밀도 / 재현율", f"{p['precision']:.3f} / {p['recall']:.3f}", "—",
                             "재현율 우위" if p["recall"] > p["precision"] else "정밀도 우위"))
            html_table(pd.DataFrame(rows, columns=["비교 항목", "값", "기준", "차이"]),
                       left_cols=("비교 항목",))
            cap("표 2. 예측 신뢰도 수치 비교")

            check_list([K.reliability_note(pred), K.sample_size_note(pred),
                        K.improvement_advice(pred)])

        st.markdown("---")
        section("05", "공정 기인 계열별 성능 — 논문의 핵심 발견")

        ft = K.family_table()
        fdf = pd.DataFrame({
            "기인 계열": [r["계열"] for r in ft],
            "속한 패턴": [r["패턴"] for r in ft],
            "평균 F1": [f"{r['평균 F1']:.3f}" for r in ft],
            "기하 결정성": [r["기하 결정성"] for r in ft],
        })
        mine = next(i for i, r in enumerate(ft) if r["key"] == p["family"])

        fc1, fc2 = st.columns([1, 1], gap="large")
        with fc1:
            html_table(fdf, hl_mint=mine, left_cols=("기인 계열", "속한 패턴"))
            cap("표 3. 계열별 평균 F1 (현재 패턴이 속한 계열 강조)")
        with fc2:
            # Vega 축 라벨이 잘리는 일이 없도록 HTML 막대로 직접 그린다 (PPT와 같은 색)
            lo, hi = 0.84, 1.0
            rows_html = ""
            for c in K.CLASS_ORDER_BY_F1:
                pp, ff = K.PATTERNS[c], K.family_of(c)
                w = max(2.0, (pp["f1"] - lo) / (hi - lo) * 100)
                cur = ' style="font-weight:600"' if c == M.CLASSES[top] else ""
                rows_html += (
                    f'<div class="fbar"{cur}>'
                    f'<span class="fb-name">{esc(c)}</span>'
                    f'<span class="fb-track"><i style="width:{w:.1f}%;background:{ff["color"]}"></i></span>'
                    f'<span class="fb-val">{pp["f1"]:.3f}</span>'
                    f'<span class="fb-fam" style="color:{ff["color"]}">{esc(ff["code"])}</span>'
                    f"</div>")
            legend_html = "".join(
                f'<span class="fb-lg"><i style="background:{K.FAMILIES[k]["color"]}"></i>'
                f'{esc(K.FAMILIES[k]["code"])} {esc(K.FAMILIES[k]["name"])}</span>'
                for k in K.FAMILY_ORDER)
            st.markdown(f'<div class="fbars">{rows_html}</div>'
                        f'<div class="fb-legend">{legend_html}</div>', unsafe_allow_html=True)
            cap(f"그림 7. 클래스별 F1을 공정 기인 계열로 칠한 것 (가로축 {lo:.2f}~{hi:.2f})")

        check_list([
            "상위 두 자리는 회전 대칭 계열, 하위 두 자리는 기계적 접촉과 국소 확률 계열입니다. "
            "기하가 공정에 의해 결정되는 계열이 위로 갑니다.",
            f"표본 수로는 설명되지 않습니다. 테스트 22장뿐인 Near-full이 F1 0.936인데, "
            f"24배 많은 539장의 Loc은 0.861로 가장 낮습니다.",
            "그래서 성능이 낮은 패턴에 데이터를 더 모으는 처방은 계열 I·II에서만 듣습니다. "
            "계열 III·IV는 해상도 보증이나 로트·장비 이력 결합이 더 효율적입니다.",
        ])

# ------------------------------------------------------------------
# 탭 4: 불량 분포 · 수율
# ------------------------------------------------------------------
with tabs[3]:
    if not ready:
        need_input()
    elif total == 0:
        st.warning("웨이퍼 영역(정상/불량 die)을 인식하지 못했습니다. 이미지의 색상을 확인해 주세요.")
    else:
        pred = M.CLASSES[top]
        yield_pct = normal / total * 100
        grade = R.yield_grade(yield_pct)
        section("06", "불량 분포 · 수율 분석")
        stat_card([(f"{yield_pct:.1f}%", "웨이퍼 수율", False),
                   (grade, "수율 판정", grade == "불량"),
                   (f"{normal:,}", "정상 die", False),
                   (f"{defect:,}", "불량 die", True),
                   (f"{defect/total*100:.1f}%", "불량 비율", True)], label="Wafer Yield")
        cap("수율 = 정상 die ÷ (정상 die + 불량 die) × 100. "
            f"판정 기준(예시): {YIELD_GOOD:.0f}% 이상 양호, {YIELD_WARN:.0f}% 이상 주의, 미만 불량. "
            "64×64로 줄인 이미지 기준의 근사값이며, 실제 die 개수와는 다를 수 있습니다.")

        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.bar_chart(pd.Series((arr == 2).sum(axis=1), name="불량 수"), color=CORAL)
            cap("그림 8. 행(row)별 불량 die 수")
        with d2:
            st.bar_chart(pd.Series((arr == 2).sum(axis=0), name="불량 수"), color=CORAL)
            cap("그림 9. 열(column)별 불량 die 수")

        zdf = pd.DataFrame(zones)
        valid = zdf.dropna(subset=["수율(%)"])
        worst = valid.loc[valid["수율(%)"].idxmin()] if len(valid) else None

        zl, zr = st.columns(2, gap="large")
        with zl:
            show = pd.DataFrame({
                "영역": zdf["영역"], "정상 die": zdf["정상 die"], "불량 die": zdf["불량 die"],
                "수율(%)": ["-" if pd.isna(v) else f"{v:.1f}" for v in zdf["수율(%)"]],
                "불량 비중(%)": [f"{v:.1f}" for v in zdf["전체 불량 중 비중(%)"]],
            })
            hl = int(zdf.index[zdf["영역"] == worst["영역"]][0]) if worst is not None else None
            html_table(show, hl=hl)
            cap("표 4. 영역별 수율 (중심~가장자리를 반지름 기준 3등분, 가장 낮은 영역 강조)")
        with zr:
            if worst is not None:
                cdf = valid.copy()
                cdf["is_min"] = cdf["영역"] == worst["영역"]
                zbase = alt.Chart(cdf).encode(
                    x=alt.X("영역:N", sort=M.ZONE_BOUNDS and [z[0] for z in M.ZONE_BOUNDS],
                            title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("수율(%):Q", scale=alt.Scale(domain=[0, 100]), title="수율(%)"))
                zbars = zbase.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    color=alt.condition("datum.is_min", alt.value(CORAL), alt.value(ACCENT)))
                zlabels = zbase.mark_text(dy=-8, color="#555").encode(
                    text=alt.Text("수율(%):Q", format=".1f"))
                st.altair_chart(style_chart((zbars + zlabels).properties(height=260)))
                cap("그림 10. 영역별 수율")

        if summary:
            st.markdown("**분석 요약**")
            check_list(summary)

# ------------------------------------------------------------------
# 탭 5: 모델 정보
# ------------------------------------------------------------------
with tabs[4]:
    section("07", "모델 성능 (테스트 4,578장)")
    stat_card([(f"{K.MODEL_ACC*100:.2f}%", "Accuracy", False),
               (f"{K.MODEL_MACRO_F1:.4f}", "Macro F1", False),
               (f"{K.TEST_TOTAL:,}", "테스트 표본", False)], label="Test Set")

    m1, m2 = st.columns([1, 1], gap="large")
    with m1:
        f1 = pd.DataFrame({
            "패턴": K.CLASS_ORDER_BY_F1,
            "F1": [f"{K.PATTERNS[c]['f1']:.3f}" for c in K.CLASS_ORDER_BY_F1],
            "테스트 표본": [f"{K.PATTERNS[c]['test_n']:,}" for c in K.CLASS_ORDER_BY_F1],
            "기인 계열": [K.family_of(c)["code"] for c in K.CLASS_ORDER_BY_F1],
        })
        html_table(f1, hl=len(f1) - 1)
        cap("표 5. 클래스별 F1 (가장 낮은 패턴 강조)")
    with m2:
        ab = K.ABLATION
        st.markdown("**증강 · 클래스 가중치의 효과**")
        html_table(pd.DataFrame([
            ("정확도", f"{ab['before']['acc']*100:.2f}%", f"{ab['after']['acc']*100:.2f}%",
             f"+{(ab['after']['acc']-ab['before']['acc'])*100:.2f}%p"),
            ("macro F1", f"{ab['before']['macro_f1']:.4f}", f"{ab['after']['macro_f1']:.4f}",
             f"+{ab['after']['macro_f1']-ab['before']['macro_f1']:.4f}"),
        ], columns=["지표", "적용 전", "적용 후", "차이"]), left_cols=("지표",))
        cap("표 6. 동일 데이터 · 동일 테스트셋에서 두 기법만 제거한 비교")
        check_list([
            "macro F1의 상승률(+2.46%)이 정확도 상승률(+1.50%)을 상회합니다. "
            "개선이 표본이 적은 소수 클래스에 집중되었다는 뜻입니다.",
        ])

    st.markdown("---")
    st.markdown("**모델 구조**")
    arch = pd.DataFrame([
        ("입력", "— → 3", "64×64", "원-핫 3채널 (m⁰ = 3)"),
        ("Block 1", "3 → 32", "64×64 → 32×32", "점·선 등 단순 형태"),
        ("Block 2", "32 → 64", "32×32 → 16×16", "형태의 조합"),
        ("Block 3", "64 → 128", "16×16 → 8×8", "고리·덩어리 등 대역 형태"),
        ("Block 4", "128 → 128", "8×8 유지", "최종 특징 정제 · Grad-CAM 대상층"),
        ("GAP", "128 → 128", "8×8 → 1×1", "공간 차원 요약"),
        ("FC", "128 → 9", "—", "클래스 점수 (Dropout 0.3)"),
    ], columns=["블록", "채널", "해상도", "역할"])
    html_table(arch, left_cols=("역할",))
    cap("표 7. WaferCNN 구조. 한 블록은 [Conv2d(3×3, pad 1) → BatchNorm → ReLU] × 2입니다. "
        "블록 4 뒤에는 풀링을 두지 않아 8×8 해상도가 남고, Grad-CAM이 이 층을 씁니다.")

    for name, title in [("confusion_matrix.png", "그림 11. 혼동 행렬"),
                        ("training_curves.png", "그림 12. 학습 곡선")]:
        if os.path.exists(name):
            st.image(name, caption=title)

    with st.expander("CNN 구조 코드 보기"):
        st.code(inspect.getsource(M.WaferCNN), language="python")
