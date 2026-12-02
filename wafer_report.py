"""
wafer_report.py — 분석 결과를 PDF 보고서로 만든다.

논문(7조, 2026)의 공정 기인 분석을 함께 실어, 예측된 패턴이 어떤 공정에서
생기는지와 그 예측을 얼마나 믿어도 되는지를 수치로 비교한다.
"""
import os
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

import wafer_knowledge as K
from wafer_model import CLASSES, display_image, gradcam_focus, gradcam_overlay

TEAM = "7조"
ACCENT, MINT_BG, CORAL, LIGHT = "#22B59B", "#E2F6F2", "#F16951", "#DCE3E8"
YIELD_GOOD, YIELD_WARN = 95.0, 85.0


def yield_grade(y: float) -> str:
    return "양호" if y >= YIELD_GOOD else "주의" if y >= YIELD_WARN else "불량"


def confidence_label(p: float) -> str:
    return "높음" if p >= 0.8 else "보통" if p >= 0.5 else "낮음"


def fmt_p(p: float) -> str:
    """확률 표기: 100.0%/0.0% 같은 극단값은 '99.9% 이상', '0.1% 미만'으로."""
    if p >= 0.9995:
        return "99.9% 이상"
    if p < 0.0005:
        return "0.1% 미만"
    return f"{p * 100:.1f}%"


# ------------------------------------------------------------------
# 한글 폰트
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_FONT_CACHE = None


def _register_korean_font():
    """PDF에 쓸 한글 폰트를 등록하고 (본문, 볼드) 폰트 이름을 돌려준다.

    fonts/ 폴더에 NanumGothic을 동봉해 두었으므로 어느 환경에서도 한글이 깨지지 않는다.
    시스템에 설치된 폰트가 있으면 그쪽을 먼저 쓴다.
    """
    global _FONT_CACHE
    if _FONT_CACHE:
        return _FONT_CACHE

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    # (본문, 볼드) 후보 — 앞에서부터 쓸 수 있는 것을 고른다
    pairs = [
        ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf",      # packages.txt: fonts-nanum
         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
        (os.path.join(_HERE, "fonts", "NanumGothic.ttf"),        # 앱에 동봉한 폰트
         os.path.join(_HERE, "fonts", "NanumGothic-Bold.ttf")),
        ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"),   # Windows
        ("/Library/Fonts/AppleGothic.ttf", None),                           # macOS
    ]
    for regular, bold in pairs:
        if not (regular and os.path.exists(regular)):
            continue
        try:
            pdfmetrics.registerFont(TTFont("KR", regular))
        except Exception:
            continue
        name_b = "KR"
        if bold and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("KR-Bold", bold))
                name_b = "KR-Bold"
            except Exception:
                pass
        # <b> 태그가 볼드 폰트를 쓰도록 연결
        pdfmetrics.registerFontFamily("KR", normal="KR", bold=name_b,
                                      italic="KR", boldItalic=name_b)
        _FONT_CACHE = ("KR", name_b)
        return _FONT_CACHE

    # 마지막 수단: 내장 CID 폰트 (일부 뷰어에서 글자가 안 보일 수 있다)
    pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
    _FONT_CACHE = ("HYSMyeongJo-Medium", "HYSMyeongJo-Medium")
    return _FONT_CACHE


# ------------------------------------------------------------------
# 해석 문장 (화면과 PDF가 같이 쓴다)
# ------------------------------------------------------------------
def build_summary(yield_pct, defect, zones, pred) -> list:
    """수율 분석 요약 문장."""
    valid = [z for z in zones if z["수율(%)"] is not None]
    if not valid:
        return []
    worst = min(valid, key=lambda z: z["수율(%)"])
    lines = [
        f"웨이퍼 전체 수율은 {yield_pct:.1f}%({yield_grade(yield_pct)})이며, "
        f"불량 die {defect}개로 인한 수율 손실은 {100 - yield_pct:.1f}%p입니다.",
        f"수율이 가장 낮은 영역은 {worst['영역']}({worst['수율(%)']:.1f}%)이고, "
        f"전체 불량 die의 {worst['전체 불량 중 비중(%)']:.1f}%가 이 영역에 있습니다. "
        "(영역마다 die 수가 달라 수율로 비교했습니다.)",
    ]
    exp = K.expected_zone(pred)
    if exp:
        if exp == worst["영역"]:
            lines.append(f"예측 패턴({pred})은 {exp}에 불량이 몰리는 형태로, "
                         "영역별 수율 분포와 일치합니다.")
        else:
            lines.append(f"예측 패턴({pred})은 {exp}에 불량이 몰리는 형태인데 "
                         f"수율이 가장 낮은 영역은 {worst['영역']}입니다. "
                         "복합 패턴이거나 분류 확신이 낮을 수 있으니 전처리 맵을 함께 확인하세요.")
    elif pred == "none":
        lines.append("특이한 불량 패턴이 없다고 예측했습니다.")
    else:
        lines.append(f"예측 패턴({pred})은 중심·중간·가장자리 구분으로 설명되지 않는 "
                     "형태라, 영역별 수율은 참고용으로 보세요.")
    return lines


def build_evidence_msg(pred: str, ev: dict, has_total: bool) -> str:
    """Grad-CAM 근거를 한 문단으로.

    세 가지를 함께 본다.
      ① 주목 영역의 불량 밀도가 웨이퍼 평균보다 높은가 (lift)
      ② 불량 die 중 몇 %가 주목 영역 안에 들어왔는가 (coverage)
      ③ 가장 주목한 영역이 그 패턴의 기대 영역과 맞는가 (zone)
    한 가지만 보면 Edge-Ring처럼 불량대가 넓은 패턴을 잘못 깎아내리게 된다.
    """
    if not has_total:
        return "die를 인식하지 못해 근거를 해석할 수 없습니다."
    if ev["hot_px"] == 0:
        return "Grad-CAM에서 뚜렷하게 주목한 영역이 나타나지 않았습니다."
    if pred == "Near-full":
        return ("Near-full은 웨이퍼 대부분이 불량이라, 주목 영역과 불량 die 위치를 "
                "구분해서 해석하기 어렵습니다.")

    head = (f"모델이 크게 주목한 영역(중요도 0.5 이상)은 웨이퍼의 {ev['hot_share']:.0f}%이고, "
            f"이 영역의 불량 die 비율은 {ev['hot_defect_rate']:.0f}%로 "
            f"웨이퍼 전체 평균({ev['base_defect_rate']:.0f}%)의 {ev['lift']:.1f}배입니다. "
            f"전체 불량 die의 {ev['coverage']:.0f}%가 이 영역 안에 들어옵니다. ")

    zone_ok = False
    exp = K.expected_zone(pred)
    if exp and ev.get("hot_zone") == exp:
        zone_ok = True

    strong = (ev["lift"] >= 1.5
              or ev["hot_defect_rate"] - ev["base_defect_rate"] >= 15
              or ev["coverage"] >= 60)

    if strong and zone_ok:
        head += (f"가장 주목한 영역도 {exp}로 {pred}의 기대 위치와 맞아떨어지므로, "
                 "모델이 올바른 근거로 판단했다고 볼 수 있습니다.")
    elif strong:
        head += (f"모델이 불량 die가 모인 위치를 근거로 {pred}(으)로 "
                 "판단했다고 볼 수 있습니다.")
    elif zone_ok:
        head += (f"불량 밀도 차이는 뚜렷하지 않지만 가장 주목한 영역이 {exp}로 "
                 f"{pred}의 기대 위치와 맞습니다. 불량대가 넓은 패턴에서 흔히 나타나는 "
                 "모습이니 전처리 맵과 함께 보세요.")
    else:
        head += ("판단 근거가 불량 die의 위치와 뚜렷하게 연결되지 않으니 "
                 "결과를 신중하게 해석하세요.")
    return head


def build_process_lines(pred: str, ev: dict | None) -> list:
    """공정 기인 해석 문장."""
    p = K.PATTERNS[pred]
    fam = K.family_of(pred)
    lines = []
    if pred == "none":
        lines.append("특이한 공간 패턴이 관찰되지 않아 특정 공정 단계를 지목하지 않습니다.")
    else:
        lines.append(f"{pred}은 {p['shape']} 형태이며, 공정 기인으로는 "
                     f"{fam['code']} {fam['name']} 계열에 속합니다.")
        lines.append(fam["principle"])
        if p["steps"]:
            lines.append("관련 공정 단계: " + " · ".join(p["steps"]))
    lines.append(K.reliability_note(pred))
    lines.append(K.sample_size_note(pred))
    if ev and ev.get("hot_zone"):
        verdict, msg = K.cam_zone_verdict(pred, ev["hot_zone"])
        lines.append(msg)
    lines.append(K.improvement_advice(pred))
    return lines


# ------------------------------------------------------------------
# PDF
# ------------------------------------------------------------------
def build_pdf(orig, arr, probs, top, normal, defect, total,
              zones, summary, cam=None, evidence=None) -> bytes:
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak,
                                    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    font, font_b = _register_korean_font()

    mint, mint_bg = colors.HexColor(ACCENT), colors.HexColor(MINT_BG)
    coral, coral_bg = colors.HexColor(CORAL), colors.HexColor("#FDEDEA")
    light, ink = colors.HexColor(LIGHT), colors.HexColor("#2B2F33")
    grey, row_bg = colors.HexColor("#8A96A3"), colors.HexColor("#F5F8FA")
    W = 174 * mm

    def ps(name, **kw):
        return ParagraphStyle(name,
                              fontName=kw.pop("fontName", font),
                              textColor=kw.pop("textColor", ink), **kw)

    title = ps("title", fontSize=20, leading=26, fontName=font_b)
    sub = ps("sub", fontSize=9, leading=13, textColor=grey)
    h2 = ps("h2", fontSize=12, leading=16, textColor=mint, fontName=font_b)
    body = ps("body", fontSize=9.5, leading=15)
    bullet = ps("bullet", fontSize=9.5, leading=15, leftIndent=12, bulletIndent=0, spaceAfter=3)
    small = ps("small", fontSize=8, leading=11, textColor=grey)
    cap_c = ps("cap_c", fontSize=8, leading=11, textColor=grey, alignment=TA_CENTER)
    cell = ps("cell", fontSize=8.5, leading=12)
    cell_c = ps("cell_c", fontSize=8.5, leading=12, alignment=TA_CENTER)
    k_lab = ps("k_lab", fontSize=8.5, leading=12, textColor=mint, alignment=TA_CENTER)
    k_val = ps("k_val", fontSize=22, leading=28, alignment=TA_CENTER, fontName=font_b)
    k_sub = ps("k_sub", fontSize=8.5, leading=12,
               textColor=colors.HexColor("#555555"), alignment=TA_CENTER)

    def img_flowable(pil_img, max_w, max_h):
        buf = BytesIO()
        pil_img.convert("RGB").save(buf, format="PNG")
        buf.seek(0)
        w, h = pil_img.size
        s = min(max_w / w, max_h / h)
        return RLImage(buf, width=w * s, height=h * s)

    def heading(text):
        t = Table([[Paragraph(text, h2)]], colWidths=[W])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.8, mint),
                               ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                               ("TOPPADDING", (0, 0), (-1, -1), 0)]))
        return t

    def note(text, bg=mint_bg):
        t = Table([[Paragraph(text, body)]], colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                               ("LEFTPADDING", (0, 0), (-1, -1), 12),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 7),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        return t

    def prob_bar(p, width=76 * mm, height=4 * mm):
        d = Drawing(width, height)
        d.add(Rect(0, 0, width, height, fillColor=light, strokeColor=None))
        if p > 0:
            d.add(Rect(0, 0, max(width * float(p), 0.6 * mm), height,
                       fillColor=mint, strokeColor=None))
        d.hAlign = "LEFT"
        return d

    def base_tbl_style(extra=None):
        s = [("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
             ("BACKGROUND", (0, 0), (-1, 0), mint), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("FONTNAME", (0, 0), (-1, 0), font_b),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, row_bg]),
             ("LINEBELOW", (0, 1), (-1, -1), 0.4, light),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
        return s + (extra or [])

    gap = Spacer(1, 14)
    pred = CLASSES[top]
    conf = confidence_label(probs[top])
    order = np.argsort(probs)[::-1]
    second = int(order[1])
    has_total = total > 0
    yield_pct = normal / total * 100 if has_total else None
    grade = yield_grade(yield_pct) if has_total else None
    ratio = defect / total * 100 if has_total else None

    # ---------- 머리말 ----------
    head = Table([[None, [Paragraph("웨이퍼맵 불량 패턴 분석 보고서", title),
                          Paragraph(datetime.now().strftime("작성 일시 %Y-%m-%d %H:%M")
                                    + f"  ·  {TEAM}", sub)]]],
                 colWidths=[3 * mm, W - 3 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), mint),
                              ("LEFTPADDING", (1, 0), (1, 0), 10),
                              ("LEFTPADDING", (0, 0), (0, 0), 0),
                              ("RIGHTPADDING", (0, 0), (0, 0), 0),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))

    def kpi(label, value, color, subtext):
        return [Paragraph(label, k_lab),
                Paragraph(f"<font color='{color}'>{escape(value)}</font>", k_val),
                Paragraph(escape(subtext), k_sub)]

    ycolor = ACCENT if grade == "양호" else CORAL
    cards = Table([[
        kpi("예측 패턴", pred, ACCENT, f"확률 {fmt_p(probs[top])} · 신뢰도 {conf}"),
        kpi("웨이퍼 수율", f"{yield_pct:.1f}%" if has_total else "-", ycolor,
            f"판정 {grade}" if has_total else "die를 인식하지 못함"),
        kpi("불량 die 비율", f"{ratio:.1f}%" if has_total else "-", CORAL,
            f"불량 {defect} / 전체 {total}"),
    ]], colWidths=[W / 3] * 3)
    cards.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), mint_bg),
                               ("LINEAFTER", (0, 0), (1, 0), 8, colors.white),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 11),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))

    story = [head, Spacer(1, 12), cards, gap]
    sec_no = 0

    def next_heading(text):
        nonlocal sec_no
        sec_no += 1
        return heading(f"{sec_no}. {text}")

    # ---------- 종합 해석 ----------
    fam = K.family_of(pred)
    lines = []
    if has_total:
        lines.append(f"이 웨이퍼는 {pred} 패턴으로 분류되었고(확률 {fmt_p(probs[top])}, 신뢰도 {conf}), "
                     f"수율은 {yield_pct:.1f}%로 '{grade}' 수준입니다.")
    else:
        lines.append(f"이 웨이퍼는 {pred} 패턴으로 분류되었습니다"
                     f"(확률 {fmt_p(probs[top])}, 신뢰도 {conf}).")
    if pred != "none":
        lines.append(f"{pred}은 공정 기인으로 {fam['code']} {fam['name']} 계열이며, "
                     + ("관련 공정 단계는 " + " · ".join(K.PATTERNS[pred]["steps"]) + "입니다."
                        if K.PATTERNS[pred]["steps"] else ""))
    lines += summary
    sec0 = [next_heading("종합 해석"), Spacer(1, 8)]
    sec0 += [Paragraph(escape(t), bullet, bulletText="•") for t in lines]
    story += [KeepTogether(sec0), gap]

    # ---------- 입력 및 판단 근거 ----------
    prep = display_image(arr)
    items = [(orig, "그림 1. 업로드한 원본 이미지"), (prep, "그림 2. 전처리된 웨이퍼맵 (64×64)")]
    if cam is not None:
        items.append((gradcam_overlay(arr, cam), f"그림 3. Grad-CAM ({pred} 기준)"))
        items.append((gradcam_focus(arr, cam), "그림 4. 주목 영역만 또렷하게"))
    cw = W / len(items)
    pics = Table([[img_flowable(p, 40 * mm, 40 * mm) for p, _ in items],
                  [Paragraph(c, cap_c) for _, c in items]], colWidths=[cw] * len(items))
    pics.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                              ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, 0), 8),
                              ("BOTTOMPADDING", (0, 0), (-1, 0), 3)]))
    sec1 = [next_heading("입력 및 판단 근거"), pics]
    if evidence is not None and has_total:
        sec1 += [Spacer(1, 4),
                 note("<b>해석</b>  " + escape(build_evidence_msg(pred, evidence, has_total)))]
        zp = evidence.get("zone_profile") or []
        if zp:
            zrows = [["영역", "평균 중요도", "주목 die 수", "영역 die 수"]]
            for z in zp:
                zrows.append([z["영역"], f"{z['평균 중요도']:.3f}",
                              str(z["주목 die 수"]), str(z["영역 die 수"])])
            zt = Table(zrows, colWidths=[30 * mm, 30 * mm, 30 * mm, 30 * mm])
            hotz = evidence.get("hot_zone")
            extra = []
            for r, z in enumerate(zp, start=1):
                if z["영역"] == hotz:
                    extra += [("BACKGROUND", (0, r), (-1, r), mint_bg),
                              ("TEXTCOLOR", (0, r), (-1, r), mint)]
            zt.setStyle(TableStyle(base_tbl_style(
                [("ALIGN", (0, 0), (-1, -1), "CENTER")] + extra)))
            sec1 += [Spacer(1, 8), zt, Spacer(1, 3),
                     Paragraph("표 1. 영역별 Grad-CAM 중요도 (영역마다 die 수가 달라 "
                               "평균으로 비교 · 가장 높은 영역 강조)", small)]
    story += [KeepTogether(sec1), PageBreak()]

    # ---------- 분류 결과 ----------
    rows = [["순위", "패턴", "확률", "분포"]]
    for r, i in enumerate(order[:3]):
        rows.append([str(r + 1), CLASSES[i], fmt_p(probs[i]), prob_bar(probs[i])])
    rest = float(probs[order[3:]].sum())
    rows.append(["-", f"나머지 {len(CLASSES) - 3}개 합계", fmt_p(rest), prob_bar(rest)])
    ct = Table(rows, colWidths=[16 * mm, 46 * mm, 32 * mm, 80 * mm])
    ct.setStyle(TableStyle(base_tbl_style([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 1), (2, 1), mint),
        ("ALIGN", (0, 0), (2, -1), "CENTER"), ("ALIGN", (3, 0), (3, -1), "LEFT"),
        ("LEFTPADDING", (3, 0), (3, -1), 6)])))
    sec2 = [next_heading("분류 결과"), Spacer(1, 8), ct, Spacer(1, 3),
            Paragraph("표 2. 상위 3개 예측 패턴 (나머지 패턴은 합계로 표시)", small)]
    if probs[top] - probs[second] < 0.2:
        sec2 += [Spacer(1, 6),
                 note(f"<b>확인 필요</b>  2순위 {escape(CLASSES[second])}"
                      f"({fmt_p(probs[second])})와 확률 차이가 작아 해석에 주의가 필요합니다.",
                      coral_bg)]
    story += [KeepTogether(sec2), gap]

    # ---------- 공정 기인 분석 ----------
    p = K.PATTERNS[pred]
    sec3 = [next_heading("공정 기인 분석"), Spacer(1, 8)]

    info_rows = [
        ["기인 계열", f"{fam['code']} {fam['name']} (기하 결정성 {fam['determinism']})"],
        ["패턴 형태", p["shape"]],
        ["관련 공정 단계", " · ".join(p["steps"]) if p["steps"] else "해당 없음"],
        ["우선 점검 항목", p["check"]],
    ]
    it = Table([[Paragraph(a, cell), Paragraph(b, cell)] for a, b in info_rows],
               colWidths=[34 * mm, W - 34 * mm])
    it.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (0, -1), mint_bg), ("TEXTCOLOR", (0, 0), (0, -1), mint),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, light),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    sec3 += [it, Spacer(1, 10)]

    sec3 += [Paragraph("거론되는 원인 후보", body), Spacer(1, 3)]
    sec3 += [Paragraph(escape(c), bullet, bulletText="•") for c in p["causes"]]
    story += [KeepTogether(sec3), Spacer(1, 10)]

    # 계열 비교표 — 논문의 핵심 발견을 수치로
    ftab = K.family_table()
    frows = [["기인 계열", "속한 패턴", "평균 F1", "기하 결정성"]]
    for r in ftab:
        frows.append([r["계열"], r["패턴"], f"{r['평균 F1']:.3f}", r["기하 결정성"]])
    ft = Table([[Paragraph(c, cell_c if i != 1 else cell) for i, c in enumerate(row)]
                for row in frows],
               colWidths=[36 * mm, 68 * mm, 26 * mm, 26 * mm])
    extra = []
    for r, row in enumerate(ftab, start=1):
        if row["key"] == p["family"]:
            extra += [("BACKGROUND", (0, r), (-1, r), mint_bg)]
    ft.setStyle(TableStyle(base_tbl_style(extra)))
    story += [ft, Spacer(1, 3),
              Paragraph("표 3. 공정 기인 계열별 평균 F1 (현재 패턴이 속한 계열 강조). "
                        "기하가 공정에 의해 결정되는 계열이 상위, 사건마다 모양이 달라지는 "
                        "계열이 하위를 이룬다.", small), Spacer(1, 10)]

    # 이 패턴의 신뢰도 수치 비교
    cmp_rows = [["비교 항목", "값", "기준", "차이"]]
    cmp_rows.append([f"{pred} F1", f"{p['f1']:.3f}",
                     f"전체 macro F1 {K.MODEL_MACRO_F1:.4f}",
                     f"{p['f1'] - K.MODEL_MACRO_F1:+.3f}"])
    fmean = K.family_mean_f1(p["family"])
    cmp_rows.append([f"{pred} F1", f"{p['f1']:.3f}",
                     f"계열 {fam['code']} 평균 {fmean:.3f}", f"{p['f1'] - fmean:+.3f}"])
    cmp_rows.append([f"{pred} F1 순위", f"9개 중 {p['rank']}위",
                     "1위 Edge-Ring 0.983", f"{p['f1'] - 0.983:+.3f}"])
    cmp_rows.append(["테스트 표본 수", f"{p['test_n']:,}장",
                     f"전체 {K.TEST_TOTAL:,}장",
                     f"{p['test_n'] / K.TEST_TOTAL * 100:.1f}%"])
    cmp_rows.append(["학습 클래스 가중치", f"{p['weight']:.2f}",
                     "평균 1.00", f"{p['weight'] - 1:+.2f}"])
    if p["precision"] is not None:
        cmp_rows.append(["정밀도 / 재현율",
                         f"{p['precision']:.3f} / {p['recall']:.3f}",
                         "—", "재현율 우위" if p["recall"] > p["precision"] else "정밀도 우위"])
    cm = Table([[Paragraph(c, cell_c) for c in row] for row in cmp_rows],
               colWidths=[40 * mm, 38 * mm, 58 * mm, 38 * mm])
    cm.setStyle(TableStyle(base_tbl_style()))
    story += [cm, Spacer(1, 3),
              Paragraph(f"표 4. {pred} 예측의 신뢰도 수치 비교 "
                        f"(모델 전체: 정확도 {K.MODEL_ACC * 100:.2f}%, "
                        f"macro F1 {K.MODEL_MACRO_F1:.4f}, 테스트 {K.TEST_TOTAL:,}장)", small),
              Spacer(1, 10)]

    for t in build_process_lines(pred, evidence):
        story.append(Paragraph(escape(t), bullet, bulletText="•"))
    story += [Spacer(1, 6),
              note("<b>주의</b>  공정 기인은 논문에서 정리한 문헌상의 원인 후보이며, "
                   "이미지만으로 원인을 확정할 수는 없습니다. 해당 로트의 공정 이력과 "
                   "함께 확인하세요.", coral_bg), gap]

    # ---------- 불량 분포 및 수율 ----------
    if has_total:
        valid = [z for z in zones if z["수율(%)"] is not None]
        worst_name = min(valid, key=lambda z: z["수율(%)"])["영역"] if valid else None
        zt_rows = [["영역", "정상 die", "불량 die", "수율(%)", "비중(%)"]]
        for z in zones:
            zt_rows.append([z["영역"], str(z["정상 die"]), str(z["불량 die"]),
                            "-" if z["수율(%)"] is None else f"{z['수율(%)']:.1f}",
                            f"{z['전체 불량 중 비중(%)']:.1f}"])
        zt = Table(zt_rows, colWidths=[18 * mm, 17 * mm, 17 * mm, 16 * mm, 16 * mm])
        extra = []
        for r, z in enumerate(zones, start=1):
            if z["영역"] == worst_name:
                extra += [("BACKGROUND", (0, r), (-1, r), coral_bg),
                          ("TEXTCOLOR", (0, r), (-1, r), coral)]
        zt.setStyle(TableStyle(base_tbl_style(
            [("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 0), (-1, -1), 8.5)] + extra)))

        cw_, ch_ = 84 * mm, 54 * mm
        chart = Drawing(cw_, ch_)
        bc = VerticalBarChart()
        bc.x, bc.y, bc.width, bc.height = 32, 22, cw_ - 46, ch_ - 40
        bc.data = [[float(z["수율(%)"] or 0) for z in zones]]
        bc.categoryAxis.categoryNames = [z["영역"] for z in zones]
        bc.categoryAxis.labels.fontName = font
        bc.categoryAxis.labels.fontSize = 8
        bc.valueAxis.valueMin, bc.valueAxis.valueMax, bc.valueAxis.valueStep = 0, 100, 20
        bc.valueAxis.labels.fontName = font
        bc.valueAxis.labels.fontSize = 7
        bc.valueAxis.gridStrokeColor = light
        bc.valueAxis.visibleGrid = True
        bc.bars.strokeColor = None
        bc.bars[0].fillColor = mint
        for i, z in enumerate(zones):
            if z["영역"] == worst_name:
                bc.bars[(0, i)].fillColor = coral
        bc.barWidth = 18
        bc.barLabelFormat = "%.1f"
        bc.barLabels.fontName = font
        bc.barLabels.fontSize = 8
        bc.barLabels.nudge = 7
        chart.add(bc)
        chart.add(String(0, ch_ - 8, "수율(%)", fontName=font, fontSize=8, fillColor=grey))

        both = Table([[zt, chart],
                      [Paragraph("표 5. 영역별 수율 (반지름 3등분, 비중=전체 불량 중 비율)", cap_c),
                       Paragraph("그림 5. 영역별 수율 (가장 낮은 영역 강조)", cap_c)]],
                     colWidths=[W / 2, W / 2])
        both.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                  ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                                  ("VALIGN", (0, 1), (-1, 1), "TOP"),
                                  ("TOPPADDING", (0, 1), (-1, 1), 4)]))
        story += [KeepTogether([next_heading("불량 분포 및 수율"), Spacer(1, 8),
                                Paragraph(f"정상 die {normal}개 / 불량 die {defect}개 / "
                                          f"전체 {total}개 · 웨이퍼 수율 {yield_pct:.1f}% ({grade})",
                                          body),
                                Spacer(1, 6), both]), gap]

    story += [Spacer(1, 10), Paragraph(
        f"본 보고서는 WM-811K로 학습한 CNN(테스트 정확도 {K.MODEL_ACC * 100:.2f}%, "
        f"macro F1 {K.MODEL_MACRO_F1:.4f})의 예측 결과이며, 64×64로 줄인 이미지 기준의 "
        f"근사값입니다. 수율 판정 기준({YIELD_GOOD:.0f}% 이상 양호, {YIELD_WARN:.0f}% 이상 주의)은 "
        "예시입니다. Grad-CAM은 모델이 주목한 위치를 보여줄 뿐 불량의 원인을 증명하지는 "
        "않습니다. 공정 기인 해석은 문헌 기반이며 인과 검증이 아닙니다.", small)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(light)
        canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
        canvas.setFont(font, 7.5)
        canvas.setFillColor(grey)
        canvas.drawString(18 * mm, 9.5 * mm, f"웨이퍼맵 불량 패턴 분석 보고서 · {TEAM}")
        canvas.drawRightString(A4[0] - 18 * mm, 9.5 * mm, f"{doc.page}")
        canvas.restoreState()

    out = BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                      topMargin=16 * mm, bottomMargin=20 * mm,
                      title="웨이퍼맵 불량 패턴 분석 보고서").build(
        story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
