# 웨이퍼맵 불량 패턴 분류 (Streamlit)

WM-811K로 학습한 CNN이 웨이퍼맵 불량 패턴을 분류하고,
**어느 부분을 보고 판단했는지(Grad-CAM)** 와 **그 패턴이 어떤 공정에서 생기는지(공정 기인)** 를
함께 보여줍니다.

## 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

`best_model.pt` 가 `app.py` 와 같은 폴더에 있어야 합니다.

## 파일 구성

| 파일 | 역할 |
| --- | --- |
| `app.py` | 화면 전체 |
| `wafer_model.py` | 모델 · 전처리 · Grad-CAM · 영역 분석 |
| `wafer_knowledge.py` | 논문의 공정 기인 분석 결과 (패턴별 공정 단계 · 원인 · 성능 수치) |
| `wafer_report.py` | PDF 보고서 |
| `wafer_painter/` | 64×64 웨이퍼 그리기 컴포넌트 (HTML/JS) |
| `fonts/` | PDF용 한글 폰트 (NanumGothic, OFL) |
| `best_model.pt` | 학습된 가중치 |

`confusion_matrix.png`, `training_curves.png` 를 같은 폴더에 넣으면
'모델 정보' 탭에 자동으로 표시됩니다.

## 입력 두 가지

- **이미지 업로드** — 보라(바깥) / 청록(정상 die) / 노랑(불량 die) 색 기준의 웨이퍼맵 이미지
- **직접 그리기** — 64×64 캔버스에 불량 die를 칠하거나 예시 패턴 9종 버튼 사용

## 탭 구성

1. **분류 결과** — 입력·전처리, 예측 패턴과 9개 패턴 확률
2. **판단 근거** — Grad-CAM 히트맵, 주목 영역만 또렷하게, 영역별 중요도, 기대 위치와 일치하는지
3. **공정 기인** — 패턴의 공정 단계·원인 후보·점검 항목, 예측 신뢰도 수치 비교, 계열별 성능
4. **불량 분포 · 수율** — 행·열별 불량 분포, 영역별 수율
5. **모델 정보** — 클래스별 F1, 절제 실험, 모델 구조

## 배포 (Streamlit Community Cloud)

이 폴더를 GitHub 저장소에 올리고 share.streamlit.io 에서 `app.py` 를 지정하면 됩니다.
`packages.txt` 의 `fonts-nanum` 이 설치되며, 없더라도 `fonts/` 의 동봉 폰트로 PDF가 생성됩니다.

## 주의

- 수율 판정 기준(95% 이상 양호, 85% 이상 주의)은 예시 값입니다. 과제에 맞게 `wafer_report.py` 의
  `YIELD_GOOD`, `YIELD_WARN` 을 조정하세요.
- 공정 기인은 논문에서 정리한 문헌상의 원인 후보이며, 이미지만으로 원인을 확정할 수 없습니다.
- Grad-CAM은 모델이 주목한 위치를 보여줄 뿐 불량의 원인을 증명하지 않습니다.
