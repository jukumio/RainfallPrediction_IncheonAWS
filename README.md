# 도시침수 대비 단기 강우량 예측 (AWS 5분 해상도, 6-step 30분 예보)

본 레포지토리는 기상청 내륙 AWS(자동기상관측) 매분 자료를 사용하여 **현재 시각 t 기준 +5 ~ +30분 구간을 5분 간격으로 6개 스텝** 예측하는 Gradient Boosting Decision Tree(GBDT) 기반 Multi-Output 회귀 파이프라인입니다.

---

## 파이프라인 구성

### 1. 입력 피처 (features.py)

- 매분 AWS 자료를 **5분 인과 리샘플링**으로 집계합니다.
- 기본 관측값: `RN-15m`(강우), `HM`(습도), `PA`(현지기압), `PS`(해면기압), `TA`(기온), `TD`(이슬점), `WD/WS`(풍향·풍속), `WDS/WSS`(돌풍), `RE`(강우유무 플래그).
- 최대 **180분 Lookback** Lag·Rolling 통계.

### 2. 타깃 (6-step Multi-Output)

- `y_rn15_t+{5,10,15,20,25,30}m` — RN-15m 직접 예측 (`--target-mode r15`)
- 또는 5분 비중첩 증분(`y_r5_*`)을 예측 후 RN-15m으로 복원 (`--target-mode r5_recon`)

### 3. 모델

- **LightGBM**, **CatBoost**, **XGBoost** 3종을 동시에 학습하고 비교합니다.
- `direct` 모드: 스텝별 독립 6개 모델 + 스텝별 Early Stopping (기본값).
- `native` 모드: CatBoost MultiRMSE / XGBoost vector-leaf multi-output tree 지원.
- 손실함수: RMSE / Tweedie(영과잉 강우 분포 대응) / Huber / Quantile(상위 분위수 호우 경보).
- 고강우 샘플 가중치: `w = 1 + α · yᵝ` 형태로 극한강우 구간을 보강할 수 있습니다.
- 자동 비교 기준선: **Known-Overlap Persistence** (기관측 겹침 구간을 활용한 단순 지속성 예측).

### 4. 평가 (metrics.py)

- **정량 오차**: 전체·Wet-only·Heavy(≥5, 10mm) 각각에 대한 RMSE, MAE, R², Bias.
- **임계치 경보 탐지**: 0.5 / 5.0 / 10.0 / 15.0 mm 임계치별 POD, FAR, CSI (Schaefer, 1990).
- **스텝 분리 보고**: +5·+10분(기관측 겹침)과 +15·+20·+25·+30분(순수 미래 핵심 구간)을 분리 평가합니다.
- **이중 평가**: 전체 구간(Full) + 강우 기간(Rain-Event) 양쪽을 동시에 리포트합니다.

---

## 실행 예시

```bash
# 1) 기본 학습 (3모델 동시, 180분 Lookback, RMSE)
python3 train_gbdt.py \
  --data-dir ./data/incheon_aws \
  --lookback-min 180 \
  --out-dir ./outputs/gbdt_lb180_rmse

# 2) Tweedie 손실 + 극한강우 가중치
python3 train_gbdt.py \
  --data-dir ./data/incheon_aws \
  --objective tweedie \
  --intensity-weight-alpha 0.3 \
  --out-dir ./outputs/gbdt_lb180_tweedie_w1

# 3) Lookback 길이 비교(60/120/180분)
python3 train_gbdt.py --lookback-min 60  --out-dir ./outputs/gbdt_lb60
python3 train_gbdt.py --lookback-min 120 --out-dir ./outputs/gbdt_lb120
python3 train_gbdt.py --lookback-min 180 --out-dir ./outputs/gbdt_lb180

# 4) 서울 내륙 AWS Zero-shot 전이 평가 (학습 없이 평가만)
python3 train_gbdt.py \
  --eval-only \
  --model-dir ./outputs/gbdt_lb180_rmse \
  --test-path ./data/seoul_aws/test.parquet \
  --out-dir ./outputs/seoul_zeroshot
```
\