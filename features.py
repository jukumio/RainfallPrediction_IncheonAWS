#!/usr/bin/env python3
"""
기상청 내륙 AWS 1분 자료 -> 5분 해상도 인과 리샘플링, 기상 파생변수 생성,
최대 180분 Lookback 피처 및 6-step(30분) Multi-Output 타깃, 강우 기간 Stride-1 마스크 생성 모듈.

주요 설계 원칙:
- Station-Agnostic: 지점번호(STN) 및 절대좌표를 입력 피처(X)에 포함하지 않아
  인천 내륙 AWS 학습 모델을 서울 내륙 AWS로 Zero-shot 전이 가능.
- Strictly Causal: 모든 5분 리샘플링 및 Lag/Rolling 통계는 현재 시각 t 이하의 관측만 사용.
- No Cross-Station Bleeding: 모든 리샘플링·Shift·Rolling·강우 마스크는 지점(STN)별 독립 수행.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


STEP_MINUTES = 5
HORIZON_STEPS = 6  # 5, 10, 15, 20, 25, 30분
HORIZON_MINUTES = [STEP_MINUTES * k for k in range(1, HORIZON_STEPS + 1)]
TARGET_COLS = [f"y_rn15_t+{m}m" for m in HORIZON_MINUTES]
R5_TARGET_COLS = [f"y_r5_t+{m}m" for m in HORIZON_MINUTES]

# 기상청 AWS 매분자료 컬럼명 표준화 매핑
RAW_COL_ALIASES: Dict[str, str] = {
    "rn15m": "RN-15m",
    "rn_15m": "RN-15m",
    "RN_15m": "RN-15m",
    "RN15": "RN-15m",
    "rn15": "RN-15m",
    "rn60m": "RN-60m",
    "rn_60m": "RN-60m",
    "RN_60m": "RN-60m",
    "rn12h": "RN-12H",
    "rn_12h": "RN-12H",
    "RN_12H": "RN-12H",
    "rnday": "RN-DAY",
    "rn_day": "RN-DAY",
    "RN_DAY": "RN-DAY",
    "stn": "STN",
    "tm": "datetime",
    "TM": "datetime",
}

EXPECTED_MET_COLS = [
    "WD1", "WS1", "WDS", "WSS", "WD10", "WS10",
    "TA", "RE", "RN-15m", "RN-60m", "RN-12H", "RN-DAY",
    "HM", "PA", "PS", "TD",
]


@dataclass
class PreparedDataset:
    """학습/검증/평가에 바로 투입할 수 있는 정형 데이터 컨테이너."""

    X: pd.DataFrame
    y_r15: np.ndarray            # shape: (N, 6), RN-15m at t+5..t+30m
    y_r5: np.ndarray             # shape: (N, 6), 비중첩 5분 증분 at t+5..t+30m
    known_r5_prev: np.ndarray    # shape: (N, 2), [r_5m(t-5m), r_5m(t)]
    current_rn15: np.ndarray     # shape: (N,), RN-15m(t)
    rain_mask: np.ndarray        # shape: (N,), bool (stride=1 강우 기간 마스크)
    meta: pd.DataFrame           # columns: ["datetime", "STN"]


def load_aws_table(path_like: str | Path) -> pd.DataFrame:
    """Parquet/CSV 단일 파일 또는 디렉터리 내 파일들을 로드하여 표준화한다."""
    path = Path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"데이터 경로를 찾을 수 없습니다: {path}")

    files: List[Path]
    if path.is_dir():
        parquets = sorted(path.rglob("*.parquet"))
        csvs = sorted(path.rglob("*.csv"))
        files = parquets if parquets else csvs
        if not files:
            raise FileNotFoundError(f"디렉터리 내 Parquet/CSV 파일이 없습니다: {path}")
    else:
        files = [path]

    frames: List[pd.DataFrame] = []
    for f in files:
        if f.suffix.lower() == ".parquet":
            frames.append(pd.read_parquet(f))
        elif f.suffix.lower() == ".csv":
            frames.append(pd.read_csv(f, low_memory=False))
        else:
            continue

    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    rename_map = {c: RAW_COL_ALIASES[c] for c in df.columns if c in RAW_COL_ALIASES}
    if rename_map:
        df = df.rename(columns=rename_map)

    if "datetime" not in df.columns:
        if "YYMMDDHHMI" in df.columns:
            df["datetime"] = pd.to_datetime(df["YYMMDDHHMI"].astype(str), format="%Y%m%d%H%M", errors="coerce")
        else:
            raise ValueError(f"'datetime' 컬럼을 찾지 못했습니다. 현재 컬럼: {list(df.columns)}")
    else:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    if "STN" not in df.columns:
        df["STN"] = 0
    df["STN"] = pd.to_numeric(df["STN"], errors="coerce").astype("Int64")

    for col in EXPECTED_MET_COLS:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col] <= -50.0, col] = np.nan

    df = (
        df.dropna(subset=["datetime", "STN"])
        .drop_duplicates(subset=["STN", "datetime"])
        .sort_values(["STN", "datetime"])
        .reset_index(drop=True)
    )
    return df


def _magnus_dewpoint(ta: pd.Series, hm: pd.Series) -> pd.Series:
    """TD 결측 시 TA(℃)와 HM(%)로부터 Magnus-Tetens 근사 이슬점온도 산출."""
    valid = ta.notna() & hm.notna() & (hm > 0.0) & (hm <= 100.0)
    out = pd.Series(np.nan, index=ta.index, dtype="float64")
    if not valid.any():
        return out
    t_v = ta[valid].astype("float64")
    h_v = hm[valid].astype("float64").clip(lower=1e-3, upper=100.0)
    gamma = np.log(h_v / 100.0) + (17.625 * t_v) / (243.04 + t_v)
    out.loc[valid] = (243.04 * gamma) / (17.625 - gamma)
    return out


def _wind_to_uv(wd_deg: pd.Series, ws: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """풍향(deg, 진북 0°, 무풍 360°)과 풍속(m/s)을 (u, v) 직교 벡터로 분해."""
    rad = np.deg2rad(wd_deg.astype("float64"))
    u = -ws.astype("float64") * np.sin(rad)
    v = -ws.astype("float64") * np.cos(rad)
    calm = (ws <= 0.0) | (wd_deg >= 360.0)
    u = u.where(~calm, 0.0)
    v = v.where(~calm, 0.0)
    missing = wd_deg.isna() | ws.isna()
    u = u.where(~missing, np.nan)
    v = v.where(~missing, np.nan)
    return u, v


def _angular_diff_deg(wd_a: pd.Series, wd_b: pd.Series) -> pd.Series:
    """두 풍향 간 최소 각도차(0~180°)."""
    diff = ((wd_a - wd_b + 180.0) % 360.0) - 180.0
    out = diff.abs()
    missing = wd_a.isna() | wd_b.isna() | (wd_a >= 360.0) | (wd_b >= 360.0)
    return out.where(~missing, np.nan)


def resample_station_to_5min(df_stn: pd.DataFrame) -> pd.DataFrame:
    """
    단일 지점의 1분 AWS 자료를 엄격히 인과적인(closed='right', label='right')
    정규 5분 격자로 리샘플링하고 물리 파생변수를 생성한다.
    """
    stn_id = int(df_stn["STN"].iloc[0])
    s = df_stn.sort_values("datetime").copy()

    # 1분 강수 증분 산출 (RN-DAY 자정 리셋 및 음수 차분 보정)
    if "RN_1m" in s.columns and s["RN_1m"].notna().any():
        s["rn_1m"] = pd.to_numeric(s["RN_1m"], errors="coerce").clip(lower=0.0)
    else:
        # 일자 경계에서 RN-DAY가 0으로 리셋되므로 음수 차분 발생 시 현재 RN-DAY 사용
        rn_day = s["RN-DAY"].astype("float64")
        time_diff_min = s["datetime"].diff().dt.total_seconds() / 60.0
        raw_diff = rn_day.diff()
        is_reset = (s["datetime"].dt.date != s["datetime"].shift(1).dt.date) | (raw_diff < 0.0)
        rn_1m = raw_diff.where(~is_reset, rn_day)
        # 관측 공백(5분 초과 결측) 직후의 비정상 점프 방지
        rn_1m = rn_1m.where((time_diff_min <= 5.0) | time_diff_min.isna(), np.nan)
        s["rn_1m"] = rn_1m.clip(lower=0.0)

    # 강수감지(RE) 이진화 (0: 무강수, >0: 감지)
    s["re_bin"] = np.where(s["RE"].isna(), np.nan, (s["RE"] > 0.0).astype("float64"))

    s = s.set_index("datetime")

    # 5분 인과 리샘플링: 시각 t는 (t-5m, t] 구간의 관측치를 집계
    r5 = s.resample("5min", closed="right", label="right")
    out = pd.DataFrame(index=r5.size().index)
    out.index.name = "datetime"

    # 정규 5분 격자 보장 (결측 구간이 있어도 shift(k)가 항상 정확히 5*k분이 되도록)
    full_idx = pd.date_range(start=out.index.min(), end=out.index.max(), freq="5min", name="datetime")
    out = out.reindex(full_idx)

    # 1) 강수 관련 변수
    out["RN-15m"] = r5["RN-15m"].last().reindex(full_idx)
    out["RN-60m"] = r5["RN-60m"].last().reindex(full_idx)
    out["RN-12H"] = r5["RN-12H"].last().reindex(full_idx)
    out["RN-DAY"] = r5["RN-DAY"].last().reindex(full_idx)

    # 비중첩 5분 강수량: 구간 내 1분 강수 유효값이 1개 이상일 때 합산
    out["r_5m"] = r5["rn_1m"].sum(min_count=1).reindex(full_idx).clip(lower=0.0)
    out["re_ratio_5m"] = r5["re_bin"].mean().reindex(full_idx)
    out["re_any_5m"] = r5["re_bin"].max().reindex(full_idx)
    out["rn15_to_rn60_ratio"] = out["RN-15m"] / (out["RN-60m"].clip(lower=0.0) + 0.5)

    # 2) 핵심 기상 변수 (HM, PA, PS, TA, TD)
    out["HM"] = r5["HM"].last().reindex(full_idx)
    out["PA"] = r5["PA"].last().reindex(full_idx)
    out["PS"] = r5["PS"].last().reindex(full_idx)
    out["TA"] = r5["TA"].last().reindex(full_idx)
    out["ta_min_5m"] = r5["TA"].min().reindex(full_idx)

    td_raw = r5["TD"].last().reindex(full_idx)
    td_calc = _magnus_dewpoint(out["TA"], out["HM"])
    out["TD"] = td_raw.fillna(td_calc)
    out["dewpoint_dep"] = out["TA"] - out["TD"]

    # 3) 바람 및 돌풍전선 변수
    wd1 = r5["WD1"].last().reindex(full_idx)
    ws1 = r5["WS1"].last().reindex(full_idx)
    wd10 = r5["WD10"].last().reindex(full_idx)
    ws10 = r5["WS10"].last().reindex(full_idx)
    wss_max = r5["WSS"].max().reindex(full_idx)

    out["WS1"] = ws1
    out["WS10"] = ws10
    out["wss_max_5m"] = wss_max
    out["gust_excess"] = wss_max - ws10
    out["wind_shift"] = _angular_diff_deg(wd1, wd10)
    out["u1"], out["v1"] = _wind_to_uv(wd1, ws1)
    out["u10"], out["v10"] = _wind_to_uv(wd10, ws10)

    # 4) 조건부 센서 유효 플래그 (기압/습도 미관측 지점·구간 구분)
    out["hm_valid"] = out["HM"].notna().astype("float32")
    out["pa_valid"] = out["PA"].notna().astype("float32")
    out["ps_valid"] = out["PS"].notna().astype("float32")

    # 5) 주기적 시간 인코딩 (일주기 · 연주기)
    minute_of_day = out.index.hour * 60 + out.index.minute
    day_of_year = out.index.dayofyear
    out["hour_sin"] = np.sin(2.0 * np.pi * minute_of_day / 1440.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * minute_of_day / 1440.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    out["STN"] = stn_id
    return out.reset_index()


def _get_lag_steps(lookback_min: int, lag_mode: str) -> Tuple[List[int], List[int]]:
    """lookback_min(최대 180분 등)에 맞는 강수/기상변수 Lag 스텝 목록을 반환한다."""
    if lookback_min < STEP_MINUTES or lookback_min % STEP_MINUTES != 0:
        raise ValueError(f"lookback_min은 5의 배수(>=5)여야 합니다: {lookback_min}")
    max_step = lookback_min // STEP_MINUTES  # 180분 -> 36스텝

    if lag_mode == "full":
        all_lags = list(range(1, max_step + 1))
        return all_lags, all_lags

    if lag_mode == "multiscale":
        # 강수 핵심 변수: 0~60분(1~12스텝)은 매 5분, 60~180분은 매 15분 간격
        rain_lags = list(range(1, min(12, max_step) + 1))
        if max_step > 12:
            rain_lags.extend(range(15, max_step + 1, 3))
            if rain_lags[-1] != max_step:
                rain_lags.append(max_step)
        # 기상 외생 변수: 5, 10, 15, 30, 45, 60, 90, 120, 150, 180분
        met_candidates = [1, 2, 3, 6, 9, 12, 18, 24, 30, 36]
        met_lags = [k for k in met_candidates if k <= max_step]
        if max_step not in met_lags:
            met_lags.append(max_step)
        return sorted(set(rain_lags)), sorted(set(met_lags))

    raise ValueError(f"지원하지 않는 lag_mode입니다: {lag_mode}")


def _build_station_features_and_targets(
    df_5m: pd.DataFrame,
    lookback_min: int,
    lag_mode: str,
    exclude_pa: bool,
    rain_mask_mode: str,
    rain_threshold: float,
    rain_buffer_min: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """단일 지점 5분 DataFrame에서 Lookback 피처, 6-step 타깃, Stride-1 강우 마스크 생성."""
    df = df_5m.sort_values("datetime").reset_index(drop=True)
    max_step = lookback_min // STEP_MINUTES
    rain_lags, met_lags = _get_lag_steps(lookback_min, lag_mode)

    # 현재 시점(t) 기본 피처 목록
    base_cols = [
        "RN-15m", "r_5m", "RN-60m", "RN-12H", "RN-DAY",
        "re_ratio_5m", "re_any_5m", "rn15_to_rn60_ratio",
        "HM", "PA", "PS", "TA", "ta_min_5m", "TD", "dewpoint_dep",
        "WS1", "WS10", "wss_max_5m", "gust_excess", "wind_shift",
        "u1", "v1", "u10", "v10",
        "hm_valid", "pa_valid", "ps_valid",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    if exclude_pa:
        base_cols = [c for c in base_cols if c not in ("PA", "pa_valid")]

    feat_dict: Dict[str, pd.Series] = {}
    for col in base_cols:
        feat_dict[col] = df[col]

    # 1) 강수 핵심 시계열 Lag (최대 lookback_min까지)
    rain_lag_vars = ["RN-15m", "r_5m", "re_ratio_5m"]
    for col in rain_lag_vars:
        s = df[col]
        for k in rain_lags:
            feat_dict[f"{col}_lag{k * STEP_MINUTES}m"] = s.shift(k)

    # 2) 기상 외생 시계열 Lag (HM, PA, PS, TA, TD, 바람·돌풍)
    met_lag_vars = ["HM", "PA", "PS", "TA", "TD", "dewpoint_dep", "wss_max_5m", "gust_excess", "WS10", "u10", "v10"]
    if exclude_pa:
        met_lag_vars = [c for c in met_lag_vars if c != "PA"]

    for col in met_lag_vars:
        s = df[col]
        for k in met_lags:
            feat_dict[f"{col}_lag{k * STEP_MINUTES}m"] = s.shift(k)

    # 3) 다중 시간창 인과 변화량(Delta) 및 요약 통계 (15, 30, 60, 120, 180분)
    roll_windows_min = [w for w in (15, 30, 60, 120, 180) if w <= lookback_min]
    delta_vars = ["RN-15m", "HM", "PA", "PS", "TA", "dewpoint_dep", "wss_max_5m", "WS10"]
    if exclude_pa:
        delta_vars = [c for c in delta_vars if c != "PA"]

    for w_min in roll_windows_min:
        w_steps = w_min // STEP_MINUTES
        # 강수 누적·변동 통계
        rn15_s = df["RN-15m"]
        r5_s = df["r_5m"]
        feat_dict[f"RN-15m_roll_mean_{w_min}m"] = rn15_s.rolling(w_steps, min_periods=1).mean()
        feat_dict[f"RN-15m_roll_max_{w_min}m"] = rn15_s.rolling(w_steps, min_periods=1).max()
        feat_dict[f"RN-15m_roll_std_{w_min}m"] = rn15_s.rolling(w_steps, min_periods=2).std()
        feat_dict[f"r_5m_roll_sum_{w_min}m"] = r5_s.rolling(w_steps, min_periods=1).sum()
        feat_dict[f"re_ratio_roll_mean_{w_min}m"] = df["re_ratio_5m"].rolling(w_steps, min_periods=1).mean()

        # 기상 변화량 (Delta = x(t) - x(t - w_min))
        for col in delta_vars:
            feat_dict[f"{col}_delta_{w_min}m"] = df[col] - df[col].shift(w_steps)

        # 기상 극값 요약 (한랭풀 최저기온, 돌풍 최댓값, 최고습도, 최저기압)
        feat_dict[f"TA_roll_min_{w_min}m"] = df["TA"].rolling(w_steps, min_periods=1).min()
        feat_dict[f"HM_roll_max_{w_min}m"] = df["HM"].rolling(w_steps, min_periods=1).max()
        feat_dict[f"wss_roll_max_{w_min}m"] = df["wss_max_5m"].rolling(w_steps, min_periods=1).max()
        if not exclude_pa:
            feat_dict[f"PA_roll_min_{w_min}m"] = df["PA"].rolling(w_steps, min_periods=1).min()
        feat_dict[f"PS_roll_min_{w_min}m"] = df["PS"].rolling(w_steps, min_periods=1).min()

    # 강우 가속도 (2차 차분)
    feat_dict["RN-15m_accel_5m"] = (df["RN-15m"] - df["RN-15m"].shift(1)) - (
        df["RN-15m"].shift(1) - df["RN-15m"].shift(2)
    )

    X_df = pd.DataFrame(feat_dict, dtype="float32")

    # 4) 6-step Multi-Output 타깃 생성 (t+5m ~ t+30m)
    y_r15_cols = [df["RN-15m"].shift(-k) for k in range(1, HORIZON_STEPS + 1)]
    y_r5_cols = [df["r_5m"].shift(-k) for k in range(1, HORIZON_STEPS + 1)]
    y_r15 = np.column_stack([s.to_numpy(dtype="float32") for s in y_r15_cols])
    y_r5 = np.column_stack([s.to_numpy(dtype="float32") for s in y_r5_cols])

    # 기관측 r_5m(t-5m), r_5m(t) (물리 하한 보정 및 Persistence 기준선용)
    known_r5_prev = np.column_stack([
        df["r_5m"].shift(1).to_numpy(dtype="float32"),
        df["r_5m"].to_numpy(dtype="float32"),
    ])
    current_rn15 = df["RN-15m"].to_numpy(dtype="float32")

    # 5) Stride = 1 강우 기간 마스크 산출
    #    매 5분 스텝(stride=1)을 후보 윈도우로 삼아 강우 존재 기간만 True 부여
    step_has_rain = (
        (df["RN-15m"].fillna(0.0) > rain_threshold)
        | (df["re_ratio_5m"].fillna(0.0) > 0.0)
    ).astype("int8")

    # 입력 윈도우 [t - lookback_min, t] 내 강우 여부
    in_window_rain = step_has_rain.rolling(max_step + 1, min_periods=1).max().to_numpy() > 0
    # 타깃 윈도우 [t + 5m, t + 30m] 내 강우 여부
    target_window_rain = np.max(np.where(np.isnan(y_r15), -1.0, y_r15), axis=1) > rain_threshold

    if rain_mask_mode == "event":
        # 입력 윈도우 또는 타깃 윈도우 중 강우가 1회라도 있으면 학습 포함 (개시·지속·종료 모두 학습)
        rain_mask = in_window_rain | target_window_rain
    elif rain_mask_mode == "input_rain":
        # 입력 윈도우 [t - lookback_min, t]에 강우가 존재하는 경우만 포함 (순수 인과 마스크)
        rain_mask = in_window_rain
    elif rain_mask_mode == "target_rain":
        # 미래 30분 타깃에 강우가 존재하는 경우만 포함
        rain_mask = target_window_rain
    elif rain_mask_mode == "buffer":
        # 현재 시점 전후 ±rain_buffer_min 내에 강우가 존재하면 포함
        buf_steps = max(1, rain_buffer_min // STEP_MINUTES)
        backward_rain = step_has_rain.rolling(buf_steps + 1, min_periods=1).max().to_numpy() > 0
        forward_rain = (
            step_has_rain.iloc[::-1].rolling(buf_steps + 1, min_periods=1).max().iloc[::-1].to_numpy() > 0
        )
        rain_mask = backward_rain | forward_rain
    else:
        raise ValueError(f"지원하지 않는 rain_mask_mode입니다: {rain_mask_mode}")

    # 6) 유효 샘플 필터: 현재 RN-15m과 미래 6스텝 타깃이 모두 존재해야 함
    valid = (~np.isnan(current_rn15)) & (~np.isnan(y_r15).any(axis=1))
    # 첫 lookback 구간 제외 여부: 최소 직전 15분(3스텝) 이상의 RN-15m이 존재하도록 보장
    valid &= df["RN-15m"].shift(min(3, max_step)).notna().to_numpy()

    meta = df.loc[valid, ["datetime", "STN"]].reset_index(drop=True)
    return (
        X_df.loc[valid].reset_index(drop=True),
        y_r15[valid],
        y_r5[valid],
        known_r5_prev[valid],
        current_rn15[valid],
        rain_mask[valid],
        meta,
    )


def build_dataset(
    raw_df: pd.DataFrame,
    lookback_min: int = 180,
    lag_mode: str = "multiscale",
    exclude_pa: bool = False,
    rain_mask_mode: str = "event",
    rain_threshold: float = 0.0,
    rain_buffer_min: int = 60,
    stations: Optional[Sequence[int]] = None,
) -> PreparedDataset:
    """전체 다중 지점 1분 AWS 테이블에서 학습/평가용 PreparedDataset을 구축한다."""
    df = raw_df
    if stations is not None:
        df = df[df["STN"].isin(set(stations))]
    if df.empty:
        raise ValueError("선택된 조건에 해당하는 관측 데이터가 비어 있습니다.")

    X_parts: List[pd.DataFrame] = []
    y_r15_parts: List[np.ndarray] = []
    y_r5_parts: List[np.ndarray] = []
    known_r5_parts: List[np.ndarray] = []
    cur_rn15_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []
    meta_parts: List[pd.DataFrame] = []

    for stn_id, grp in df.groupby("STN", sort=True):
        df_5m = resample_station_to_5min(grp)
        X_s, y15_s, y5_s, kr5_s, cr15_s, m_s, meta_s = _build_station_features_and_targets(
            df_5m=df_5m,
            lookback_min=lookback_min,
            lag_mode=lag_mode,
            exclude_pa=exclude_pa,
            rain_mask_mode=rain_mask_mode,
            rain_threshold=rain_threshold,
            rain_buffer_min=rain_buffer_min,
        )
        if len(X_s) == 0:
            continue
        X_parts.append(X_s)
        y_r15_parts.append(y15_s)
        y_r5_parts.append(y5_s)
        known_r5_parts.append(kr5_s)
        cur_rn15_parts.append(cr15_s)
        mask_parts.append(m_s)
        meta_parts.append(meta_s)

    if not X_parts:
        raise ValueError("유효한 5분 윈도우 샘플을 생성하지 못했습니다. 데이터 결측을 확인하세요.")

    return PreparedDataset(
        X=pd.concat(X_parts, ignore_index=True),
        y_r15=np.concatenate(y_r15_parts, axis=0),
        y_r5=np.concatenate(y_r5_parts, axis=0),
        known_r5_prev=np.concatenate(known_r5_parts, axis=0),
        current_rn15=np.concatenate(cur_rn15_parts, axis=0),
        rain_mask=np.concatenate(mask_parts, axis=0),
        meta=pd.concat(meta_parts, ignore_index=True),
    )


def reconstruct_r15_from_r5(
    pred_r5: np.ndarray,
    known_r5_prev: np.ndarray,
) -> np.ndarray:
    """
    미래 6개 비중첩 5분 증분 예측치(pred_r5 >= 0)와 기관측 [r_5m(t-5), r_5m(t)]로부터
    15분 누적강우량 6-step 예측치를 물리적으로 일관되게 복원한다.
    """
    r5 = np.clip(pred_r5, 0.0, None)
    k_prev = np.nan_to_num(known_r5_prev, nan=0.0)
    r_tm5 = np.clip(k_prev[:, 0], 0.0, None)
    r_t0 = np.clip(k_prev[:, 1], 0.0, None)

    out = np.empty_like(r5, dtype="float32")
    out[:, 0] = r_tm5 + r_t0 + r5[:, 0]
    out[:, 1] = r_t0 + r5[:, 0] + r5[:, 1]
    out[:, 2] = r5[:, 0] + r5[:, 1] + r5[:, 2]
    out[:, 3] = r5[:, 1] + r5[:, 2] + r5[:, 3]
    out[:, 4] = r5[:, 2] + r5[:, 3] + r5[:, 4]
    out[:, 5] = r5[:, 3] + r5[:, 4] + r5[:, 5]
    return out


def enforce_r15_lower_bounds(
    pred_r15: np.ndarray,
    known_r5_prev: np.ndarray,
) -> np.ndarray:
    """직접 예측된 RN-15m(t+5m, t+10m)이 이미 내린 직전 강수량보다 작아지지 않도록 물리 하한 적용."""
    out = np.clip(pred_r15.copy(), 0.0, None)
    valid_prev = (~np.isnan(known_r5_prev[:, 0])) & (~np.isnan(known_r5_prev[:, 1]))
    if np.any(valid_prev):
        lb_h1 = np.clip(known_r5_prev[valid_prev, 0], 0.0, None) + np.clip(known_r5_prev[valid_prev, 1], 0.0, None)
        out[valid_prev, 0] = np.maximum(out[valid_prev, 0], lb_h1)
    valid_t0 = ~np.isnan(known_r5_prev[:, 1])
    if np.any(valid_t0):
        lb_h2 = np.clip(known_r5_prev[valid_t0, 1], 0.0, None)
        out[valid_t0, 1] = np.maximum(out[valid_t0, 1], lb_h2)
    return out


def known_overlap_persistence_predict(
    current_rn15: np.ndarray,
    known_r5_prev: np.ndarray,
) -> np.ndarray:
    """
    물리 보존 지속성 기준선(Known-Overlap Persistence):
    현재 5분 강수율 r_5m(t)(결측 시 RN-15m(t)/3)이 향후 30분간 유지된다고 가정하고
    기관측 겹침 성분과 합산하여 6-step 예측치를 생성한다.
    """
    fallback_r5 = np.clip(np.nan_to_num(current_rn15, nan=0.0) / 3.0, 0.0, None)
    r_t0 = np.where(np.isnan(known_r5_prev[:, 1]), fallback_r5, np.clip(known_r5_prev[:, 1], 0.0, None))
    r_tm5 = np.where(np.isnan(known_r5_prev[:, 0]), fallback_r5, np.clip(known_r5_prev[:, 0], 0.0, None))
    const_future = np.repeat(r_t0[:, None], HORIZON_STEPS, axis=1)
    return reconstruct_r15_from_r5(const_future, np.column_stack([r_tm5, r_t0]))
