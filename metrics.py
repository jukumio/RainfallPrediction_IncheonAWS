#!/usr/bin/env python3
"""
도시침수 대비 5분 해상도 6-step(30분) 강우량 예측 다면 평가 지표 모듈.

평가 축:
1. 전체 및 조건부 정량 오차: RMSE, MAE, R2, Bias, Wet-only RMSE (y > 0), Heavy RMSE (y >= 5, 10mm)
2. 도시침수 임계치 경보 탐지 성능 (Schaefer, 1990): POD, FAR, CSI @ 0.5 / 5.0 / 10.0 / 15.0 mm
3. 스텝별 분리 보고: +5, +10m(기관측 겹침 구간) vs. +15, +20, +25, +30m(순수 미래 핵심 구간)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from features import HORIZON_MINUTES, HORIZON_STEPS


DEFAULT_THRESHOLDS_MM: Tuple[float, ...] = (0.5, 5.0, 10.0, 15.0)


def _safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def _safe_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_pred - y_true)))


def _safe_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(y_pred - y_true))


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return 1.0 - (ss_res / ss_tot)


def _contingency_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    obs = y_true >= threshold
    pred = y_pred >= threshold
    hits = int(np.sum(obs & pred))
    false_alarms = int(np.sum((~obs) & pred))
    misses = int(np.sum(obs & (~pred)))

    pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else float("nan")
    csi = hits / (hits + false_alarms + misses) if (hits + false_alarms + misses) > 0 else float("nan")
    return {
        "hits": hits,
        "false_alarms": false_alarms,
        "misses": misses,
        "POD": float(pod),
        "FAR": float(far),
        "CSI": float(csi),
    }


def evaluate_multi_step(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    subset_name: str,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS_MM,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    6-step 예측 결과에 대한 스텝별 정량 오차, 임계치 경보 지표, 요약 지표를 반환한다.
    """
    if y_true.shape != y_pred.shape or y_true.shape[1] != HORIZON_STEPS:
        raise ValueError(f"예측/정답 shape 불일치: true={y_true.shape}, pred={y_pred.shape}")

    y_pred_clean = np.clip(y_pred, 0.0, None)
    horizon_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []

    for h_idx, h_min in enumerate(HORIZON_MINUTES):
        yt = y_true[:, h_idx]
        yp = y_pred_clean[:, h_idx]
        wet = yt > 0.0
        heavy5 = yt >= 5.0
        heavy10 = yt >= 10.0

        row: Dict[str, object] = {
            "model": model_name,
            "subset": subset_name,
            "horizon_step": h_idx + 1,
            "horizon_min": h_min,
            "n_samples": int(len(yt)),
            "n_wet": int(np.sum(wet)),
            "n_heavy5": int(np.sum(heavy5)),
            "n_heavy10": int(np.sum(heavy10)),
            "RMSE": _safe_rmse(yt, yp),
            "MAE": _safe_mae(yt, yp),
            "R2": _safe_r2(yt, yp),
            "Bias": _safe_bias(yt, yp),
            "Wet_RMSE": _safe_rmse(yt[wet], yp[wet]),
            "Wet_MAE": _safe_mae(yt[wet], yp[wet]),
            "Heavy5_RMSE": _safe_rmse(yt[heavy5], yp[heavy5]),
            "Heavy10_RMSE": _safe_rmse(yt[heavy10], yp[heavy10]),
        }

        for thr in thresholds:
            cm = _contingency_metrics(yt, yp, thr)
            threshold_rows.append({
                "model": model_name,
                "subset": subset_name,
                "horizon_step": h_idx + 1,
                "horizon_min": h_min,
                "threshold_mm": thr,
                **cm,
            })
            if thr in (0.5, 5.0, 10.0):
                tag = str(thr).replace(".0", "").replace(".", "p")
                row[f"CSI_{tag}mm"] = cm["CSI"]

        horizon_rows.append(row)

    df_horizon = pd.DataFrame(horizon_rows)
    df_thresh = pd.DataFrame(threshold_rows)

    pure_future = df_horizon[df_horizon["horizon_min"] >= 15]
    summary: Dict[str, object] = {
        "model": model_name,
        "subset": subset_name,
        "n_samples": int(len(y_true)),
        "RMSE_all6": float(df_horizon["RMSE"].mean()),
        "MAE_all6": float(df_horizon["MAE"].mean()),
        "Wet_RMSE_all6": float(df_horizon["Wet_RMSE"].mean()),
        "RMSE_future15_30": float(pure_future["RMSE"].mean()),
        "MAE_future15_30": float(pure_future["MAE"].mean()),
        "Wet_RMSE_future15_30": float(pure_future["Wet_RMSE"].mean()),
        "Heavy5_RMSE_future15_30": float(pure_future["Heavy5_RMSE"].mean()),
        "CSI_0p5mm_future15_30": float(pure_future["CSI_0p5mm"].mean()),
        "CSI_5mm_future15_30": float(pure_future["CSI_5mm"].mean()),
        "CSI_10mm_future15_30": float(pure_future["CSI_10mm"].mean()),
        "RMSE_t+30m": float(df_horizon.loc[df_horizon["horizon_min"] == 30, "RMSE"].iloc[0]),
        "Wet_RMSE_t+30m": float(df_horizon.loc[df_horizon["horizon_min"] == 30, "Wet_RMSE"].iloc[0]),
    }
    return df_horizon, df_thresh, summary
