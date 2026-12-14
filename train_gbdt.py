#!/usr/bin/env python3
"""
인천·서울 내륙 AWS 5분 해상도 6-step(30분) 강우량(RN-15m) Multi-Output GBDT 학습 및 평가 스크립트.

지원 모델:
- LightGBM (`lightgbm`)
- CatBoost (`catboost`)
- XGBoost (`xgboost`)
- 자동 비교 기준선: Known-Overlap Persistence

주요 기능:
1. 3/1/1년 표준 분할 (train: 2021~2023, val: 2024, test: 2025) 로드
2. 최대 180분(--lookback-min 180) 인과 입력 피처 생성 (RN-15m + HM, PA, PS, TA, TD, 바람·돌풍, RE)
3. 강우 기간 Stride-1 학습 마스크(--train-mask-mode event|input_rain|target_rain|buffer)
4. Multi-Output 6-step(5, 10, 15, 20, 25, 30분) 예측:
   - `direct` (기본): 스텝별 독립 6개 모델 + 스텝별 Early Stopping + RMSE/Tweedie/Huber 지원
   - `native`: CatBoost MultiRMSE / XGBoost vector-leaf multi_output_tree 지원
5. 전체 구간(Full) + 강우 기간(Rain-Event) 이중 평가 및 서울 AWS Zero-shot 전이 평가(--eval-only)

실행 예시:
  # 1) 기본 학습 (LightGBM + CatBoost + XGBoost, 최대 180분 입력, 강우 기간 Stride-1 마스크)
  python3 train_gbdt.py --data-dir ./data/incheon_aws --lookback-min 180 --out-dir ./outputs/gbdt_lb180

  # 2) Tweedie 손실 + 극한강우 가중치 적용
  python3 train_gbdt.py --data-dir ./data/incheon_aws --objective tweedie --intensity-weight-alpha 0.3 --out-dir ./outputs/gbdt_tweedie

  # 3) 입력 최적 기간 탐색 (60 / 120 / 180분 비교)
  python3 train_gbdt.py --data-dir ./data/incheon_aws --lookback-min 60  --out-dir ./outputs/gbdt_lb60
  python3 train_gbdt.py --data-dir ./data/incheon_aws --lookback-min 120 --out-dir ./outputs/gbdt_lb120
  python3 train_gbdt.py --data-dir ./data/incheon_aws --lookback-min 180 --out-dir ./outputs/gbdt_lb180

  # 4) 학습된 인천 모델로 서울 내륙 AWS Zero-shot 전이 평가
  python3 train_gbdt.py --eval-only --model-dir ./outputs/gbdt_lb180 --test-path ./data/seoul_aws/test.parquet --out-dir ./outputs/seoul_zeroshot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from features import (
    HORIZON_MINUTES,
    HORIZON_STEPS,
    PreparedDataset,
    build_dataset,
    enforce_r15_lower_bounds,
    known_overlap_persistence_predict,
    load_aws_table,
    reconstruct_r15_from_r5,
)
from metrics import evaluate_multi_step


# ---------------------------------------------------------------------------
# Multi-Output 모델 래퍼 (Direct 6-Horizon & Native Vector Multi-Output)
# ---------------------------------------------------------------------------
def _make_sample_weight(y_1d: np.ndarray, alpha: float, beta: float) -> Optional[np.ndarray]:
    if alpha <= 0.0:
        return None
    w = 1.0 + alpha * np.power(np.clip(y_1d, 0.0, None), beta)
    return w.astype("float32")


def _build_single_horizon_estimator(
    model_name: str,
    objective: str,
    tweedie_power: float,
    quantile_alpha: float,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    seed: int,
    n_jobs: int,
    use_gpu: bool,
) -> Any:
    if model_name == "lightgbm":
        import lightgbm as lgb

        obj_map = {
            "rmse": "regression",
            "huber": "huber",
            "tweedie": "tweedie",
            "quantile": "quantile",
        }
        params: Dict[str, Any] = {
            "objective": obj_map[objective],
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": min(63, max(15, 2 ** min(max_depth, 6) - 1)),
            "max_depth": max_depth,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        if objective == "tweedie":
            params["tweedie_variance_power"] = tweedie_power
        elif objective == "quantile":
            params["alpha"] = quantile_alpha
        if use_gpu:
            params["device"] = "gpu"
        return lgb.LGBMRegressor(**params)

    if model_name == "catboost":
        from catboost import CatBoostRegressor

        loss_map = {
            "rmse": "RMSE",
            "huber": "Huber:delta=1.5",
            "tweedie": f"Tweedie:variance_power={tweedie_power}",
            "quantile": f"Quantile:alpha={quantile_alpha}",
        }
        # Tweedie(로그 링크)·Quantile은 학습 손실과 동일한 eval_metric을 사용해야 조기 종료 오작동 방지
        params = {
            "loss_function": loss_map[objective],
            "eval_metric": loss_map[objective],
            "iterations": n_estimators,
            "learning_rate": learning_rate,
            "depth": min(max_depth, 8),
            "l2_leaf_reg": 3.0,
            "random_seed": seed,
            "thread_count": n_jobs,
            "verbose": False,
            "allow_writing_files": False,
        }
        if use_gpu:
            params["task_type"] = "GPU"
        return CatBoostRegressor(**params)

    if model_name == "xgboost":
        import xgboost as xgb

        obj_map = {
            "rmse": "reg:squarederror",
            "huber": "reg:pseudohubererror",
            "tweedie": "reg:tweedie",
            "quantile": "reg:quantileerror",
        }
        eval_map = {
            "rmse": "rmse",
            "huber": "rmse",
            "tweedie": f"tweedie-nloglik@{tweedie_power}",
            "quantile": "quantile",
        }
        params = {
            "objective": obj_map[objective],
            "eval_metric": eval_map[objective],
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": n_jobs,
        }
        if objective == "tweedie":
            params["tweedie_variance_power"] = tweedie_power
        elif objective == "quantile":
            params["quantile_alpha"] = quantile_alpha
        if use_gpu:
            params["device"] = "cuda"
        return xgb.XGBRegressor(**params)

    raise ValueError(f"지원하지 않는 모델명입니다: {model_name}")


class DirectMultiStepGBDT:
    """스텝별(t+5m ~ t+30m) 독립 GBDT 6개를 학습하는 Direct Multi-Output 래퍼."""

    def __init__(
        self,
        model_name: str,
        objective: str = "rmse",
        tweedie_power: float = 1.5,
        quantile_alpha: float = 0.8,
        n_estimators: int = 1500,
        learning_rate: float = 0.03,
        max_depth: int = 6,
        early_stopping_rounds: int = 50,
        intensity_alpha: float = 0.0,
        intensity_beta: float = 1.0,
        seed: int = 42,
        n_jobs: int = -1,
        use_gpu: bool = False,
    ) -> None:
        self.model_name = model_name
        self.objective = objective
        self.tweedie_power = tweedie_power
        self.quantile_alpha = quantile_alpha
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.early_stopping_rounds = early_stopping_rounds
        self.intensity_alpha = intensity_alpha
        self.intensity_beta = intensity_beta
        self.seed = seed
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.models: List[Any] = []
        self.feature_names_: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> "DirectMultiStepGBDT":
        self.models = []
        self.feature_names_ = list(X_train.columns)

        for h in range(HORIZON_STEPS):
            h_min = HORIZON_MINUTES[h]
            yt_tr = np.clip(y_train[:, h], 0.0, None)
            yt_va = np.clip(y_val[:, h], 0.0, None)
            sw_tr = _make_sample_weight(yt_tr, self.intensity_alpha, self.intensity_beta)

            est = _build_single_horizon_estimator(
                model_name=self.model_name,
                objective=self.objective,
                tweedie_power=self.tweedie_power,
                quantile_alpha=self.quantile_alpha,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                seed=self.seed + h,
                n_jobs=self.n_jobs,
                use_gpu=self.use_gpu,
            )

            t0 = time.perf_counter()
            if self.model_name == "lightgbm":
                import lightgbm as lgb

                est.fit(
                    X_train,
                    yt_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_val, yt_va)],
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
                best_iter = getattr(est, "best_iteration_", self.n_estimators)
            elif self.model_name == "catboost":
                est.fit(
                    X_train,
                    yt_tr,
                    sample_weight=sw_tr,
                    eval_set=(X_val, yt_va),
                    early_stopping_rounds=self.early_stopping_rounds,
                    verbose=False,
                )
                best_iter = est.get_best_iteration()
            elif self.model_name == "xgboost":
                est.set_params(early_stopping_rounds=self.early_stopping_rounds)
                est.fit(
                    X_train,
                    yt_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_val, yt_va)],
                    verbose=False,
                )
                best_iter = getattr(est, "best_iteration", self.n_estimators)
            else:
                raise ValueError(self.model_name)

            elapsed = time.perf_counter() - t0
            print(f"    [{self.model_name}] step {h + 1}/6 (t+{h_min:2d}m) 완료 | best_iter={best_iter} | {elapsed:.1f}s")
            self.models.append(est)

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = [np.clip(m.predict(X), 0.0, None) for m in self.models]
        return np.column_stack(preds).astype("float32")

    def feature_importance_df(self) -> pd.DataFrame:
        imp_cols: Dict[str, np.ndarray] = {}
        for h, m in enumerate(self.models):
            h_min = HORIZON_MINUTES[h]
            if self.model_name == "catboost":
                imp = np.asarray(m.get_feature_importance(), dtype="float64")
            else:
                imp = np.asarray(m.feature_importances_, dtype="float64")
            total = imp.sum()
            imp_cols[f"imp_t+{h_min}m"] = imp / total if total > 0 else imp

        df_imp = pd.DataFrame({"feature": self.feature_names_, **imp_cols})
        df_imp["imp_mean"] = df_imp[[c for c in df_imp.columns if c.startswith("imp_t+")]].mean(axis=1)
        return df_imp.sort_values("imp_mean", ascending=False).reset_index(drop=True)


class NativeMultiOutputGBDT:
    """
    단일 트리 앙상블로 6개 출력을 동시에 예측하는 Native Multi-Output 래퍼.
    - CatBoost: loss_function='MultiRMSE'
    - XGBoost : tree_method='hist', multi_strategy='multi_output_tree'
    (RMSE 목적함수에서만 사용 가능)
    """

    def __init__(
        self,
        model_name: str,
        n_estimators: int = 1500,
        learning_rate: float = 0.03,
        max_depth: int = 6,
        early_stopping_rounds: int = 50,
        intensity_alpha: float = 0.0,
        intensity_beta: float = 1.0,
        seed: int = 42,
        n_jobs: int = -1,
        use_gpu: bool = False,
    ) -> None:
        if model_name not in ("catboost", "xgboost"):
            raise ValueError(f"native multi-output은 catboost/xgboost만 지원합니다: {model_name}")
        self.model_name = model_name
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.early_stopping_rounds = early_stopping_rounds
        self.intensity_alpha = intensity_alpha
        self.intensity_beta = intensity_beta
        self.seed = seed
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.model: Any = None
        self.feature_names_: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> "NativeMultiOutputGBDT":
        self.feature_names_ = list(X_train.columns)
        yt_tr = np.clip(y_train, 0.0, None)
        yt_va = np.clip(y_val, 0.0, None)
        sw_tr = _make_sample_weight(yt_tr.max(axis=1), self.intensity_alpha, self.intensity_beta)

        t0 = time.perf_counter()
        if self.model_name == "catboost":
            from catboost import CatBoostRegressor

            params: Dict[str, Any] = {
                "loss_function": "MultiRMSE",
                "eval_metric": "MultiRMSE",
                "iterations": self.n_estimators,
                "learning_rate": self.learning_rate,
                "depth": min(self.max_depth, 8),
                "l2_leaf_reg": 3.0,
                "random_seed": self.seed,
                "thread_count": self.n_jobs,
                "verbose": False,
                "allow_writing_files": False,
            }
            if self.use_gpu:
                params["task_type"] = "GPU"
            self.model = CatBoostRegressor(**params)
            self.model.fit(
                X_train,
                yt_tr,
                sample_weight=sw_tr,
                eval_set=(X_val, yt_va),
                early_stopping_rounds=self.early_stopping_rounds,
                verbose=False,
            )
            best_iter = self.model.get_best_iteration()
        else:
            import xgboost as xgb

            params = {
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "tree_method": "hist",
                "multi_strategy": "multi_output_tree",
                "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate,
                "max_depth": self.max_depth,
                "min_child_weight": 20,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "early_stopping_rounds": self.early_stopping_rounds,
                "random_state": self.seed,
                "n_jobs": self.n_jobs,
            }
            if self.use_gpu:
                params["device"] = "cuda"
            self.model = xgb.XGBRegressor(**params)
            self.model.fit(
                X_train,
                yt_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, yt_va)],
                verbose=False,
            )
            best_iter = getattr(self.model, "best_iteration", self.n_estimators)

        elapsed = time.perf_counter() - t0
        print(f"    [{self.model_name}:native] 6-step 통합 학습 완료 | best_iter={best_iter} | {elapsed:.1f}s")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(X), 0.0, None).astype("float32")

    def feature_importance_df(self) -> pd.DataFrame:
        if self.model_name == "catboost":
            imp = np.asarray(self.model.get_feature_importance(), dtype="float64")
        else:
            imp = np.asarray(self.model.feature_importances_, dtype="float64")
        total = imp.sum()
        imp_norm = imp / total if total > 0 else imp
        return (
            pd.DataFrame({"feature": self.feature_names_, "imp_mean": imp_norm})
            .sort_values("imp_mean", ascending=False)
            .reset_index(drop=True)
        )


# ---------------------------------------------------------------------------
# 경로 해석 및 예측 후처리 헬퍼
# ---------------------------------------------------------------------------
def _resolve_split_path(data_dir: Optional[str], explicit_path: Optional[str], split_name: str) -> Path:
    if explicit_path:
        return Path(explicit_path)
    if not data_dir:
        raise SystemExit(f"[오류] --data-dir 또는 --{split_name}-path를 지정해야 합니다.")
    base = Path(data_dir)
    for cand in (
        base / f"{split_name}.parquet",
        base / f"{split_name}.csv",
        base / split_name / "monthly",
        base / split_name,
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{split_name} 데이터 파일을 찾을 수 없습니다 (검색 루트: {base})")


def _postprocess_prediction(
    raw_pred: np.ndarray,
    ds: PreparedDataset,
    target_mode: str,
    enforce_lower_bound: bool,
) -> np.ndarray:
    if target_mode == "r5_recon":
        return reconstruct_r15_from_r5(raw_pred, ds.known_r5_prev)
    pred = np.clip(raw_pred, 0.0, None)
    if enforce_lower_bound:
        pred = enforce_r15_lower_bounds(pred, ds.known_r5_prev)
    return pred


def _evaluate_and_collect(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rain_mask: np.ndarray,
    model_name: str,
    split_tag: str,
    all_summaries: List[Dict[str, object]],
    all_horizons: List[pd.DataFrame],
    all_thresholds: List[pd.DataFrame],
) -> None:
    # 1) 실운용 전 구간 평가 (Full)
    df_h_full, df_t_full, sum_full = evaluate_multi_step(
        y_true, y_pred, model_name=model_name, subset_name=f"{split_tag}_full"
    )
    all_summaries.append(sum_full)
    all_horizons.append(df_h_full)
    all_thresholds.append(df_t_full)

    # 2) 강우 기간 마스크 구간 평가 (Rain-Event)
    if np.any(rain_mask):
        df_h_ev, df_t_ev, sum_ev = evaluate_multi_step(
            y_true[rain_mask], y_pred[rain_mask], model_name=model_name, subset_name=f"{split_tag}_rain_event"
        )
        all_summaries.append(sum_ev)
        all_horizons.append(df_h_ev)
        all_thresholds.append(df_t_ev)


def _save_predictions(
    out_path: Path,
    meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rain_mask: np.ndarray,
) -> None:
    df = meta.copy()
    df["rain_event_mask"] = rain_mask
    for h, h_min in enumerate(HORIZON_MINUTES):
        df[f"y_true_t+{h_min}m"] = y_true[:, h]
        df[f"y_pred_t+{h_min}m"] = y_pred[:, h]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)


# ---------------------------------------------------------------------------
# 메인 파이프라인 (학습 + 평가 / Zero-shot 전이 평가 전용)
# ---------------------------------------------------------------------------
def run_eval_only(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    cfg_path = model_dir / "run_config.json"
    feat_path = model_dir / "feature_cols.json"
    if not cfg_path.exists() or not feat_path.exists():
        raise SystemExit(f"[오류] 저장된 모델 설정 파일을 찾을 수 없습니다: {model_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    feature_cols: List[str] = json.loads(feat_path.read_text(encoding="utf-8"))

    test_path = _resolve_split_path(args.data_dir, args.test_path, "test")
    print(f"[전이/평가 전용] 테스트 데이터 로드: {test_path}")
    df_test_raw = load_aws_table(test_path)
    ds_test = build_dataset(
        df_test_raw,
        lookback_min=cfg["lookback_min"],
        lag_mode=cfg["lag_mode"],
        exclude_pa=cfg["exclude_pa"],
        rain_mask_mode=cfg["train_mask_mode"],
        rain_threshold=cfg["rain_threshold"],
        rain_buffer_min=cfg["rain_buffer_min"],
        stations=args.stations,
    )
    # 학습 시점과 동일한 컬럼 순서 및 dtype으로 정렬
    X_test = ds_test.X.reindex(columns=feature_cols).astype("float32")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: List[Dict[str, object]] = []
    all_horizons: List[pd.DataFrame] = []
    all_thresholds: List[pd.DataFrame] = []

    # Persistence 기준선
    pers_pred = known_overlap_persistence_predict(ds_test.current_rn15, ds_test.known_r5_prev)
    _evaluate_and_collect(
        ds_test.y_r15, pers_pred, ds_test.rain_mask, "persistence", "test",
        all_summaries, all_horizons, all_thresholds,
    )

    saved_models = sorted((model_dir / "models").glob("*.joblib"))
    if not saved_models:
        raise SystemExit(f"[오류] {model_dir / 'models'}에 저장된 .joblib 모델이 없습니다.")

    for mpath in saved_models:
        mname = mpath.stem
        print(f"  -> 모델 평가 중: {mname}")
        wrapper = joblib.load(mpath)
        raw_pred = wrapper.predict(X_test)
        pred_r15 = _postprocess_prediction(
            raw_pred, ds_test, cfg["target_mode"], cfg["enforce_lower_bound"]
        )
        _evaluate_and_collect(
            ds_test.y_r15, pred_r15, ds_test.rain_mask, mname, "test",
            all_summaries, all_horizons, all_thresholds,
        )
        _save_predictions(out_dir / f"predictions_{mname}_test.parquet", ds_test.meta, ds_test.y_r15, pred_r15, ds_test.rain_mask)

    _write_and_print_reports(out_dir, all_summaries, all_horizons, all_thresholds)


def _write_and_print_reports(
    out_dir: Path,
    all_summaries: List[Dict[str, object]],
    all_horizons: List[pd.DataFrame],
    all_thresholds: List[pd.DataFrame],
) -> None:
    df_sum = pd.DataFrame(all_summaries)
    df_hor = pd.concat(all_horizons, ignore_index=True)
    df_thr = pd.concat(all_thresholds, ignore_index=True)

    df_sum.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    df_hor.to_csv(out_dir / "metrics_per_horizon.csv", index=False, encoding="utf-8-sig")
    df_thr.to_csv(out_dir / "metrics_thresholds.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 96)
    print("[평가 결과 요약] (순수 미래 +15~+30분 핵심 지표 포함)")
    cols_show = [
        "model", "subset", "RMSE_all6", "RMSE_future15_30",
        "Wet_RMSE_future15_30", "CSI_0p5mm_future15_30", "CSI_5mm_future15_30", "RMSE_t+30m",
    ]
    print(df_sum[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 96)
    print(f"상세 결과 저장 완료: {out_dir}")


def run_train(args: argparse.Namespace) -> None:
    train_path = _resolve_split_path(args.data_dir, args.train_path, "train")
    val_path = _resolve_split_path(args.data_dir, args.val_path, "val")
    test_path = _resolve_split_path(args.data_dir, args.test_path, "test")

    out_dir = Path(args.out_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Train 경로      : {train_path}")
    print(f"Val   경로      : {val_path}")
    print(f"Test  경로      : {test_path}")
    print(f"Lookback 윈도우 : {args.lookback_min}분 ({args.lookback_min // 5}스텝, lag_mode={args.lag_mode})")
    print(f"출력 타깃       : 5분 해상도 6-step (t+5m ~ t+30m) | target_mode={args.target_mode}")
    print(f"학습 강우 마스크: stride=1, mode={args.train_mask_mode}, threshold>{args.rain_threshold}mm")
    print(f"모델 / 방식     : {args.models} | multi_mode={args.multi_mode} | objective={args.objective}")
    print("=" * 80)

    # 1) 데이터 로드 및 5분 리샘플링·피처 구축
    print("\n[1/4] 1분 AWS 데이터 로드 및 5분 인과 피처 생성 중...")
    ds_train = build_dataset(
        load_aws_table(train_path),
        lookback_min=args.lookback_min,
        lag_mode=args.lag_mode,
        exclude_pa=args.exclude_pa,
        rain_mask_mode=args.train_mask_mode,
        rain_threshold=args.rain_threshold,
        rain_buffer_min=args.rain_buffer_min,
        stations=args.stations,
    )
    ds_val = build_dataset(
        load_aws_table(val_path),
        lookback_min=args.lookback_min,
        lag_mode=args.lag_mode,
        exclude_pa=args.exclude_pa,
        rain_mask_mode=args.train_mask_mode,
        rain_threshold=args.rain_threshold,
        rain_buffer_min=args.rain_buffer_min,
        stations=args.stations,
    )
    ds_test = build_dataset(
        load_aws_table(test_path),
        lookback_min=args.lookback_min,
        lag_mode=args.lag_mode,
        exclude_pa=args.exclude_pa,
        rain_mask_mode=args.train_mask_mode,
        rain_threshold=args.rain_threshold,
        rain_buffer_min=args.rain_buffer_min,
        stations=args.stations,
    )

    feature_cols = list(ds_train.X.columns)
    (out_dir / "feature_cols.json").write_text(json.dumps(feature_cols, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) 강우 기간 Stride-1 학습 마스크 + 선택적 무강수 부정 샘플링(dry-sample-ratio)
    rng = np.random.default_rng(args.seed)
    tr_mask = ds_train.rain_mask.copy()
    n_dry_added = 0
    if args.dry_sample_ratio > 0.0:
        dry_idx = np.flatnonzero(~tr_mask)
        n_pick = int(round(len(dry_idx) * min(1.0, args.dry_sample_ratio)))
        if n_pick > 0:
            picked = rng.choice(dry_idx, size=n_pick, replace=False)
            tr_mask[picked] = True
            n_dry_added = n_pick

    if args.val_mask_mode == "full":
        va_mask = np.ones(len(ds_val.X), dtype=bool)
    else:
        va_mask = ds_val.rain_mask.copy()
        if args.dry_sample_ratio > 0.0:
            val_dry_idx = np.flatnonzero(~va_mask)
            n_val_pick = int(round(len(val_dry_idx) * min(1.0, args.dry_sample_ratio)))
            if n_val_pick > 0:
                va_mask[rng.choice(val_dry_idx, size=n_val_pick, replace=False)] = True

    print(
        f"  -> 피처 수: {len(feature_cols)}개\n"
        f"  -> Train: 전체 {len(ds_train.X):,}개 중 학습 선별 {int(tr_mask.sum()):,}개 "
        f"(강우 Stride-1 {int(ds_train.rain_mask.sum()):,} + 무강수 부정샘플 {n_dry_added:,}, {tr_mask.mean() * 100:.2f}%)\n"
        f"  -> Val  : 전체 {len(ds_val.X):,}개 (Early-Stopping용 {int(va_mask.sum()):,}개)\n"
        f"  -> Test : 전체 {len(ds_test.X):,}개 (강우 기간 {int(ds_test.rain_mask.sum()):,}개)"
    )

    if tr_mask.sum() < 100:
        raise SystemExit("[오류] 강우 마스크로 선별된 학습 샘플 수가 너무 적습니다(<100). 데이터 기간을 확인하세요.")

    X_tr = ds_train.X.loc[tr_mask].reset_index(drop=True)
    X_va = ds_val.X.loc[va_mask].reset_index(drop=True)

    if args.target_mode == "r5_recon":
        y_tr_all = np.nan_to_num(ds_train.y_r5, nan=0.0)
        y_va_all = np.nan_to_num(ds_val.y_r5, nan=0.0)
    else:
        y_tr_all = ds_train.y_r15
        y_va_all = ds_val.y_r15

    y_tr = y_tr_all[tr_mask]
    y_va = y_va_all[va_mask]

    all_summaries: List[Dict[str, object]] = []
    all_horizons: List[pd.DataFrame] = []
    all_thresholds: List[pd.DataFrame] = []

    # 3) 기준선 평가 (Known-Overlap Persistence)
    print("\n[2/4] Known-Overlap Persistence 기준선 평가 중...")
    pers_val = known_overlap_persistence_predict(ds_val.current_rn15, ds_val.known_r5_prev)
    pers_test = known_overlap_persistence_predict(ds_test.current_rn15, ds_test.known_r5_prev)
    _evaluate_and_collect(ds_val.y_r15, pers_val, ds_val.rain_mask, "persistence", "val", all_summaries, all_horizons, all_thresholds)
    _evaluate_and_collect(ds_test.y_r15, pers_test, ds_test.rain_mask, "persistence", "test", all_summaries, all_horizons, all_thresholds)

    # 4) LightGBM / CatBoost / XGBoost 학습 및 평가
    selected_models = ["lightgbm", "catboost", "xgboost"] if "all" in args.models else args.models
    print(f"\n[3/4] GBDT 모델 학습 시작: {selected_models}")

    for mname in selected_models:
        print(f"\n  >>> 모델 학습: {mname.upper()} (multi_mode={args.multi_mode}, objective={args.objective})")
        use_native = (args.multi_mode == "native") and (mname in ("catboost", "xgboost")) and (args.objective == "rmse")
        if args.multi_mode == "native" and not use_native:
            print(
                f"    [안내] {mname} + objective={args.objective} 조합은 native multi-output 미지원 -> "
                "Direct 6-step Multi-Output으로 자동 전환합니다."
            )

        if use_native:
            wrapper: Any = NativeMultiOutputGBDT(
                model_name=mname,
                n_estimators=args.n_estimators,
                learning_rate=args.learning_rate,
                max_depth=args.max_depth,
                early_stopping_rounds=args.early_stopping_rounds,
                intensity_alpha=args.intensity_weight_alpha,
                intensity_beta=args.intensity_weight_beta,
                seed=args.seed,
                n_jobs=args.n_jobs,
                use_gpu=args.gpu,
            )
        else:
            wrapper = DirectMultiStepGBDT(
                model_name=mname,
                objective=args.objective,
                tweedie_power=args.tweedie_power,
                quantile_alpha=args.quantile_alpha,
                n_estimators=args.n_estimators,
                learning_rate=args.learning_rate,
                max_depth=args.max_depth,
                early_stopping_rounds=args.early_stopping_rounds,
                intensity_alpha=args.intensity_weight_alpha,
                intensity_beta=args.intensity_weight_beta,
                seed=args.seed,
                n_jobs=args.n_jobs,
                use_gpu=args.gpu,
            )

        wrapper.fit(X_tr, y_tr, X_va, y_va)
        joblib.dump(wrapper, models_dir / f"{mname}.joblib")

        # 변수 중요도 저장
        df_imp = wrapper.feature_importance_df()
        df_imp.to_csv(out_dir / f"feature_importance_{mname}.csv", index=False, encoding="utf-8-sig")

        # Val / Test 예측 및 평가
        val_pred = _postprocess_prediction(wrapper.predict(ds_val.X), ds_val, args.target_mode, args.enforce_lower_bound)
        test_pred = _postprocess_prediction(wrapper.predict(ds_test.X), ds_test, args.target_mode, args.enforce_lower_bound)

        _evaluate_and_collect(ds_val.y_r15, val_pred, ds_val.rain_mask, mname, "val", all_summaries, all_horizons, all_thresholds)
        _evaluate_and_collect(ds_test.y_r15, test_pred, ds_test.rain_mask, mname, "test", all_summaries, all_horizons, all_thresholds)
        _save_predictions(out_dir / f"predictions_{mname}_test.parquet", ds_test.meta, ds_test.y_r15, test_pred, ds_test.rain_mask)

    print("\n[4/4] 평가 리포트 저장 및 출력 중...")
    _write_and_print_reports(out_dir, all_summaries, all_horizons, all_thresholds)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="인천·서울 내륙 AWS 5분 해상도 6-step(30분) Multi-Output GBDT 학습/평가 도구"
    )
    # 데이터 경로
    p.add_argument("--data-dir", default="./data/incheon_aws", help="train/val/test 파일이 위치한 루트 디렉터리")
    p.add_argument("--train-path", default=None, help="Train Parquet/CSV 직접 지정 (생략 시 --data-dir에서 자동 탐색)")
    p.add_argument("--val-path", default=None, help="Val Parquet/CSV 직접 지정")
    p.add_argument("--test-path", default=None, help="Test Parquet/CSV 직접 지정")
    p.add_argument("--stations", nargs="+", type=int, default=None, help="특정 지점번호만 필터링 (생략 시 파일 내 전체 지점)")
    p.add_argument("--out-dir", default="./outputs/gbdt_lb180", help="모델·지표·예측 결과 저장 디렉터리")

    # 입력 윈도우 및 피처 설정
    p.add_argument("--lookback-min", type=int, default=180, help="최대 입력 기간(분, 5의 배수, 기본값: 180분)")
    p.add_argument("--lag-mode", choices=["multiscale", "full"], default="multiscale", help="Lag 생성 밀도 (multiscale 권장 / full 전체 5분 간격)")
    p.add_argument("--exclude-pa", action="store_true", help="현지기압(PA) 제외 (고도 차가 큰 서울 Zero-shot 전이 비교용)")

    # 강우 마스크 설정 (Stride = 1)
    p.add_argument(
        "--train-mask-mode",
        choices=["event", "input_rain", "target_rain", "buffer"],
        default="event",
        help="강우 기간 Stride-1 학습 마스크 기준 (event: 입력 또는 30분 타깃에 강우 존재 시 포함)",
    )
    p.add_argument("--rain-threshold", type=float, default=0.0, help="강우 판정 임계치(mm, 기본 > 0.0)")
    p.add_argument("--rain-buffer-min", type=int, default=60, help="buffer 모드일 때 전후 버퍼(분)")
    p.add_argument("--dry-sample-ratio", type=float, default=0.0, help="무강수 구간 부정 샘플링 혼합 비율(0.0~1.0, 예: 0.10 -> test_full 오경보 대폭 억제)")
    p.add_argument("--val-mask-mode", choices=["rain_event", "full"], default="rain_event", help="Early Stopping용 Val 구간 기준")

    # 모델 및 Multi-Output 설정
    p.add_argument(
        "--models",
        nargs="+",
        choices=["all", "lightgbm", "catboost", "xgboost"],
        default=["all"],
        help="학습할 모델 선택 (기본: all = lightgbm + catboost + xgboost)",
    )
    p.add_argument("--multi-mode", choices=["direct", "native"], default="direct", help="direct: 스텝별 6모델 / native: MultiRMSE·vector-leaf")
    p.add_argument("--target-mode", choices=["r15", "r5_recon"], default="r15", help="r15: RN-15m 직접 6-step / r5_recon: 5분 증분 예측 후 RN-15m 복원")
    p.add_argument("--enforce-lower-bound", action="store_true", help="t+5m, t+10m 예측치가 이미 내린 강우량 미만으로 내려가지 않도록 물리 하한 보정")
    p.add_argument("--objective", choices=["rmse", "tweedie", "huber", "quantile"], default="rmse", help="회귀 손실함수 (tweedie: 영과잉, quantile: 상위 분위수 호우 경보)")
    p.add_argument("--tweedie-power", type=float, default=1.5, help="Tweedie variance power (1 < p < 2)")
    p.add_argument("--quantile-alpha", type=float, default=0.80, help="quantile 목적함수 분위수(예: 0.80 = 상위 20% 경보선)")
    p.add_argument("--intensity-weight-alpha", type=float, default=0.0, help="고강우 샘플 가중치 w = 1 + alpha * y^beta (0이면 균일 가중치)")
    p.add_argument("--intensity-weight-beta", type=float, default=1.0, help="고강우 가중치 지수 beta")

    # 하이퍼파라미터
    p.add_argument("--n-estimators", type=int, default=1500, help="최대 트리 개수")
    p.add_argument("--learning-rate", type=float, default=0.03, help="학습률")
    p.add_argument("--max-depth", type=int, default=6, help="최대 트리 깊이")
    p.add_argument("--early-stopping-rounds", type=int, default=50, help="조기 종료 라운드")
    p.add_argument("--seed", type=int, default=42, help="랜덤 시드")
    p.add_argument("--n-jobs", type=int, default=-1, help="CPU 스레드 수")
    p.add_argument("--gpu", action="store_true", help="GPU 가속 사용")

    # 전이 평가 전용 모드
    p.add_argument("--eval-only", action="store_true", help="학습 없이 저장된 모델로 테스트(서울 전이 등) 평가만 수행")
    p.add_argument("--model-dir", default=None, help="--eval-only 시 기존 학습 결과 폴더 경로")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.eval_only:
        if not args.model_dir:
            raise SystemExit("[오류] --eval-only 사용 시 --model-dir을 반드시 지정해야 합니다.")
        run_eval_only(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
