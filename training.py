"""Универсальное обучение табличной модели с кросс-валидацией.

Главная точка входа - train_and_predict(X, y, X_test, task_type, metric, config, time_budget).
Модуль не знает ничего о конкретном датасете: тип задачи и метрика приходят снаружи,
эксперимент задается словарем config, поэтому функцию можно вызывать в цикле гипотез.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from time_budget import available_cpus, limit_openmp

limit_openmp()

from data_tools import label_available_at as _label_available_at
from leak_audit import LeakAuditError
from submission import repair_numeric, target_filler

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

TASK_TYPES = ("regression", "binary", "multiclass")
CLASSIFICATION = ("binary", "multiclass")


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    # Быстрая матрица ошибок через bincount, в разы быстрее sklearn
    k = int(max(y_true.max(), y_pred.max())) + 1
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def _per_class_f1(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    # Как в sklearn: классы, которых нет ни в y_true, ни в y_pred, не учитываются
    return f1, denom > 0


def _macro_f1(y_true, y_pred):
    f1, present = _per_class_f1(_confusion(y_true, y_pred))
    return float(f1[present].mean())


def _weighted_f1(y_true, y_pred):
    cm = _confusion(y_true, y_pred)
    f1, _ = _per_class_f1(cm)
    support = cm.sum(1)
    return float((f1 * support).sum() / support.sum())


def _binary_f1(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def _accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def _balanced_accuracy(y_true, y_pred):
    cm = _confusion(y_true, y_pred)
    support = cm.sum(1)
    mask = support > 0
    return float((np.diag(cm)[mask] / support[mask]).mean())


def _mcc(y_true, y_pred):
    cm = _confusion(y_true, y_pred).astype(float)
    t_sum, p_sum = cm.sum(1), cm.sum(0)
    n, correct = cm.sum(), np.trace(cm)
    cov_tp = correct * n - t_sum @ p_sum
    cov_pp = n * n - p_sum @ p_sum
    cov_tt = n * n - t_sum @ t_sum
    denom = np.sqrt(cov_tt * cov_pp)
    return float(cov_tp / denom) if denom > 0 else 0.0


def _roc_auc(y_true, proba):
    if proba.shape[1] == 2:
        return float(roc_auc_score(y_true, proba[:, 1]))
    return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                               labels=np.arange(proba.shape[1])))


def _gini(y_true, proba):
    return 2 * _roc_auc(y_true, proba) - 1


def _pr_auc(y_true, proba):
    return float(average_precision_score(y_true, proba[:, 1]))


def _logloss(y_true, proba):
    # Быстрее sklearn, результат тот же: нормировка строк и клиппинг на машинный eps
    eps = np.finfo(proba.dtype).eps
    p = proba[np.arange(len(y_true)), y_true] / proba.sum(1)
    return float(-np.mean(np.log(np.clip(p, eps, 1 - eps))))


def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _rmsle(y_true, y_pred):
    return float(np.sqrt(np.mean((np.log1p(np.clip(y_pred, 0, None)) - np.log1p(y_true)) ** 2)))


def _smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.divide(2 * np.abs(y_pred - y_true), denom, out=np.zeros_like(denom), where=denom > 0)
    return float(np.mean(ratio))


def _wmape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    total = float(np.abs(y_true).sum())
    return float(np.abs(y_pred - y_true).sum() / total) if total > 0 else float(np.abs(y_pred - y_true).mean())


def _brier(y_true, proba):
    return float(np.mean((proba[:, 1] - (np.asarray(y_true) == 1)) ** 2))


# Metrics whose optimal constant is a median: trained with absolute-error objectives.
_L1_METRICS = frozenset({"mae", "medae", "wmape", "smape"})


@dataclass(frozen=True)
class Metric:
    name: str
    func: Callable[[np.ndarray, np.ndarray], float]
    greater_is_better: bool
    needs_proba: bool
    task_types: tuple[str, ...]


METRICS: dict[str, Metric] = {m.name: m for m in [
    # Регрессия
    Metric("rmse", _rmse, False, False, ("regression",)),
    Metric("mse", lambda y, p: float(mean_squared_error(y, p)), False, False, ("regression",)),
    Metric("mae", lambda y, p: float(mean_absolute_error(y, p)), False, False, ("regression",)),
    Metric("r2", lambda y, p: float(r2_score(y, p)), True, False, ("regression",)),
    Metric("rmsle", _rmsle, False, False, ("regression",)),
    Metric("mape", lambda y, p: float(mean_absolute_percentage_error(y, p)), False, False, ("regression",)),
    Metric("smape", _smape, False, False, ("regression",)),
    Metric("wmape", _wmape, False, False, ("regression",)),
    Metric("medae", lambda y, p: float(median_absolute_error(y, p)), False, False, ("regression",)),
    # Классификация по меткам
    Metric("macro_f1", _macro_f1, True, False, CLASSIFICATION),
    Metric("weighted_f1", _weighted_f1, True, False, CLASSIFICATION),
    Metric("f1", _binary_f1, True, False, ("binary",)),
    Metric("accuracy", _accuracy, True, False, CLASSIFICATION),
    Metric("balanced_accuracy", _balanced_accuracy, True, False, CLASSIFICATION),
    Metric("mcc", _mcc, True, False, CLASSIFICATION),
    # Классификация по вероятностям
    Metric("roc_auc", _roc_auc, True, True, CLASSIFICATION),
    Metric("gini", _gini, True, True, ("binary",)),
    Metric("pr_auc", _pr_auc, True, True, ("binary",)),
    Metric("logloss", _logloss, False, True, CLASSIFICATION),
    Metric("brier", _brier, False, True, ("binary",)),
]}

_METRIC_ALIASES = {
    "root_mean_squared_error": "rmse", "mean_squared_error": "mse",
    "mean_absolute_error": "mae", "l1": "mae", "l2": "mse", "r2_score": "r2",
    "f1_macro": "macro_f1", "macro_f1_score": "macro_f1", "f1_weighted": "weighted_f1",
    "f1_score": "f1", "binary_f1": "f1", "acc": "accuracy",
    "auc": "roc_auc", "rocauc": "roc_auc", "roc_auc_ovr": "roc_auc",
    "average_precision": "pr_auc", "prauc": "pr_auc",
    "log_loss": "logloss", "cross_entropy": "logloss", "mlogloss": "logloss",
    "matthews_corrcoef": "mcc",
    "micro_f1": "accuracy", "f1_micro": "accuracy", "brier_score": "brier", "brier_score_loss": "brier",
    "median_absolute_error": "medae", "symmetric_mape": "smape", "sym_mape": "smape",
    "weighted_mape": "wmape", "wape": "wmape", "auprc": "pr_auc", "auc_pr": "pr_auc", "pr_auc_score": "pr_auc",
}

DEFAULT_METRIC = {"regression": "rmse", "binary": "roc_auc", "multiclass": "macro_f1"}


def get_metric(name: str | None, task_type: str) -> Metric:
    """Найти метрику по имени. Неизвестная или несовместимая - дефолт по типу задачи."""
    key = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    key = _METRIC_ALIASES.get(key, key)
    if key == "f1" and task_type == "multiclass":
        key = "macro_f1"
    metric = METRICS.get(key)
    if metric is None:
        logger.warning("Неизвестная метрика %r, беру дефолт %s", name, DEFAULT_METRIC[task_type])
        return METRICS[DEFAULT_METRIC[task_type]]
    if task_type not in metric.task_types:
        logger.warning("Метрика %s не подходит для %s, беру дефолт %s",
                       key, task_type, DEFAULT_METRIC[task_type])
        return METRICS[DEFAULT_METRIC[task_type]]
    return metric


def _is_better(new: float, old: float, greater: bool, eps: float = 1e-12) -> bool:
    return new > old + eps if greater else new < old - eps


# ---------------------------------------------------------------------------
# Конфиг
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "model": "lightgbm",          # lightgbm, catboost, xgboost
    "params": {},                 # переопределение гиперпараметров модели
    "features": None,             # список признаков, None - все колонки
    "n_folds": 5,
    "seed": 42,                   # сид модели
    "fold_seed": None,            # сид разбиения на фолды, None - равен seed
    "clip_target": True,          # регрессия: клиппинг предсказаний в диапазон таргета train
    "num_boost_round": 3000,
    "early_stopping_rounds": 100,
    "es_metric": "auto",
    "regularized_ap": False,
    "log_target": None,           # log1p таргета в регрессии, None - авто (только для rmsle)
    "sqrt_target": False,
    "class_weight": None,         # None или "balanced"
    "positive_class": None,
    "postprocess": True,          # подбор весов классов под метрику по меткам
    "n_jobs": None,               # None - min(8, число CPU)
    "split": None,                # None - случайные фолды; {"type": "group", "column": c} - группы
    "cat_encoding": "native",     # native - категории как есть; frequency - доля значения в train
    "target_encoding": None,      # колонки-ключи X: среднее таргета по ключу считается внутри фолдов
    "te_lag": True,
    "categorical_ids": False,
    "entity_history": False,
    "ad_history": False,
    "ad_history_window": 20,
    "ad_history_smoothing": 20.,
    "audit_required": False,
    "auto_features": False,
    "event_calendar": False,
    "fold_preprocess": False,
    "rare_min_freq": 0,
    "catboost_ordered_ctr": False,
    "event_activity": False,
    "causal_history": False,
    "history_window": 64,
    "history_smoothing": 24.,
    "history_since_positive": True,
    "recency_days": None,
    "mae_objective": None,        # explicit l1, huber or quantile loss for regression
    "mae_shift": False,
    "profile_categories": False,
    "label_delay_unit": None,     # duration target from event time until the label is known
    "refit_full": False,          # дообучить модель на всем train и усреднить с моделями фолдов
}

_ROUND_KEYS = ("n_estimators", "num_iterations", "num_boost_round", "iterations", "num_rounds")
_MIN_ROUNDS = 20                  # меньше этого по бюджету времени не урезаем
_TE_SMOOTHING = 2.0               # сглаживание среднего по ключу к общему среднему, «виртуальных строк»
_TE_INNER_FOLDS = 5               # внутренние фолды для кодирования строк обучающей части
_REFIT_ROUNDS = 1.15              # на всем train раундов больше, чем в среднем на фолде: данных больше
REGULARIZED_PARAMS = {
    "lightgbm": [{"max_depth": depth, "num_leaves": 2**depth, "min_child_samples": leaf,
                  "lambda_l2": l2, "feature_fraction": fraction}
                 for depth, leaf, l2, fraction in ((3, 30, 8., .8), (5, 150, 20., .5))],
    "xgboost": [{"max_depth": depth, "min_child_weight": leaf, "lambda": l2, "colsample_bytree": fraction}
                for depth, leaf, l2, fraction in ((3, 30, 8., .8), (5, 150, 20., .5))],
    "catboost": [{"depth": depth, "min_data_in_leaf": leaf, "l2_leaf_reg": l2, "rsm": fraction,
                  "grow_policy": "Depthwise"}
                 for depth, leaf, l2, fraction in ((3, 30, 8., .8), (5, 150, 20., .5))],
}


def _resolve_config(config: dict | None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in (config or {}).items():
        if key not in DEFAULT_CONFIG:
            logger.warning("Неизвестный ключ конфига %r проигнорирован", key)
            continue
        cfg[key] = copy.deepcopy(value)
    cfg["params"] = dict(cfg["params"] or {})
    # Число раундов могли передать внутри params под любым из привычных имен
    for key in _ROUND_KEYS:
        if key in cfg["params"]:
            cfg["num_boost_round"] = int(cfg["params"].pop(key))
    cfg["model"] = str(cfg["model"]).strip().lower()
    if cfg["es_metric"] not in ("auto", "logloss"):
        raise ValueError("es_metric must be auto or logloss")
    if cfg["rare_min_freq"] < 0:
        raise ValueError("rare_min_freq must be nonnegative")
    if cfg["mae_objective"] not in (None, "l1", "huber", "quantile"):
        raise ValueError("mae_objective must be l1, huber or quantile")
    max_jobs = available_cpus()
    requested = int(cfg["n_jobs"] or max_jobs)
    cfg["n_jobs"] = min(max_jobs, requested) if requested > 0 else max_jobs
    for key in ("num_threads", "num_thread", "nthread", "nthreads", "n_jobs", "thread_count"):
        cfg["params"].pop(key, None)
    for key in ("device", "devices", "device_type", "task_type", "gpu_id", "predictor"):
        cfg["params"].pop(key, None)
    if cfg["params"].get("tree_method") == "gpu_hist":
        cfg["params"]["tree_method"] = "hist"
    if cfg["fold_seed"] is None:
        cfg["fold_seed"] = cfg["seed"]
    return cfg


def _check_backend(name: str) -> str:
    aliases = {"lightgbm": "lightgbm", "lgbm": "lightgbm", "lgb": "lightgbm",
               "catboost": "catboost", "cb": "catboost", "xgboost": "xgboost", "xgb": "xgboost",
               "hgb": "hgb", "linear": "linear"}
    backend = aliases.get(name, "lightgbm")
    if backend_available(backend):
        return backend
    for fallback in ("lightgbm", "catboost", "xgboost", "hgb", "linear"):
        if fallback != backend and backend_available(fallback):
            logger.warning("Backend %s unavailable, using %s", backend, fallback)
            return fallback
    raise RuntimeError("No supported boosting backend is available")


def backend_available(name, *, diagnostics=None):
    try:
        importlib.import_module({"hgb": "sklearn.ensemble", "linear": "sklearn.linear_model"}.get(name, name))
    except (ImportError, OSError) as exc:
        if diagnostics is not None:
            diagnostics[name] = f"fail({type(exc).__name__}: {exc})".replace("\n", " ")
        return False
    if diagnostics is not None:
        diagnostics[name] = "ok"
    return True


# ---------------------------------------------------------------------------
# Подготовка данных
# ---------------------------------------------------------------------------

def _is_categorical(s: pd.Series) -> bool:
    return (isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s))


def unseen_category_share(X: pd.DataFrame, X_test: pd.DataFrame) -> dict[str, float]:
    """Доля строк test с категорией, которой нет в train, по каждой категориальной колонке."""
    shares = {}
    for col in X.columns:
        if col in X_test.columns and _is_categorical(X[col]):
            t = X_test[col]
            shares[col] = float((t.notna() & ~t.isin(set(X[col].dropna()))).mean())
    return shares


def _prepare_features(X: pd.DataFrame, X_test: pd.DataFrame, features: list | None,
                      cat_encoding: str = "native", rare_min_freq: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Отбор признаков и приведение типов. Одна копия на датафрейм, исходники не меняются.

    cat_encoding="frequency" заменяет категорию ее долей в train, новые значения test получают 0.
    Это устойчивее к категориям, которых не было в обучении: они ведут себя как самые редкие.
    """
    if features is None:
        features = list(X.columns)
    missing = [c for c in features if c not in X.columns or c not in X_test.columns]
    if missing:
        raise ValueError(f"Признаки отсутствуют в X или X_test: {missing[:20]}")
    if not features:
        raise ValueError("Пустой список признаков")

    Xp, Xtp = X[features].copy(), X_test[features].copy()
    cat_cols = []
    for col in features:
        s = Xp[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            # Даты в секунды, NaT превращается в NaN
            for df in (Xp, Xtp):
                from data_tools import to_utc_naive
                d = to_utc_naive(df[col])
                df[col] = np.where(d.isna(), np.nan, d.astype("int64") / 1e9)
        elif _is_categorical(s) and cat_encoding == "frequency":
            freq = s.value_counts(normalize=True)
            Xp[col] = s.map(freq).astype(float)
            t = Xtp[col]
            Xtp[col] = t.map(freq).astype(float).where(t.isna() | t.isin(freq.index), 0.0)
        elif _is_categorical(s):
            if rare_min_freq:
                counts = s.astype("string").value_counts()
                known = counts.index[counts >= rare_min_freq]
                categories = known.union(pd.Index(["__rare__"]), sort=False)
                for frame in (Xp, Xtp):
                    values = frame[col].astype("string")
                    collapsed = values.where(values.isna() | values.isin(known), "__rare__")
                    frame[col] = pd.Categorical(collapsed, categories=categories)
            else:
                cat = s.astype("category").cat.remove_unused_categories()
                Xp[col] = cat
                Xtp[col] = pd.Categorical(Xtp[col], categories=cat.cat.categories)
            cat_cols.append(col)
        elif pd.api.types.is_bool_dtype(s):
            Xp[col] = s.astype("float32")
            Xtp[col] = Xtp[col].astype("float32")
    return Xp, Xtp, cat_cols


def _to_catboost_frame(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    # CatBoost требует строковые категории без NaN
    if not cat_cols:
        return df
    out = df.copy(deep=False)
    for col in cat_cols:
        out[col] = df[col].astype(object).where(df[col].notna(), "__nan__").astype(str)
    return out


def _time_values(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.replace([np.inf, -np.inf], np.nan)
    from data_tools import parse_event_datetime
    return parse_event_datetime(series)


def _time_folds(times, y_enc, n_folds, task_type, metric):
    """Expanding windows of distinct event times; equal timestamps stay together."""
    ranks, unique = pd.factorize(times, sort=True)
    if len(unique) < 2:
        raise ValueError("Chronological validation needs at least two distinct event times")
    blocks = np.array_split(np.arange(len(unique)), min(len(unique), max(2, int(n_folds) + 1)))
    folds = []
    n_classes = len(np.unique(y_enc))
    for block in blocks[1:]:
        train = np.flatnonzero((ranks >= 0) & (ranks < block[0]))
        valid = np.flatnonzero((ranks >= block[0]) & (ranks <= block[-1]))
        if task_type in CLASSIFICATION and np.unique(y_enc[train]).size < n_classes:
            continue
        if metric in ("roc_auc", "gini") and np.unique(y_enc[valid]).size < n_classes:
            continue
        folds.append((train, valid))
    if not folds:
        raise ValueError("No chronological validation window has sufficient class coverage")
    return folds


def _past_monitor(train_idx, times, y_fit, task_type, available_at=None):
    """Use a chronological training tail for early stopping without reading outer labels."""
    ranks, distinct = pd.factorize(times.iloc[train_idx], sort=True)
    cut = len(distinct) - max(1, (len(distinct) + 9) // 10)
    prefix, tail = train_idx[ranks < cut], train_idx[ranks >= cut]
    if available_at is not None and len(tail):
        prefix = prefix[(available_at.iloc[prefix] < times.iloc[tail].min()).to_numpy()]
    if len(prefix) >= 2 and (task_type not in CLASSIFICATION or
                             np.unique(y_fit[prefix]).size == np.unique(y_fit[train_idx]).size):
        return prefix, tail, "past_holdout"
    # A single time group or a class first seen in the tail prevents an inner split.
    # Bound the rounds and use a training-only monitor; no outer labels reach the backend.
    return train_idx, train_idx[:2048], "training_monitor"


def _make_folds(y_enc: np.ndarray, task_type: str, n_folds: int, seed: int,
                groups: np.ndarray | None = None) -> list:
    n = len(y_enc)
    n_folds = max(2, min(int(n_folds), n))
    if groups is not None:
        # Группа целиком в одном фолде: валидация похожа на test с новыми значениями группы
        n_groups = len(pd.unique(groups))
        if n_groups >= 2:
            n_folds = min(n_folds, n_groups)
            return list(GroupKFold(n_splits=n_folds).split(np.zeros(n), groups=groups))
        raise ValueError("Grouped validation needs at least two groups")
    if task_type in CLASSIFICATION:
        min_count = int(np.unique(y_enc, return_counts=True)[1].min())
        if min_count < n_folds:
            new = max(2, min_count)
            logger.warning("В редком классе %d объектов, число фолдов %d -> %d", min_count, n_folds, new)
            n_folds = new
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(n), y_enc))
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(n)))


def _iid_monitor(fit, y, task_type, seed, groups):
    """Pick an inner holdout inside the outer fit, preserving group boundaries."""
    inner_groups = groups[fit] if groups is not None else None
    n_classes = np.unique(y[fit]).size
    try:
        for tr, va in _make_folds(y[fit], task_type, 5, seed, inner_groups):
            if task_type == "regression" or np.unique(y[fit[tr]]).size == n_classes:
                return fit[tr], fit[va]
    except ValueError:
        pass
    return fit, fit[:2048]


# ---------------------------------------------------------------------------
# Кодирование по таргету
# ---------------------------------------------------------------------------

def _te_targets(y_scaled: np.ndarray, y_enc: np.ndarray, task_type: str, n_classes: int) -> np.ndarray:
    """Что усредняем по ключу: таргет регрессии, долю класса 1 или доли всех классов."""
    if task_type == "regression":
        return y_scaled.reshape(-1, 1).astype(float)
    if task_type == "binary":
        return (y_enc == 1).astype(float).reshape(-1, 1)
    return np.eye(n_classes)[y_enc]


def _te_stats(keys_fit: np.ndarray, Y_fit: np.ndarray, keys_apply: np.ndarray) -> np.ndarray:
    """Сглаженное среднее Y по ключу и число строк с ключом. Новый ключ -> NaN и 0."""
    prior = Y_fit.mean(axis=0)
    frame = pd.DataFrame(Y_fit)
    frame["__key"] = keys_fit
    grouped = frame.groupby("__key", sort=False)
    sums, counts = grouped.sum(), grouped.size()
    pos = sums.index.get_indexer(keys_apply)
    seen = pos >= 0
    out = np.full((len(keys_apply), Y_fit.shape[1] + 1), np.nan)
    n = counts.to_numpy()[pos[seen]].astype(float)
    out[seen, :-1] = (sums.to_numpy()[pos[seen]] + _TE_SMOOTHING * prior) / (n[:, None] + _TE_SMOOTHING)
    out[:, -1] = 0.0
    out[seen, -1] = n
    return out


def _te_lag(keys_fit: np.ndarray, periods_fit: np.ndarray, Y_fit: np.ndarray,
            keys_apply: np.ndarray, periods_apply: np.ndarray) -> np.ndarray:
    """Таргет той же сущности в ближайшем другом периоде и расстояние до него.

    Для нового года прошлогоднее значение сущности обычно точнее ее среднего за все годы:
    сущности со временем меняются. При равном расстоянии берем более ранний период.
    Свой период не используется. Нет других периодов -> NaN.
    """
    width = Y_fit.shape[1]
    fit = pd.DataFrame(Y_fit, columns=[f"y{j}" for j in range(width)])
    fit["key"], fit["period"] = keys_fit, periods_fit
    table = fit.groupby(["key", "period"], sort=False).mean().reset_index()
    apply = pd.DataFrame({"key": keys_apply, "period": periods_apply, "row": np.arange(len(keys_apply))})
    merged = apply.merge(table, on="key", suffixes=("", "_fit"))
    merged = merged[merged["period_fit"] != merged["period"]]
    distance = (merged["period_fit"] - merged["period"]).abs()
    merged = merged.assign(order=distance + 0.1 * (merged["period_fit"] > merged["period"]), distance=distance)
    best = merged.sort_values(["row", "order"]).drop_duplicates("row")
    out = np.full((len(keys_apply), width + 1), np.nan)
    rows = best["row"].to_numpy()
    out[rows, :width] = best[[f"y{j}" for j in range(width)]].to_numpy()
    out[rows, width] = best["distance"].to_numpy()
    return out


def _target_encode(keys: dict, keys_test: dict, Y: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray,
                   groups: np.ndarray | None, seed: int,
                   periods: tuple | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Признаки по таргету для одного фолда: (обучающая часть, валидация, test).

    Валидация и test кодируются статистикой всей обучающей части. Строки самой обучающей
    части - внутренними фолдами, чтобы строка не видела свой таргет: иначе модель решит,
    что признак точнее, чем он будет на test. Внутренние фолды повторяют внешнее разбиение
    (группами, если оно групповое), чтобы признак вел себя так же, как на test.
    periods - (периоды размеченных строк, периоды test): тогда добавляется значение
    сущности в ближайшем другом периоде.
    """
    inner_groups = None if groups is None else groups[tr_idx]
    if inner_groups is not None and len(pd.unique(inner_groups)) >= 2:
        n_inner = min(_TE_INNER_FOLDS, len(pd.unique(inner_groups)))
        inner = list(GroupKFold(n_splits=n_inner).split(tr_idx, groups=inner_groups))
    else:
        inner = list(KFold(n_splits=min(_TE_INNER_FOLDS, len(tr_idx)), shuffle=True,
                           random_state=seed).split(tr_idx))
    parts_tr, parts_va, parts_te = [], [], []
    for name in keys:
        k_tr, Y_tr = keys[name][tr_idx], Y[tr_idx]
        enc_tr = np.full((len(tr_idx), Y.shape[1] + 1), np.nan)
        for fit, apply in inner:
            enc_tr[apply] = _te_stats(k_tr[fit], Y_tr[fit], k_tr[apply])
        parts_tr.append(enc_tr)
        parts_va.append(_te_stats(k_tr, Y_tr, keys[name][va_idx]))
        parts_te.append(_te_stats(k_tr, Y_tr, keys_test[name]))
        if periods is not None:
            p_lab, p_test = periods
            p_tr = p_lab[tr_idx]
            lag_tr = np.full((len(tr_idx), Y.shape[1] + 1), np.nan)
            for fit, apply in inner:
                lag_tr[apply] = _te_lag(k_tr[fit], p_tr[fit], Y_tr[fit], k_tr[apply], p_tr[apply])
            parts_tr.append(lag_tr)
            parts_va.append(_te_lag(k_tr, p_tr, Y_tr, keys[name][va_idx], p_lab[va_idx]))
            parts_te.append(_te_lag(k_tr, p_tr, Y_tr, keys_test[name], p_test))
    return np.hstack(parts_tr), np.hstack(parts_va), np.hstack(parts_te)


def _te_columns(names: list[str], width: int, lag: bool = False) -> list[str]:
    columns = []
    for name in names:
        columns += [f"{name}__te{j}" for j in range(width - 1)] + [f"{name}__te_count"]
        if lag:
            columns += [f"{name}__lag{j}" for j in range(width - 1)] + [f"{name}__lag_distance"]
    return columns


def _with_columns(X: pd.DataFrame, values: np.ndarray, columns: list[str]) -> pd.DataFrame:
    return pd.concat([X, pd.DataFrame(values, index=X.index, columns=columns)], axis=1)


def _past_encoding(fit_keys, available, targets, query_keys, query_times, smoothing=0):
    """Encode each row with labels that were already observable for its key."""
    history = pd.DataFrame(targets)
    values = list(history.columns)
    # Factorize once so pandas receives matching int64 key buffers on every platform.
    codes, _ = pd.factorize(np.concatenate([fit_keys, query_keys]))
    history["key"] = codes[:len(fit_keys)].astype("int64")
    history["when"] = available.array
    history = history.sort_values("when", kind="stable")
    grouped = history.groupby("key", sort=False)
    history["count"] = grouped.cumcount() + 1
    history[values] = grouped[values].cumsum()
    query = pd.DataFrame({"key": codes[len(fit_keys):].astype("int64"), "when": query_times.array})
    ordered = query.dropna(subset=["when"]).sort_values("when", kind="stable")
    prior = pd.merge_asof(ordered, history, on="when", by="key", allow_exact_matches=False)
    prior.index = ordered.index
    prior = prior.reindex(query.index)
    counts = prior["count"].fillna(0).to_numpy()
    if smoothing:
        pos = history["when"].searchsorted(query_times, side="left")
        order = np.argsort(available.to_numpy(), kind="stable")
        totals = np.vstack([np.zeros(len(values)), targets[order].cumsum(axis=0)])
        global_mean = totals[pos] / np.maximum(pos, 1)[:, None]
        mean = (prior[values].fillna(0).to_numpy() + smoothing * global_mean) / (counts[:, None] + smoothing)
        mean[(pos == 0) | query_times.isna().to_numpy()] = np.nan
    else:
        mean = prior[values].div(prior["count"], axis=0)
    return np.column_stack([mean, np.log1p(counts)])


# ---------------------------------------------------------------------------
# Бэкенды моделей
# ---------------------------------------------------------------------------

def _lgb_params(task_type, metric, n_classes, cfg):
    params = {
        "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l2": 1.0, "max_bin": 255, "verbosity": -1,
        "num_threads": cfg["n_jobs"], "seed": cfg["seed"],
    }
    if task_type == "regression":
        objective = cfg.get("mae_objective") or ("l1" if metric.name in _L1_METRICS else
                                                 {"mape": "mape"}.get(metric.name, "regression"))
        if objective == "quantile":
            params["alpha"] = .5
        params.update(objective=objective, metric="l1" if metric.name in _L1_METRICS else "l2")
    elif task_type == "binary":
        monitor_ap = metric.name == "pr_auc" and cfg["es_metric"] == "auto"
        params.update(objective="binary", metric="average_precision" if monitor_ap else "binary_logloss")
    else:
        params.update(objective="multiclass", num_class=n_classes, metric="multi_logloss")
    params.update(cfg["params"])
    return params


def _fit_lightgbm(Xtr, ytr, wtr, Xva, yva, Xte, task_type, metric, n_classes, cfg, deadline):
    import lightgbm as lgb

    params = _lgb_params(task_type, metric, n_classes, cfg)
    # A single-class monitor cannot rank positives against negatives.
    if task_type == "binary" and params.get("metric") == "average_precision" and np.unique(yva).size < 2:
        params["metric"] = "binary_logloss"
    dtrain = lgb.Dataset(Xtr, ytr, weight=wtr)
    dvalid = lgb.Dataset(Xva, yva, reference=dtrain)
    state = {"time_stopped": False, "best_iter": 0, "best": None}

    def time_callback(env):
        # Сами отслеживаем лучшую итерацию, чтобы при остановке по времени не потерять ее
        _, _, value, higher = env.evaluation_result_list[0][:4]
        if state["best"] is None or _is_better(value, state["best"], higher):
            state["best"], state["best_iter"] = value, env.iteration
        if time.monotonic() >= deadline:
            state["time_stopped"] = True
            raise lgb.callback.EarlyStopException(state["best_iter"], env.evaluation_result_list)
    time_callback.order = 40

    evaluation = {}
    booster = lgb.train(
        params, dtrain, num_boost_round=cfg["num_boost_round"], valid_sets=[dvalid],
        callbacks=[lgb.record_evaluation(evaluation), time_callback] + ([] if cfg.get("final_fit") else
                   [lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)]),
    )
    best = booster.current_iteration() if cfg.get("final_fit") else booster.best_iteration or booster.current_iteration()
    pva = booster.predict(Xva, num_iteration=best, num_threads=cfg["n_jobs"])
    pte = booster.predict(Xte, num_iteration=best, num_threads=cfg["n_jobs"])
    if task_type == "binary":
        pva, pte = np.column_stack([1 - pva, pva]), np.column_stack([1 - pte, pte])
    monitor_history = next(iter(evaluation.values()))
    last = len(next(iter(monitor_history.values())))
    return pva, pte, best, state["time_stopped"], last


def _fit_xgboost(Xtr, ytr, wtr, Xva, yva, Xte, task_type, metric, n_classes, cfg, deadline):
    import xgboost as xgb

    params = {
        "eta": 0.05, "max_depth": 7, "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 1.0, "lambda": 1.0, "tree_method": "hist", "max_bin": 256,
        "nthread": cfg["n_jobs"], "seed": cfg["seed"], "verbosity": 0,
    }
    if task_type == "regression":
        loss = cfg.get("mae_objective") or ("l1" if metric.name in _L1_METRICS else None)
        objective = {"l1": "reg:absoluteerror", "quantile": "reg:quantileerror",
                     "huber": "reg:pseudohubererror"}.get(loss, "reg:squarederror")
        params.update(objective=objective, eval_metric="mae" if metric.name in _L1_METRICS else "rmse")
        if loss == "quantile":
            params["quantile_alpha"] = .5
    elif task_type == "binary":
        monitor_ap = metric.name == "pr_auc" and cfg["es_metric"] == "auto" and np.unique(yva).size == 2
        params.update(objective="binary:logistic", eval_metric="aucpr" if monitor_ap else "logloss")
    else:
        params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
    params.update(cfg["params"])

    class TimeCallback(xgb.callback.TrainingCallback):
        stopped = False

        def after_iteration(self, model, epoch, evals_log):
            if time.monotonic() >= deadline:
                self.stopped = True
                return True
            return False

    timer = TimeCallback()
    dtrain = xgb.DMatrix(Xtr, ytr, weight=wtr, enable_categorical=True, nthread=cfg["n_jobs"])
    dvalid = xgb.DMatrix(Xva, yva, enable_categorical=True, nthread=cfg["n_jobs"])
    booster = xgb.train(
        params, dtrain, num_boost_round=cfg["num_boost_round"], evals=[(dvalid, "valid")],
        callbacks=[xgb.callback.EarlyStopping(cfg["early_stopping_rounds"]), timer],
        verbose_eval=False,
    )
    try:
        best = booster.best_iteration + 1
    except AttributeError:
        best = booster.num_boosted_rounds()
    if cfg.get("final_fit"):
        best = booster.num_boosted_rounds()
    dtest = xgb.DMatrix(Xte, enable_categorical=True, nthread=cfg["n_jobs"])
    pva = booster.predict(dvalid, iteration_range=(0, best))
    pte = booster.predict(dtest, iteration_range=(0, best))
    if task_type == "binary":
        pva, pte = np.column_stack([1 - pva, pva]), np.column_stack([1 - pte, pte])
    return pva, pte, best, timer.stopped, booster.num_boosted_rounds()


def _fit_catboost(Xtr, ytr, wtr, Xva, yva, Xte, task_type, metric, n_classes, cfg, deadline,
                  cat_cols=(), fit_times=None):
    from catboost import CatBoost, Pool

    params = {
        # one_hot_max_size: низкокардинальные категории в one-hot, CTR на них в разы медленнее
        "learning_rate": 0.08, "depth": 6, "l2_leaf_reg": 3.0, "one_hot_max_size": 10,
        "iterations": cfg["num_boost_round"], "early_stopping_rounds": cfg["early_stopping_rounds"],
        "thread_count": cfg["n_jobs"], "random_seed": cfg["seed"],
        "verbose": False, "allow_writing_files": False, "use_best_model": not cfg.get("final_fit", False),
    }
    if task_type == "regression":
        loss = cfg.get("mae_objective") or ("l1" if metric.name in _L1_METRICS else None)
        params["loss_function"] = {"l1": "MAE", "quantile": "Quantile:alpha=0.5",
                                   "huber": "Huber:delta=1.0"}.get(loss, "RMSE")
        params["eval_metric"] = "MAE" if metric.name in _L1_METRICS else "RMSE"
    elif task_type == "binary":
        params.update(loss_function="Logloss", class_names=[0, 1])
        monitor_ap = metric.name == "pr_auc" and cfg["es_metric"] == "auto" and np.unique(yva).size == 2
        params["eval_metric"] = "PRAUC" if monitor_ap else "Logloss"
    else:
        params.update(loss_function="MultiClass", class_names=list(range(n_classes)))
    params.update(cfg["params"])
    temporal = (cfg.get("split") or {}).get("type") == "time"
    params["has_time"] = temporal
    if temporal:
        from leak_audit import audit_log

        ordered = (fit_times is not None and len(fit_times) == len(Xtr)
                   and fit_times.is_monotonic_increasing and fit_times.notna().all())
        if not ordered and cfg["audit_required"]:
            audit_log("fail", "catboost_order", reason="fit rows must be sorted by valid event time")
        assert ordered, "CatBoost fit rows must be sorted by valid event time"
        ordered_ctr = cfg["catboost_ordered_ctr"] and fit_times.is_unique and not cfg["label_delay_unit"]
        if not ordered_ctr:
            # Tied event times and delayed labels cannot safely feed a row-order CTR.
            params["one_hot_max_size"] = max((Xtr[col].nunique() for col in cat_cols), default=0)
        if cfg["audit_required"]:
            audit_log("pass", "catboost_order", sample_sizes=[len(Xtr)],
                      rule="sorted event time", categorical_mode="ordered_ctr" if ordered_ctr else "one_hot")

    class TimeCallback:
        stopped = False

        last_round = 0

        def after_iteration(self, info):
            self.last_round = info.iteration
            if time.monotonic() >= deadline:
                self.stopped = True
                return False
            return True

    timer = TimeCallback()
    cats = [c for c in cat_cols if c in Xtr.columns]
    model = CatBoost(params)
    model.fit(Pool(Xtr, ytr, weight=wtr, cat_features=cats),
              eval_set=Pool(Xva, yva, cat_features=cats), callbacks=[timer])
    kind = "RawFormulaVal" if task_type == "regression" else "Probability"
    pva = model.predict(Pool(Xva, cat_features=cats), prediction_type=kind, thread_count=cfg["n_jobs"])
    pte = model.predict(Pool(Xte, cat_features=cats), prediction_type=kind, thread_count=cfg["n_jobs"])
    return np.asarray(pva), np.asarray(pte), int(model.get_best_iteration() or 0) + 1, timer.stopped, timer.last_round


def _sample_fit(y, limit, seed, classification=False):
    if len(y) <= limit:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(y), limit, replace=False)
    if classification:
        _, first = np.unique(y, return_index=True)
        sample = np.union1d(sample, first)
    return np.sort(sample)


def _monitor_score(y, prediction, metric, classification):
    if classification and (np.unique(y).size < prediction.shape[1] or not metric.needs_proba):
        return _logloss(y, prediction), False
    return _score_fold(y, prediction, metric), metric.greater_is_better


def _fit_hgb(Xtr, ytr, wtr, Xva, yva, Xte, task_type, metric, n_classes, cfg, deadline):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    classification = task_type in CLASSIFICATION
    ids = _sample_fit(ytr, 70_000, cfg["seed"], classification)
    Xtr, ytr = Xtr.iloc[ids].copy(), ytr[ids]
    wtr = wtr[ids] if wtr is not None else None
    Xva, Xte = Xva.copy(), Xte.copy()
    for name, values in Xtr.items():
        if isinstance(values.dtype, pd.CategoricalDtype):
            known = pd.Index(values.value_counts().index[:254].to_numpy())
            for frame in (Xtr, Xva, Xte):
                frame[name] = pd.Categorical(frame[name], categories=known)
        else:
            for frame in (Xtr, Xva, Xte):
                frame[name] = frame[name].replace([np.inf, -np.inf], np.nan)

    max_rounds = min(240, cfg["num_boost_round"])
    batch = max(1, min(16, max_rounds))
    params = cfg["params"]
    options = {"learning_rate": float(params.get("learning_rate", .08)),
               "l2_regularization": float(np.clip(params.get("l2_regularization", 3.), 1., 20.)),
               "max_leaf_nodes": int(np.clip(params.get("max_leaf_nodes", 31), 15, 63)),
               "random_state": cfg["seed"], "categorical_features": "from_dtype",
               "early_stopping": False, "warm_start": True}
    model = (HistGradientBoostingClassifier(**options) if classification else
             HistGradientBoostingRegressor(**options, loss="absolute_error" if metric.name in _L1_METRICS else "squared_error"))
    predict = model.predict_proba if classification else model.predict
    best = None
    # sklearn 1.5 owns a random validation split when early_stopping=True.
    # Use the supplied inner monitor to preserve chronology and groups.
    with threadpool_limits(limits=cfg["n_jobs"]):
        for iteration in range(batch, max_rounds + batch, batch):
            iteration = min(iteration, max_rounds)
            model.set_params(max_iter=iteration).fit(Xtr, ytr, sample_weight=wtr)
            pva = predict(Xva)
            score, greater = _monitor_score(yva, pva, metric, classification)
            if cfg.get("final_fit") or best is None or _is_better(score, best[0], greater):
                best = (score, iteration, pva, predict(Xte))
            stopped = time.monotonic() >= deadline
            if stopped or (not cfg.get("final_fit") and iteration - best[1] >= min(48, cfg["early_stopping_rounds"])):
                break
    return best[2], best[3], best[1], stopped, iteration


def _linear_matrices(frames, y, task_type, n_classes, clock):
    from scipy.sparse import csr_matrix, hstack
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    fit, monitor, test = frames
    cats = [c for c in fit if _is_categorical(fit[c])]
    low = [c for c in cats if fit[c].nunique() <= 32]
    numeric = [c for c in fit if c not in cats]
    dense = [[], [], []]
    for col in numeric:
        values = [pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                  for frame in frames]
        observed = values[0][np.isfinite(values[0])]
        lo, median, hi = np.quantile(observed, [.005, .5, .995]) if len(observed) else (0., 0., 0.)
        for parts, raw in zip(dense, values):
            missing = ~np.isfinite(raw)
            parts.extend([np.clip(np.where(missing, median, raw), lo, hi), missing])
    targets = _te_targets(y, y, task_type, n_classes)
    for col in cats:
        if col in low:
            continue
        keys = [frame[col].astype("string").fillna("__missing__").to_numpy(dtype=object) for frame in frames]
        if clock is not None:
            fit_times, available, mon_times, test_times = clock
            encoded = [_past_encoding(keys[0], available, targets, k, t, smoothing=10)
                       for k, t in zip(keys, (fit_times, mon_times, test_times))]
        else:
            frame = pd.DataFrame(targets).assign(key=keys[0])
            by_key = frame.groupby("key", sort=False)
            n = by_key["key"].transform("size").to_numpy(dtype=float) - 1
            sums = by_key[list(range(targets.shape[1]))].transform("sum").to_numpy() - targets
            prior = (targets.sum(axis=0) - targets) / max(1, len(targets) - 1)
            fit_encoding = np.column_stack([(sums + 10 * prior) / (n[:, None] + 10), np.log1p(n)])
            encoded = [fit_encoding]
            for key in keys[1:]:
                stats = _te_stats(keys[0], targets, key)
                stats[:, -1] = np.log1p(stats[:, -1])
                encoded.append(stats)
        for parts, matrix in zip(dense, encoded):
            parts.extend(np.nan_to_num(matrix, nan=0.).T)
    transformed = [np.column_stack(parts).astype("float32") if parts else np.empty((len(frame), 0))
                   for parts, frame in zip(dense, frames)]
    if transformed[0].shape[1]:
        scaler = StandardScaler().fit(transformed[0])
        transformed = [scaler.transform(matrix) for matrix in transformed]
    if low:
        arrays = [frame[low].astype("string").fillna("__missing__").to_numpy(dtype=object) for frame in frames]
        onehot = OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist", dtype=np.float32).fit(arrays[0])
        transformed = [hstack([csr_matrix(matrix), onehot.transform(array)], format="csr")
                       for matrix, array in zip(transformed, arrays)]
    return transformed


def _fit_linear(Xtr, ytr, wtr, Xva, yva, Xte, task_type, metric, n_classes, cfg, deadline, *, clock=None):
    from sklearn.linear_model import LogisticRegression, Ridge
    from threadpoolctl import threadpool_limits

    classification = task_type in CLASSIFICATION
    ids = _sample_fit(ytr, 45_000, cfg["seed"], classification)
    if clock is not None:
        clock = (clock[0].iloc[ids], clock[1].iloc[ids], *clock[2:])
    Xtr, Xva, Xte = _linear_matrices((Xtr.iloc[ids], Xva, Xte), ytr[ids], task_type, n_classes, clock)
    ytr, wtr = ytr[ids], wtr[ids] if wtr is not None else None
    grid = (.2, .05, 1., .01) if classification else (1., .1, 10., 100.)
    indices = (min(len(grid), cfg["num_boost_round"]) - 1,) if cfg.get("final_fit") else range(len(grid))
    best = None
    with threadpool_limits(limits=cfg["n_jobs"]):
        for index in indices:
            model = (LogisticRegression(C=grid[index], max_iter=120, random_state=cfg["seed"]) if classification else
                     Ridge(alpha=grid[index], solver="lsqr", tol=1e-4))
            model.fit(Xtr, ytr, sample_weight=wtr)
            predict = model.predict_proba if classification else model.predict
            pva = predict(Xva)
            score, greater = _monitor_score(yva, pva, metric, classification)
            if best is None or _is_better(score, best[0], greater):
                best = (score, index + 1, pva, model)
            if time.monotonic() >= deadline:
                break
        pte = best[3].predict_proba(Xte) if classification else best[3].predict(Xte)
    return best[2], pte, best[1], time.monotonic() >= deadline, index + 1


_BACKENDS = {"lightgbm": _fit_lightgbm, "xgboost": _fit_xgboost, "catboost": _fit_catboost,
             "hgb": _fit_hgb, "linear": _fit_linear}


# ---------------------------------------------------------------------------
# Постобработка: веса классов под метрику по меткам
# ---------------------------------------------------------------------------

_WEIGHT_GRID = np.exp(np.linspace(-3, 3, 41))


def fit_class_weights(proba: np.ndarray, y: np.ndarray, metric: Metric, n_passes: int = 3,
                      max_rows: int = 200_000) -> tuple[np.ndarray, float]:
    """Покоординатный поиск множителей классов: pred = argmax(proba * w).

    Для бинарной задачи это эквивалент подбора порога. На больших данных поиск идет
    по случайной подвыборке из max_rows строк, чтобы время не росло с размером.
    """
    if len(y) > max_rows:
        idx = np.random.default_rng(0).choice(len(y), max_rows, replace=False)
        proba, y = proba[idx], y[idx]
    n, k = proba.shape
    rows = np.arange(n)
    w = np.ones(k)
    best = metric.func(y, proba.argmax(1))
    for _ in range(n_passes):
        improved = False
        for c in range(k):
            # При изменении только w[c] конкурент каждой строки фиксирован, считаем его один раз
            others = proba * w
            others[:, c] = -np.inf
            rival = others.argmax(1)
            rival_score = others[rows, rival]
            pc = proba[:, c]
            for g in _WEIGHT_GRID:
                s = metric.func(y, np.where(pc * g > rival_score, c, rival))
                if _is_better(s, best, metric.greater_is_better):
                    best, w[c], improved = s, g, True
        if not improved:
            break
    return w, best


def _apply_weights(proba: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (proba * w).argmax(1)


def _cross_fit_class_weights(oof: np.ndarray, y_enc: np.ndarray, folds: list, metric: Metric,
                             score_raw: float, causal: bool = False) -> tuple[np.ndarray, list | None, dict]:
    """Честная оценка весов классов: для каждого фолда веса подбираются на остальных.

    folds - только выполненные фолды. Финальные веса подбираются на всех OOF.
    Если веса не улучшают скор, возвращаются единичные веса и None вместо скоров.
    """
    done_mask = np.zeros(len(y_enc), dtype=bool)
    for _, va_idx in folds:
        done_mask[va_idx] = True
    cross_scores = []
    earlier = np.zeros(len(y_enc), dtype=bool)
    for _, va_idx in folds:
        if causal:
            # Temporal folds: weights for a window come only from earlier validation windows.
            fit_mask = earlier.copy()
            earlier[va_idx] = True
        else:
            fit_mask = done_mask.copy()
            fit_mask[va_idx] = False
        if fit_mask.sum() < 20 or np.unique(y_enc[fit_mask]).size < 2:
            w = np.ones(oof.shape[1])
        else:
            w, _ = fit_class_weights(oof[fit_mask], y_enc[fit_mask], metric)
        cross_scores.append(metric.func(y_enc[va_idx], _apply_weights(oof[va_idx], w)))
    score_pp = float(np.mean(cross_scores))
    weights, _ = fit_class_weights(oof[done_mask], y_enc[done_mask], metric)
    accepted = _is_better(score_pp, score_raw, metric.greater_is_better)
    logger.info("Веса классов: %s %.5f -> %.5f (кросс-фиттинг), %s", metric.name,
                score_raw, score_pp, "применяю" if accepted else "не улучшает, отключаю")
    info = {"type": "class_weights", "applied": accepted, "score_after": score_pp,
            "weights_raw": weights}
    if not accepted:
        return np.ones(oof.shape[1]), None, info
    return weights, cross_scores, info


# ---------------------------------------------------------------------------
# Главная функция
# ---------------------------------------------------------------------------

def train_and_predict(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, task_type: str,
                      metric: str, config: dict | None = None,
                      time_budget: float | None = None, *, refit_rounds: int | None = None) -> dict:
    """Кросс-валидация, OOF и предсказание на test средним по моделям фолдов.

    Строки X и y сопоставляются по позиции. Порядок строк X_test сохраняется.
    """
    t_start = time.monotonic()
    if time_budget is not None and (not np.isfinite(time_budget) or time_budget <= 0):
        raise ValueError("Model time budget must be positive and finite")
    deadline = t_start + time_budget if time_budget is not None else float("inf")

    task_type = str(task_type).strip().lower()
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type должен быть одним из {TASK_TYPES}, получено {task_type!r}")
    if len(X) != len(y):
        raise ValueError(f"Размеры X ({len(X)}) и y ({len(y)}) не совпадают")
    if len(X_test) == 0:
        raise ValueError("X_test пустой")

    cfg = _resolve_config(config)
    if "split" not in (config or {}):
        from data_tools import detect_time_column
        clock = detect_time_column(X, X_test)
        if clock is not None:
            cfg["split"] = {"type": "time", "column": clock}
    cfg["model"] = _check_backend(cfg["model"])

    # Строки без таргета не участвуют в обучении, в OOF у них будет NaN
    y_series = pd.Series(np.asarray(y))
    labeled = y_series.notna().to_numpy()
    split = cfg["split"] or {}
    temporal = split.get("type") == "time"
    if split and (split.get("type") not in ("time", "group") or split.get("column") not in X):
        raise ValueError("Validation split requires an existing input column and type time or group")
    times = _time_values(X[split["column"]]) if temporal else None
    if temporal:
        labeled = labeled & times.notna().to_numpy()
    if not labeled.all():
        logger.warning("Пропуски в таргете: %d строк исключены из обучения", int((~labeled).sum()))
    if labeled.sum() < 10:
        raise ValueError("Слишком мало строк с таргетом для обучения")
    y_lab = y_series[labeled]

    # Кодирование таргета
    class_order = None
    if task_type == "regression":
        try:
            y_fit = pd.to_numeric(y_lab, errors="raise").to_numpy(dtype=float)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Регрессия, но таргет не числовой: {e}") from e
        n_classes = 0
    else:
        encoder = LabelEncoder()
        y_fit = encoder.fit_transform(y_lab.to_numpy())
        class_order = encoder.classes_
        n_classes = len(class_order)
        if n_classes < 2:
            raise ValueError("В таргете меньше двух классов")
        # При расхождении верим данным
        if task_type == "binary" and n_classes > 2:
            logger.warning("Задача объявлена binary, но классов %d, переключаюсь на multiclass", n_classes)
            task_type = "multiclass"
        elif task_type == "multiclass" and n_classes == 2:
            logger.warning("Задача объявлена multiclass, но классов 2, переключаюсь на binary")
            task_type = "binary"
        positive = cfg["positive_class"]
        if task_type == "binary" and positive is not None:
            if positive not in class_order:
                raise ValueError("positive_class is absent from training labels")
            if class_order[0] == positive:
                y_fit = 1 - y_fit
                class_order = class_order[::-1]

    metric_obj = get_metric(metric, task_type)
    if cfg["regularized_ap"]:
        if metric_obj.name != "pr_auc":
            raise ValueError("regularized_ap requires the PR-AUC metric")
        defaults = (REGULARIZED_PARAMS[cfg["model"]][0] if cfg["model"] in REGULARIZED_PARAMS else
                    {"l2_regularization": 8., "max_leaf_nodes": 15} if cfg["model"] == "hgb" else {})
        cfg["params"] = defaults | cfg["params"]

    # log1p таргета
    log_target = cfg["log_target"]
    if log_target is None:
        log_target = task_type == "regression" and metric_obj.name == "rmsle" and not cfg["sqrt_target"]
    if log_target and task_type != "regression":
        logger.warning("log_target имеет смысл только для регрессии, отключаю")
        log_target = False
    cfg["log_target"] = bool(log_target)
    sqrt_target = cfg["sqrt_target"]
    if sqrt_target and (task_type != "regression" or log_target):
        raise ValueError("sqrt_target requires regression and cannot be combined with log_target")
    # Signed log1p agrees with log1p for positive durations. Its domain is independent
    # of later validation targets and it has a well-defined inverse for negative values.
    y_train_scale = np.sign(y_fit) * np.log1p(np.abs(y_fit)) if log_target else y_fit
    if sqrt_target:
        y_train_scale = np.sign(y_fit) * np.sqrt(np.abs(y_fit))

    def original_scale(prediction):
        if log_target:
            return np.sign(prediction) * np.expm1(np.abs(prediction))
        if sqrt_target:
            return np.sign(prediction) * np.square(prediction)
        return prediction

    # Колонки-ключи для кодирования по таргету сами в модель не идут, только их кодировки
    te_cols = [c for c in (cfg["target_encoding"] or []) if c in X.columns and c in X_test.columns]
    features = [c for c in (cfg["features"] or list(X.columns)) if c not in te_cols]
    if not features or any(c not in X_test for c in features):
        raise ValueError("Training and prediction require the same nonempty feature list")
    Xp, Xtp = X[features].copy(deep=False), X_test[features].copy(deep=False)
    if temporal:
        clock = split["column"]
        if clock in features and not pd.api.types.is_numeric_dtype(X[clock]):
            Xp[clock] = times
            Xtp[clock] = _time_values(X_test[clock])
    cfg["features"] = list(Xp.columns)
    cfg["target_encoding"] = te_cols or None
    te_keys = {c: X[c].to_numpy()[labeled] for c in te_cols}
    te_keys_test = {c: X_test[c].to_numpy() for c in te_cols}
    groups = None
    if split.get("type") == "group":
        groups = pd.factorize(X[split["column"]].iloc[np.flatnonzero(labeled)], sort=True)[0]
    if not labeled.all():
        Xp = Xp.iloc[np.flatnonzero(labeled)]

    def training_weights(indices):
        weights = None
        if cfg["class_weight"] == "balanced" and task_type in CLASSIFICATION:
            local = y_fit[indices]
            counts = np.bincount(local, minlength=n_classes)
            weights = len(local) / (n_classes * counts[local])
        if cfg["recency_days"] and temporal and pd.api.types.is_datetime64_any_dtype(labeled_times):
            when = labeled_times.iloc[indices]
            age = (when.max() - when).dt.total_seconds().to_numpy()
            decay = np.exp(np.maximum(-80., -age / (86400 * cfg["recency_days"])))
            decay /= decay.mean()
            weights = decay if weights is None else weights * decay
        return weights

    if cfg["class_weight"] not in (None, "balanced"):
        logger.warning("class_weight=%r не поддерживается, игнорирую", cfg["class_weight"])

    labeled_times = times[labeled].reset_index(drop=True) if temporal else None
    available_at = None
    test_cutoff = None
    refit_idx = np.arange(len(y_fit))
    cutoff_details = []
    if cfg["label_delay_unit"]:
        if not temporal or task_type != "regression":
            raise ValueError("A duration label requires chronological regression")
        available_at = _label_available_at(labeled_times, y_fit, cfg["label_delay_unit"])
    elif temporal and cfg["audit_required"]:
        available_at = labeled_times
    if available_at is not None:
        test_times = _time_values(X_test[split["column"]])
        if test_times.isna().any():
            raise ValueError("Missing test event time prevents a label-availability cutoff")
        test_cutoff = test_times.min()
        refit_idx = np.flatnonzero(available_at < test_cutoff)
        if len(refit_idx) < 2:
            raise ValueError("Insufficient labels observed before the prediction period")
    if temporal:
        folds = _time_folds(labeled_times, y_fit, cfg["n_folds"], task_type, metric_obj.name)
        if available_at is not None:
            eligible = []
            for train, valid in folds:
                cutoff = labeled_times.iloc[valid].min()
                tr = train[(available_at.iloc[train] < min(test_cutoff, cutoff)).to_numpy()]
                va = valid[(available_at.iloc[valid] < test_cutoff).to_numpy()]
                if len(va) and len(tr) < 2:
                    raise ValueError("Insufficient observed labels before a validation window")
                if len(va):
                    eligible.append((tr, va))
                    cutoff_details.append({"cutoff": cutoff, "train_pending": len(train) - len(tr),
                                           "validation_pending_at_prediction": len(valid) - len(va)})
            if not eligible:
                raise ValueError("No evaluable validation window before the prediction period")
            folds = eligible
    else:
        folds = _make_folds(y_fit, task_type, cfg["n_folds"], cfg["fold_seed"], groups)
        if groups is not None and task_type in CLASSIFICATION:
            folds = [(tr, va) for tr, va in folds if np.unique(y_fit[tr]).size == n_classes and
                     (metric_obj.name not in ("roc_auc", "gini") or np.unique(y_fit[va]).size == n_classes)]
            if not folds:
                raise ValueError("No grouped validation window has sufficient class coverage")
    clip = task_type == "regression" and bool(cfg["audit_required"] or cfg["clip_target"])
    final_y = y_fit[refit_idx]
    filler, _ = target_filler(final_y, metric_obj.name, n_classes)
    cfg["n_folds"] = len(folds)
    fit_fn = _BACKENDS[cfg["model"]]
    extra = {}
    te_Y = _te_targets(y_train_scale, y_fit, task_type, n_classes) if te_cols or cfg["entity_history"] else None
    te_periods = None
    if te_cols and cfg["te_lag"] and groups is not None and pd.api.types.is_numeric_dtype(X[split['column']]):
        te_periods = (X[split["column"]].to_numpy()[labeled].astype(float),
                      X_test[split["column"]].to_numpy().astype(float))
    te_names = _te_columns(te_cols, te_Y.shape[1] + 1, te_periods is not None) if te_cols else []

    candidates = {"entity_history": [], "categorical_ids": []}
    general_entities = []
    datetime_clock = False
    ad_groups = {}
    probe_columns = []
    if temporal and clock in Xp:
        from features import ad_history_keys, temporal_entity_candidates
        first_fit, _, _ = _past_monitor(folds[0][0], labeled_times, y_fit, task_type, available_at)
        initial = Xp.iloc[first_fit]
        candidates = temporal_entity_candidates(initial, clock)
        datetime_clock = pd.api.types.is_datetime64_any_dtype(initial[clock])
        if datetime_clock:
            from features import event_entities
            general_entities = event_entities(initial, clock)
        if task_type == "binary" and metric_obj.name == "pr_auc" and pd.api.types.is_datetime64_any_dtype(initial[clock]):
            ad_groups = ad_history_keys(initial.columns)
        if cfg["profile_categories"] and metric_obj.name == "pr_auc" and task_type == "binary":
            for column, values in initial.items():
                if column == clock:
                    continue
                if (column in candidates["entity_history"] or _is_categorical(values) or
                        (pd.api.types.is_integer_dtype(values) and 2 <= values.nunique() <= 32)):
                    if len(probe_columns) < 12 and 2 <= values.nunique() <= min(50_000, len(initial) // 2):
                        probe_columns.append(column)
    for name, selected in candidates.items():
        if cfg[name] and not selected:
            raise ValueError(f"{name}: no eligible repeated IDs in the initial temporal fit prefix")
    if cfg["categorical_ids"] and cfg["cat_encoding"] != "native":
        raise ValueError("categorical_ids requires native category encoding")
    if cfg["ad_history"] and not ad_groups:
        raise ValueError("Advertising histories require time-ordered PR-AUC data and user and ad keys")
    if (cfg["event_activity"] or cfg["causal_history"]) and not datetime_clock:
        raise ValueError("Point-in-time histories require a datetime event clock")
    if cfg["causal_history"] and (not general_entities or task_type == "multiclass"):
        raise ValueError("This task has no eligible keys or scalar target for supervised histories")
    from leak_audit import AuditBudget, audit_log, sample_positions
    from features import activity_reference, audit_event_kernel, causal_target_history, event_activity, history_reference

    budget = AuditBudget()
    if cfg["event_calendar"]:
        from features import event_calendar
        from leak_audit import check_equal

        if not datetime_clock:
            raise ValueError("Event calendar requires a datetime event clock")
        event_features = [event_calendar(frame[clock]) for frame in (Xp, Xtp)]
        if set(Xp).intersection(event_features[0]):
            raise ValueError("colliding calendar feature names")
        if cfg["audit_required"]:
            def verify_event_calendar(counts, check_time):
                for frame, transformed, count in zip((Xp, Xtp), event_features, counts):
                    check_time()
                    ids = sample_positions(len(frame), limit=count)
                    check_equal(transformed.iloc[ids], event_calendar(frame[clock].iloc[ids]))
                return {"features": list(event_features[0]), "rule": "current event clock only"}

            budget.sampled("event_calendar", [len(Xp), len(Xtp)], verify_event_calendar)
        Xp, Xtp = (pd.concat([frame, values], axis=1) for frame, values in zip((Xp, Xtp), event_features))
    if cfg["event_activity"] or cfg["causal_history"]:
        train_sample = sample_positions(len(Xp))
        query = pd.concat([Xp.iloc[train_sample], Xtp.iloc[sample_positions(len(Xtp))]], ignore_index=True)
        key_columns = [clock, *general_entities]
        query = query[key_columns]
    if cfg["event_activity"]:
        source = pd.concat([X[key_columns], X_test[key_columns]], ignore_index=True)
        source[clock] = _time_values(source[clock])
        if cfg["audit_required"]:
            audit_event_kernel(lambda data, ask, _, __: event_activity(data, ask, clock, general_entities),
                               source, source[clock], query, clock, "event_activity", budget=budget,
                               train_rows=len(train_sample),
                               reference=lambda data, ask, _, __: activity_reference(data, ask, clock, general_entities))
        Xp = pd.concat([Xp, event_activity(source, Xp, clock, general_entities)], axis=1)
        Xtp = pd.concat([Xtp, event_activity(source, Xtp, clock, general_entities)], axis=1)

    def target_features(source, evaluation, observed, y):
        return causal_target_history(source, evaluation, clock, observed, y, general_entities,
                                     window=cfg["history_window"], smoothing=cfg["history_smoothing"],
                                     median=metric_obj.name in _L1_METRICS, since_positive=cfg["history_since_positive"])

    if cfg["causal_history"] and cfg["audit_required"]:
        first_fit, _, _ = _past_monitor(folds[0][0], labeled_times, y_fit, task_type, available_at)
        observed = (available_at if available_at is not None else labeled_times).iloc[first_fit]

        def reference(source, evaluation, known, labels, *, corrupt_future=False):
            return history_reference(source, evaluation, clock, known, labels, general_entities,
                                     window=cfg["history_window"], smoothing=cfg["history_smoothing"],
                                     median=metric_obj.name in _L1_METRICS, corrupt_future=corrupt_future,
                                     since_positive=cfg["history_since_positive"])

        audit_event_kernel(target_features, Xp.iloc[first_fit][key_columns], observed, query, clock,
                           "causal_history", labels=y_fit[first_fit], budget=budget, reference=reference,
                           train_rows=len(train_sample),
                           corrupted_reference=lambda *args: reference(*args, corrupt_future=True))
    if cfg["audit_required"]:
        if temporal and clock in Xp:
            audit_log("excluded", "event_clock", feature=clock, reason="absolute event time is not a model input")
        audit_log("pass", "model_input", features=[col for col in Xp if not temporal or col != clock],
                  rule="declared row values and audited transforms")
    category_probes = {c: [] for c in probe_columns}
    model_inputs = {}
    fold_diagnostics = []

    def fold_frames(tr_idx, va_idx, predict_idx=None):
        """Матрицы обучения, валидации и test фолда, с кодировками по таргету, если они заданы."""
        Xtr, Xva, Xte = Xp.iloc[tr_idx], Xp.iloc[va_idx], Xtp
        if temporal:
            parts = [Xva]
            if predict_idx is not None:
                parts.append(Xp.iloc[predict_idx])
            else:
                parts.append(Xte)
            evaluation = pd.concat(parts, ignore_index=True)
            if cfg["model"] == "linear":
                availability = available_at if available_at is not None else labeled_times
                test_times = (labeled_times.iloc[predict_idx] if predict_idx is not None else
                              _time_values(X_test[clock]))
                extra["clock"] = (labeled_times.iloc[tr_idx], availability.iloc[tr_idx],
                                  labeled_times.iloc[va_idx], test_times)
            history_cols = candidates["entity_history"] if cfg["entity_history"] else []
            if te_cols or history_cols:
                # Monitor, validation and test rows query the fit history but never enter it.
                eval_idx = va_idx if predict_idx is None else np.concatenate([va_idx, predict_idx])
                query_time = pd.concat([labeled_times.iloc[tr_idx], evaluation[clock]], ignore_index=True)
                observed = (available_at if available_at is not None else labeled_times).iloc[tr_idx]
                for col in [*te_cols, *history_cols]:
                    keys = te_keys[col] if col in te_keys else Xp[col].to_numpy()
                    test_keys = te_keys_test[col] if col in te_keys else Xtp[col].to_numpy()
                    parts = [keys[tr_idx], keys[eval_idx]]
                    if predict_idx is None:
                        parts.append(test_keys)
                    query_keys = np.concatenate(parts)
                    encoded = _past_encoding(keys[tr_idx], observed, te_Y[tr_idx], query_keys, query_time, smoothing=20)
                    names = _te_columns([col], te_Y.shape[1] + 1)
                    Xtr = _with_columns(Xtr, encoded[:len(tr_idx)], names)
                    evaluation = _with_columns(evaluation, encoded[len(tr_idx):], names)
            if cfg["entity_history"]:
                from features import add_fold_entity_history
                frequency_cols = [c for c in Xtr if _is_categorical(Xtr[c]) and c != clock]
                Xtr, evaluation = add_fold_entity_history(Xtr, evaluation, list(dict.fromkeys(history_cols + frequency_cols)), clock)
            if cfg["ad_history"]:
                from features import add_ad_history
                Xtr, evaluation = add_ad_history(Xtr, evaluation, y_fit[tr_idx], clock, ad_groups,
                                                  window=cfg["ad_history_window"], smoothing=cfg["ad_history_smoothing"])
            if cfg["causal_history"]:
                observed = (available_at if available_at is not None else labeled_times).iloc[tr_idx]
                target_frame = pd.concat([Xtr[[clock, *general_entities]], evaluation[[clock, *general_entities]]],
                                         ignore_index=True)
                derived = target_features(Xtr, target_frame, observed, y_fit[tr_idx])
                if predict_idx is None and metric_obj.name == "pr_auc" and cfg["history_since_positive"]:
                    from features import since_positive_drift
                    drift = since_positive_drift(Xte, derived.iloc[len(Xtr) + len(va_idx):], clock, general_entities)
                    if drift:
                        print("HISTORY_DRIFT " + json.dumps(drift), file=sys.stderr, flush=True)
                Xtr = pd.concat([Xtr, derived.iloc[:len(Xtr)].set_axis(Xtr.index)], axis=1)
                evaluation = pd.concat([evaluation, derived.iloc[len(Xtr):].set_axis(evaluation.index)], axis=1)
            if cfg["categorical_ids"]:
                Xtr = Xtr.copy()
                for col in candidates["categorical_ids"]:
                    Xtr[col] = Xtr[col].astype("category")
        else:
            Xte = Xp.iloc[predict_idx] if predict_idx is not None else Xte
            evaluation = pd.concat([Xva, Xte], ignore_index=True)
            if cfg["auto_features"]:
                from features import add_auto_features, important_numeric
                priority = important_numeric(Xtr, y_fit[tr_idx], task_type, seed=cfg["fold_seed"])
                raw_fit = Xtr
                Xtr, evaluation = add_auto_features(raw_fit, evaluation, priority, fit_on_train_only=True)
                if cfg["audit_required"]:
                    from leak_audit import AuditBudget, check_equal, sample_positions

                    def verify_fit_only(counts, check_time):
                        positions = sample_positions(len(raw_fit), limit=counts[0])
                        replayed, _ = add_auto_features(raw_fit, raw_fit.iloc[:0], priority, fit_on_train_only=True)
                        check_time()
                        check_equal(Xtr.iloc[positions], replayed.iloc[positions])
                        return {"rule": "fit-only statistics; validation and test removed during replay",
                                "features": list(Xtr.columns.difference(raw_fit.columns))}

                    AuditBudget().sampled("auto_features_fit_only", [len(raw_fit)], verify_fit_only)

        event_clock = clock if temporal else None
        if cfg["fold_preprocess"]:
            from features import preprocess_fold
            Xtr, evaluation = preprocess_fold(Xtr, evaluation, event_clock, audit=cfg["audit_required"])
        elif temporal and clock in Xtr:
            Xtr, evaluation = Xtr.drop(columns=clock), evaluation.drop(columns=clock)
        if not Xtr.shape[1]:
            Xtr, evaluation = Xtr.assign(__missing_count=0.), evaluation.assign(__missing_count=0.)
        Xtr, prepared, cats = _prepare_features(Xtr, evaluation, list(Xtr.columns),
                                                cfg["cat_encoding"], cfg["rare_min_freq"])
        if cfg["model"] == "catboost":
            extra["cat_cols"] = cats
            if temporal:
                extra["fit_times"] = labeled_times.iloc[tr_idx]
            Xtr, prepared = _to_catboost_frame(Xtr, cats), _to_catboost_frame(prepared, cats)
        Xva, Xte = prepared.iloc[:len(va_idx)], prepared.iloc[len(va_idx):]
        if te_cols and not temporal:
            enc_tr, enc_va, enc_te = _target_encode(te_keys, te_keys_test, te_Y, tr_idx, va_idx,
                                                    groups, cfg["fold_seed"], te_periods)
            Xtr, Xva = _with_columns(Xtr, enc_tr, te_names), _with_columns(Xva, enc_va, te_names)
            Xte = _with_columns(Xte, enc_te, te_names)
        return Xtr, Xva, Xte

    # Переобучение на всем train идет после фолдов, под него держим долю бюджета
    def fit_full(rounds, seed=None):
        rcfg = cfg | {"num_boost_round": rounds, "early_stopping_rounds": rounds + 1, "final_fit": True}
        if seed is not None:
            rcfg["seed"] = seed
        idx = refit_idx
        if temporal and cfg["model"] == "catboost":
            idx = idx[np.argsort(labeled_times.iloc[idx].to_numpy(), kind="stable")]
        monitor = np.random.default_rng(cfg["seed"]).choice(idx, min(len(idx), 2000), replace=False)
        Xall, Xmon, Xte = fold_frames(idx, monitor)
        _, preds, _, stopped, _ = fit_fn(
            Xall, y_train_scale[idx], training_weights(idx), Xmon, y_train_scale[monitor], Xte,
            task_type, metric_obj, n_classes, rcfg, deadline, **extra,
        )
        preds = original_scale(preds)
        return repair_numeric(preds, filler, probabilities=bool(n_classes), stage="refit"), stopped

    if refit_rounds is not None:
        predicted, stopped = fit_full(max(1, int(refit_rounds)))
        return {"test_predictions": predicted, "stopped": stopped, "model": cfg["model"],
                "seed": cfg["seed"], "fit_time": time.monotonic() - t_start}

    refit_slot = 2.0 if temporal else (1.25 if cfg["refit_full"] else 0.0)

    logger.info("Старт: %s, %s, метрика %s, модель %s, %d фолдов, %d строк, %d признаков (%d кат.)%s",
                task_type, "sqrt" if sqrt_target else "log1p" if log_target else "raw", metric_obj.name, cfg["model"],
                len(folds), len(y_fit), Xp.shape[1], sum(_is_categorical(Xp[c]) for c in Xp),
                f", кодирование по таргету {te_cols}" if te_cols else "")

    n = len(y_fit)
    oof = np.full((n, n_classes), np.nan) if n_classes else np.full(n, np.nan)
    test_sum = np.zeros((len(Xtp), n_classes)) if n_classes else np.zeros(len(Xtp))
    fold_scores_raw, fold_scores, fold_times, best_iters, done_folds = [], [], [], [], []
    fold_baselines = []
    time_stopped_any = False
    monitor_windows = []

    inner_monitor = bool(cfg["audit_required"] or cfg["model"] in ("linear", "hgb"))
    for i, (tr_idx, va_idx) in enumerate(folds):
        now = time.monotonic()
        if now >= deadline:
            logger.warning("Бюджет времени исчерпан, выполнено %d из %d фолдов", i, len(folds))
            break
        # Равная доля оставшегося бюджета на фолд, 10%% в запасе на постобработку
        fold_deadline = now + 0.9 * (deadline - now) / (len(folds) - i + refit_slot)
        try:
            fit_idx, monitor_idx, fold_config = tr_idx, va_idx, cfg
            monitor_deadline = fold_deadline
            if temporal:
                fit_idx, monitor_idx, mode = _past_monitor(tr_idx, labeled_times, y_fit, task_type, available_at)
                monitor_windows.append({
                    "mode": mode, "fit_rows": len(fit_idx), "monitor_rows": len(monitor_idx),
                    "fit_max": str(labeled_times.iloc[fit_idx].max()),
                    "monitor_min": str(labeled_times.iloc[monitor_idx].min()),
                    "monitor_max": str(labeled_times.iloc[monitor_idx].max()),
                })
                if mode == "training_monitor":
                    rounds = min(64, int(cfg["num_boost_round"]))
                    fold_config = cfg | {"num_boost_round": rounds, "early_stopping_rounds": rounds + 1}
            elif inner_monitor:
                fit_idx, monitor_idx = _iid_monitor(tr_idx, y_fit, task_type, cfg["fold_seed"], groups)
                if fit_idx is tr_idx:
                    rounds = min(64, int(cfg["num_boost_round"]))
                    fold_config = cfg | {"num_boost_round": rounds, "early_stopping_rounds": rounds + 1}
                else:
                    monitor_deadline = now + .65 * (fold_deadline - now)
            if temporal and cfg["model"] == "catboost":
                fit_idx = fit_idx[np.argsort(labeled_times.iloc[fit_idx].to_numpy(), kind="stable")]
            if not temporal and inner_monitor:
                Xtr, queries, Xpred = fold_frames(fit_idx, np.concatenate([monitor_idx, va_idx]))
                Xmon = queries.iloc[:len(monitor_idx)]
                Xpred = pd.concat([queries.iloc[len(monitor_idx):], Xpred], ignore_index=True)
            else:
                Xtr, Xmon, Xpred = fold_frames(fit_idx, monitor_idx, va_idx if temporal else None)
            if not model_inputs:
                model_inputs = {c: {"input_dtype": str(Xp[c].dtype) if c in Xp else "derived",
                                    "model_dtype": str(Xtr[c].dtype),
                                    "cardinality_in_fit": int(Xtr[c].nunique())} for c in Xtr}
            fold_weight = training_weights(fit_idx)
            pva, pte, best_iter, stopped, last_iter = fit_fn(
                Xtr, y_train_scale[fit_idx], fold_weight, Xmon, y_train_scale[monitor_idx], Xpred,
                task_type, metric_obj, n_classes, fold_config, monitor_deadline, **extra,
            )
            if temporal:
                pva = pte
            elif inner_monitor:
                if fit_idx is not tr_idx and time.monotonic() < fold_deadline:
                    Xall, queries, Xfuture = fold_frames(tr_idx, np.concatenate([monitor_idx, va_idx]))
                    Xmonitor = queries.iloc[:len(monitor_idx)]
                    Xfuture = pd.concat([queries.iloc[len(monitor_idx):], Xfuture], ignore_index=True)
                    refit_cfg = cfg | {"num_boost_round": best_iter, "early_stopping_rounds": best_iter + 1,
                                       "final_fit": True}
                    try:
                        _, refit_predictions, _, refit_stopped, _ = fit_fn(
                            Xall, y_train_scale[tr_idx], training_weights(tr_idx), Xmonitor, y_train_scale[monitor_idx],
                            Xfuture, task_type, metric_obj, n_classes, refit_cfg, fold_deadline, **extra,
                        )
                    except LeakAuditError:
                        raise
                    except (RuntimeError, ValueError, TimeoutError):
                        logger.exception("Outer fit refit failed; retaining the inner-fit predictions")
                    else:
                        if not refit_stopped:
                            pte = refit_predictions
                pva, pte = pte[:len(va_idx)], pte[len(va_idx):]
        except Exception as e:
            raise RuntimeError(f"Ошибка обучения {cfg['model']} на фолде {i + 1}: "
                               f"{type(e).__name__}: {e}") from e
        pva, pte = original_scale(pva), original_scale(pte)
        if not np.isfinite(pva).all():
            raise ValueError("Model returned nonfinite predictions")
        local_filler, _ = target_filler(y_fit[tr_idx], metric_obj.name, n_classes)
        if not temporal:
            pte = repair_numeric(pte, local_filler, probabilities=bool(n_classes), stage=f"fold_{i + 1}_test")
        prediction = pva[:, 1] if task_type == "binary" else pva
        fold_diagnostics.append({"fold": i, "best_iteration": int(best_iter), "last_iteration": int(last_iter),
                                 "stopped_for_time": bool(stopped), "prediction_std": float(prediction.std())})
        if probe_columns:
            prior = float(y_fit[fit_idx].mean())
            for col in probe_columns:
                entries = pd.DataFrame({"key": Xp[col].iloc[fit_idx].to_numpy(), "y": y_fit[fit_idx]})
                stats = entries.groupby("key", observed=True)["y"].agg(["sum", "count"])
                rates = (stats["sum"] + 20 * prior) / (stats["count"] + 20)
                held = Xp[col].iloc[va_idx]
                values = held.map(rates).astype(float)
                score = average_precision_score(y_fit[va_idx], values.fillna(prior))
                # Missing keys form a separate bucket in the total-variation distance.
                fit_missing, validation_missing = entries["key"].isna().mean(), held.isna().mean()
                fit_share = stats["count"] / len(fit_idx)
                held_share = held.value_counts(dropna=True) / len(va_idx)
                tv = (fit_share.sub(held_share, fill_value=0.).abs().sum() + abs(fit_missing - validation_missing)) / 2
                category_probes[col].append({
                    "fold": i, "ap": float(score), "baseline": float(y_fit[va_idx].mean()),
                    "known_rows": int(values.notna().sum()), "validation_rows": len(va_idx),
                    "unseen_nonmissing_share": float((held.notna() & values.isna()).mean()),
                    "fit_missing_share": float(fit_missing), "validation_missing_share": float(validation_missing),
                    "frequency_total_variation": float(tv),
                })
        fold_scores_raw.append(_score_fold(y_fit[va_idx], pva, metric_obj))
        if clip:
            # Диапазон только по train фолда, чтобы скор оставался честным
            fold_scores.append(_score_fold(
                y_fit[va_idx], np.clip(pva, y_fit[tr_idx].min(), y_fit[tr_idx].max()), metric_obj))
        else:
            fold_scores.append(fold_scores_raw[-1])
        if task_type == "regression":
            constant = local_filler
            guess = np.full(len(va_idx), constant)
        else:
            constant = local_filler[1] if n_classes == 2 else local_filler
            guess = np.broadcast_to(local_filler, (len(va_idx), n_classes))
        baseline = _score_fold(y_fit[va_idx], guess, metric_obj)
        fold_baselines.append({"fold": i + 1, "constant": constant, "score": baseline,
                               "train_rows": len(tr_idx), "validation_rows": len(va_idx)})
        oof[va_idx] = pva
        if not temporal:
            test_sum += pte
        time_stopped_any |= stopped
        done_folds.append(i)
        best_iters.append(int(best_iter))
        fold_times.append(time.monotonic() - now)

        logger.info("Фолд %d/%d: %s=%.5f, итераций %d, %.1f с%s", i + 1, len(folds), metric_obj.name,
                    fold_scores[-1], best_iter, fold_times[-1],
                    " (урезано по времени)" if stopped else "")

    if time_stopped_any:
        logger.warning("Часть фолдов остановлена по бюджету времени, раунды урезаны")
    if not done_folds:
        raise TimeoutError("Training budget expired before the first fold")
    test_pred = test_sum / len(done_folds)

    # Модель на всем train: данных на 1/n_folds больше, чем у моделей фолдов. Скор CV она
    # не меняет, поэтому в test идет пополам со средним фолдов, а не вместо него
    refit_info = None
    if temporal or (cfg["refit_full"] and len(done_folds) == len(folds) and not time_stopped_any):
        left = deadline - time.monotonic()
        if temporal or left > refit_slot * float(np.mean(fold_times)):
            t_refit = time.monotonic()
            rounds = max(1, round(np.mean(best_iters) * 1.1)) if temporal else max(_MIN_ROUNDS, int(np.mean(best_iters) * _REFIT_ROUNDS))
            # Ранней остановки нет: число раундов известно из фолдов. Валидация нужна бэкендам
            # формально, берем небольшой кусок train
            if cfg["model"] == "linear":
                rounds = max(1, int(round(np.median(best_iters))))
            try:
                pte, stopped = fit_full(rounds)
                took = time.monotonic() - t_refit
                if temporal and not stopped and cfg["model"] != "linear" and took < 120:
                    # The test forecast comes from this single refit: average extra seeds while
                    # they are cheap (validation scores are unchanged, test variance drops).
                    extra_preds = []
                    for k in (1, 2):
                        if deadline - time.monotonic() < 3 * took + 5:
                            break
                        more, more_stopped = fit_full(rounds, seed=cfg["seed"] + 1000 * k)
                        if more_stopped:
                            break
                        extra_preds.append(more)
                    if extra_preds:
                        pte = np.mean([pte, *extra_preds], axis=0)
                if temporal:
                    test_pred = pte
                elif not stopped:
                    test_pred = 0.5 * test_pred + 0.5 * pte
                refit_info = {"rounds": rounds, "applied": temporal or not stopped,
                              "time": time.monotonic() - t_refit}
                logger.info("Модель на всем train: %d раундов, %.1f с%s", rounds, refit_info["time"],
                            "" if not stopped else ", остановлена по времени, не используется")
            except LeakAuditError:
                raise
            except Exception as e:  # noqa: BLE001 - без нее остается среднее фолдов
                logger.exception("Full-history refit failed")
                if temporal:
                    raise
        else:
            logger.info("Модель на всем train пропущена: осталось %.0f с", left)
    t_post = time.monotonic()
    score_raw = float(np.nanmean(fold_scores_raw))
    postprocess_info = None
    weights = np.ones(n_classes) if n_classes else None

    # Клиппинг регрессии оставляем, только если он улучшает скор по фолдам
    if clip:
        score_clip = float(np.nanmean(fold_scores))
        # Temporal windows apply the configured rule without selecting it on future outcomes.
        clip = cfg["audit_required"] or temporal or _is_better(score_clip, score_raw, metric_obj.greater_is_better)
        logger.info("Клиппинг в диапазон таргета: %s %.5f -> %.5f, %s", metric_obj.name, score_raw,
                    score_clip, "применяю" if clip else "не улучшает, отключаю")
        if clip:
            for i in done_folds:
                tr_idx, va_idx = folds[i]
                oof[va_idx] = np.clip(oof[va_idx], y_fit[tr_idx].min(), y_fit[tr_idx].max())
        else:
            fold_scores = list(fold_scores_raw)
        postprocess_info = {"type": "clip", "applied": clip, "score_after": score_clip,
                            "range": [float(y_fit.min()), float(y_fit.max())]}

    # Постобработка для метрик по меткам: веса классов, честная оценка через кросс-фиттинг
    if (task_type in CLASSIFICATION and not metric_obj.needs_proba and cfg["postprocess"]
            and len(done_folds) >= 2):
        weights, cross_scores, postprocess_info = _cross_fit_class_weights(
            oof, y_fit, [folds[i] for i in done_folds], metric_obj, score_raw,
            causal=bool(temporal or cfg["audit_required"]))
        postprocess_info["weights"] = dict(zip(
            class_order.tolist(), postprocess_info.pop("weights_raw").round(4).tolist()))
        if cross_scores is not None:
            fold_scores = cross_scores

    # Финальные предсказания
    if task_type == "regression":
        predictions = _finalize_regression(test_pred, final_y, clip, metric_obj.name)
        if temporal and metric_obj.name in _L1_METRICS and cfg["mae_shift"] and len(done_folds) == len(folds):
            adjusted, shifted_scores, shifts = causal_mae_shift(oof, y_fit, folds, labeled_times, available_at,
                                                               test_cutoff, clip=clip)
            fold_info = {"greater_is_better": False, "config": {"fold_baselines": fold_baselines}}
            if _quality_pair(fold_info | {"fold_scores": fold_scores}, fold_info | {"fold_scores": shifted_scores}):
                oof, fold_scores = adjusted, shifted_scores
                predictions = _finalize_regression(predictions + shifts[-1], final_y, clip, metric_obj.name)
                postprocess_info = {"type": "causal_mae_shift", "shifts": shifts}
        probabilities, class_order = None, None
    else:
        probabilities = test_pred
        probabilities = repair_numeric(test_pred, filler, probabilities=True, stage="classification")
        predictions = class_order[_apply_weights(probabilities, weights)]
        class_order = class_order.tolist()

    # OOF в разрезе исходных строк X
    if labeled.all():
        oof_full = oof
    else:
        oof_full = np.full((len(X),) + oof.shape[1:], np.nan)
        oof_full[labeled] = oof

    meta_known_from = None
    if temporal:
        windows = []
        for i in done_folds:
            train_idx, valid_idx = folds[i]
            latest = labeled_times.iloc[train_idx].max()
            earliest = labeled_times.iloc[valid_idx].min()
            if not latest < earliest:
                raise ValueError("Training time overlaps its validation window")
            windows.append({"train_rows": len(train_idx), "validation_rows": len(valid_idx),
                            "train_max": str(latest), "validation_min": str(earliest)})
            if available_at is not None:
                details = cutoff_details[i]
                cutoff = details["cutoff"]
                windows[-1].update(validation_cutoff=cutoff.isoformat() if isinstance(cutoff, pd.Timestamp) else str(cutoff),
                                   train_pending=details["train_pending"],
                                   validation_pending_at_prediction=details["validation_pending_at_prediction"])
        if available_at is not None:
            cfg["prediction_cutoff"] = test_cutoff.isoformat() if isinstance(test_cutoff, pd.Timestamp) else str(test_cutoff)
            cfg["observed_before_prediction"] = len(refit_idx)
            cutoffs = pd.Index([d["cutoff"] for d in cutoff_details])
            meta_known_from = np.full(len(labeled), len(cutoffs), dtype=np.int32)
            meta_known_from[labeled] = cutoffs.searchsorted(available_at, side="right")
        cfg["fold_windows"] = windows
        cfg["early_stopping_windows"] = monitor_windows
    fit_time = time.monotonic() - t_start
    score = float(np.nanmean(fold_scores))
    score_std = float(np.nanstd(fold_scores))
    cfg.update(task_type=task_type, metric=metric_obj.name, n_folds_done=len(done_folds),
               time_budget=time_budget, fold_baselines=fold_baselines)
    logger.info("Итог: %s=%.5f +- %.5f (до постобработки %.5f), %.1f с",
                metric_obj.name, score, score_std, score_raw, fit_time)

    first_targets = y_fit[folds[0][0]]
    sqrt_candidate = (task_type == "regression" and len(first_targets) >= 3
                      and first_targets.min() >= 0 and pd.Series(first_targets).skew() > 1)
    return {
        "score": score,
        "score_std": score_std,
        "score_raw": score_raw,
        "predictions": predictions,
        "probabilities": probabilities,
        "class_order": class_order,
        "repair_filler": filler,
        "oof": oof_full,
        "fit_time": fit_time,
        "config": cfg,
        # Дополнительно для журнала экспериментов
        "postprocess_time": time.monotonic() - t_post,
        "fold_ids": _fold_ids(folds, done_folds, labeled),
        "meta_known_from": meta_known_from,
        "fold_scores": [float(s) for s in fold_scores],
        "fold_scores_raw": [float(s) for s in fold_scores_raw],
        "fold_times": fold_times,
        "best_iterations": best_iters,
        "fold_target_bounds": ([(float(y_fit[folds[i][0]].min()), float(y_fit[folds[i][0]].max()))
                                for i in done_folds] if task_type == "regression" else None),
        "target_bounds": ((float(y_fit[refit_idx].min()), float(y_fit[refit_idx].max()))
                          if task_type == "regression" else None),
        "fold_integer_target": ([bool(np.equal(y_fit[folds[i][0]], np.round(y_fit[folds[i][0]])).all())
                                 for i in done_folds] if task_type == "regression" else None),
        "integer_target": (bool(np.equal(y_fit[refit_idx], np.round(y_fit[refit_idx])).all())
                           if task_type == "regression" else None),
        "feature_candidates": candidates | {"ad_history": bool(ad_groups), "event_activity": datetime_clock,
                                            "causal_history": bool(general_entities) and task_type != "multiclass",
                                            "event_calendar": datetime_clock, "sqrt_target": bool(sqrt_candidate)},
        "model_inputs": model_inputs,
        "fold_diagnostics": fold_diagnostics,
        "category_probes": ({"smoothing_rows": 20, "source": "labels in model-fit prefix before monitor",
                             "availability_assumption": "fit-prefix labels are observed at the prediction cutoff",
                             "columns": category_probes} if probe_columns else None),
        "greater_is_better": metric_obj.greater_is_better,
        "postprocess": postprocess_info,
        "refit": refit_info,
    }


def causal_mae_shift(oof, y, folds, times, available, test_cutoff, *, clip=False):
    """Fit each shift to residuals from previously observable validation labels."""
    ready = available if available is not None else times
    adjusted = oof.copy()
    scores, shifts, seen = [], [], []
    for fit, val in folds:
        eligible = np.asarray(seen, dtype=int)
        eligible = eligible[ready.iloc[eligible].lt(times.iloc[val].min()).to_numpy()]
        shift = float(np.median(y[eligible] - oof[eligible])) if len(eligible) else 0.
        adjusted[val] += shift
        if clip:
            adjusted[val] = np.clip(adjusted[val], y[fit].min(), y[fit].max())
        shifts.append(shift)
        scores.append(float(np.abs(y[val] - adjusted[val]).mean()))
        seen.extend(val.tolist())
    eligible = np.asarray(seen, dtype=int)
    if test_cutoff is not None:
        eligible = eligible[ready.iloc[eligible].lt(test_cutoff).to_numpy()]
    shifts.append(float(np.median(y[eligible] - oof[eligible])) if len(eligible) else 0.)
    return adjusted, scores, shifts


def _fold_ids(folds: list, done_folds: list, labeled: np.ndarray) -> np.ndarray:
    """Номер фолда валидации для каждой строки X, -1 для строк без таргета и невыполненных фолдов."""
    ids_lab = np.full(int(labeled.sum()), -1, dtype=np.int16)
    for i in done_folds:
        ids_lab[folds[i][1]] = i
    ids = np.full(len(labeled), -1, dtype=np.int16)
    ids[labeled] = ids_lab
    return ids


def _finalize_regression(pred: np.ndarray, y_fit: np.ndarray, clip: bool, metric="rmse") -> np.ndarray:
    filler, _ = target_filler(y_fit, metric)
    pred = repair_numeric(pred, filler, stage="regression")
    if clip:
        pred = np.clip(pred, y_fit.min(), y_fit.max())
    return pred


def _score_fold(y_true: np.ndarray, pred: np.ndarray, metric: Metric) -> float:
    if pred.ndim == 2 and not metric.needs_proba:
        pred = pred.argmax(1)
    try:
        return metric.func(y_true, pred)
    except ValueError as e:
        # Например, roc_auc на фолде без одного из классов
        logger.warning("Метрика %s не посчиталась на фолде: %s", metric.name, e)
        return float("nan")


# ---------------------------------------------------------------------------
# Бленд результатов
# ---------------------------------------------------------------------------

@dataclass
class _BlendData:
    task_type: str
    metric: Metric
    labeled: np.ndarray           # маска строк y с таргетом
    y_enc: np.ndarray             # таргет по размеченным строкам, классы как индексы class_order
    class_order: list | None
    oofs: np.ndarray              # (моделей, строк[, классов])
    tests: np.ndarray             # (моделей, строк test[, классов])
    folds: list                   # только фолды с полными OOF у всех моделей
    cfg0: dict
    meta_known_from: np.ndarray | None


def _prepare_blend(results: list[dict], y: pd.Series, metric: str) -> _BlendData:
    if not results:
        raise ValueError("Пустой список результатов для бленда")
    task_types = {r["config"]["task_type"] for r in results}
    if len(task_types) != 1:
        raise ValueError(f"Нельзя блендить разные типы задач: {task_types}")
    task_type = task_types.pop()
    metric_obj = get_metric(metric, task_type)

    y_series = pd.Series(np.asarray(y))
    labeled = y_series.notna().to_numpy()
    y_lab = y_series[labeled]
    class_order = results[0]["class_order"]
    if task_type == "regression":
        y_enc = pd.to_numeric(y_lab).to_numpy(dtype=float)
        test_key = "predictions"
    else:
        if any(r["class_order"] != class_order for r in results):
            raise ValueError("У результатов разный порядок классов, бленд невозможен")
        y_enc = y_lab.map({c: i for i, c in enumerate(class_order)})
        if y_enc.isna().any():
            raise ValueError("В y есть классы, которых нет в class_order")
        y_enc = y_enc.to_numpy(dtype=int)
        test_key = "probabilities"

    oofs = np.stack([np.asarray(r["oof"], dtype=float)[labeled] for r in results])
    tests = np.stack([np.asarray(r[test_key], dtype=float) for r in results])
    if oofs.shape[1] != len(y_enc):
        raise ValueError("Длина OOF не совпадает с длиной y")

    cfg0 = results[0]["config"] | {
        "repair_filler": results[0].get("repair_filler", results[0]["config"].get("repair_filler"))}
    if any((r["config"].get("split") or {}) != (cfg0.get("split") or {}) for r in results):
        raise ValueError("Cannot blend results with different split strategies")
    meta_known_from = results[0].get("meta_known_from")
    if any(not np.array_equal(r.get("meta_known_from"), meta_known_from) for r in results):
        raise ValueError("Cannot blend results with different label availability")
    if "fold_ids" in results[0]:
        fold_ids = np.asarray(results[0]["fold_ids"])
        if any("fold_ids" not in r or not np.array_equal(r["fold_ids"], fold_ids) for r in results):
            raise ValueError("Cannot blend results with different validation rows")
        fid = fold_ids[labeled]
        temporal = (cfg0.get("split") or {}).get("type") == "time"
        folds = []
        for k in np.unique(fid[fid >= 0]):
            fit = (fid >= 0) & ((fid < k) if temporal else (fid != k))
            if meta_known_from is not None:
                fit &= meta_known_from[labeled] <= k
            folds.append((np.flatnonzero(fit), np.flatnonzero(fid == k)))
    else:
        if cfg0.get("split") or any("fold_ids" in r for r in results):
            raise ValueError("Missing validation fold IDs")
        folds = _make_folds(y_enc, task_type, cfg0["n_folds"], cfg0.get("fold_seed", cfg0["seed"]))
    finite = np.isfinite(oofs).reshape(len(results), len(y_enc), -1).all(axis=(0, 2))
    if not folds or any(not finite[va].all() for _, va in folds):
        raise ValueError("Missing predictions on validation rows")
    return _BlendData(task_type, metric_obj, labeled, y_enc, class_order, oofs, tests, folds, cfg0, meta_known_from)


def _finish_blend(data: _BlendData, oof: np.ndarray, test_pred: np.ndarray, config: dict,
                  t_start: float, members_fit_time: float, *, preprocessed=False) -> dict:
    """Скор по фолдам, постобработка и итоговый словарь в формате train_and_predict."""
    metric_obj, y_enc, folds = data.metric, data.y_enc, data.folds
    oof = oof.copy()
    fold_scores_raw = [_score_fold(y_enc[va], oof[va], metric_obj) for _, va in folds]
    score_raw = float(np.nanmean(fold_scores_raw))
    fold_scores = fold_scores_raw
    postprocess_info = None

    temporal = (data.cfg0.get("split") or {}).get("type") == "time"
    if preprocessed:
        probabilities = None if data.task_type == "regression" else test_pred
        predictions = (test_pred if probabilities is None else
                       np.asarray(data.class_order, dtype=object)[test_pred.argmax(axis=1)])
    elif data.task_type == "regression" and temporal:
        predictions = repair_numeric(test_pred, data.cfg0.get("repair_filler"), stage="regression_blend")
        probabilities = None
    elif data.task_type == "regression":
        # Клиппинг по диапазону train фолда, оставляем только при улучшении
        clipped = [np.clip(oof[va], y_enc[tr].min(), y_enc[tr].max()) for tr, va in folds]
        clip_scores = [_score_fold(y_enc[va], p, metric_obj) for (_, va), p in zip(folds, clipped)]
        clip = _is_better(float(np.nanmean(clip_scores)), score_raw, metric_obj.greater_is_better)
        if clip:
            fold_scores = clip_scores
            for (_, va), p in zip(folds, clipped):
                oof[va] = p
        postprocess_info = {"type": "clip", "applied": clip,
                            "score_after": float(np.nanmean(clip_scores))}
        predictions = _finalize_regression(test_pred, y_enc, clip, metric_obj.name)
        probabilities = None
    else:
        cls_w = np.ones(len(data.class_order))
        if not temporal and not metric_obj.needs_proba and len(folds) >= 2:
            cls_w, cross_scores, postprocess_info = _cross_fit_class_weights(
                oof, y_enc, folds, metric_obj, score_raw)
            postprocess_info["weights"] = dict(zip(
                data.class_order, postprocess_info.pop("weights_raw").round(4).tolist()))
            if cross_scores is not None:
                fold_scores = cross_scores
        probabilities = test_pred
        predictions = np.asarray(data.class_order, dtype=object)[_apply_weights(test_pred, cls_w)]

    if data.labeled.all():
        oof_full = oof
    else:
        oof_full = np.full((len(data.labeled),) + oof.shape[1:], np.nan)
        oof_full[data.labeled] = oof

    cfg0 = data.cfg0
    config = config | {"task_type": data.task_type, "metric": metric_obj.name, "split": cfg0.get("split"),
                       "n_folds": cfg0["n_folds"], "n_folds_done": len(folds), "seed": cfg0["seed"],
                       "fold_seed": cfg0.get("fold_seed", cfg0["seed"])}
    if temporal and cfg0.get("fold_windows"):
        config["fold_windows"] = cfg0["fold_windows"]
        for key in ("early_stopping_windows", "label_delay_unit", "prediction_cutoff", "observed_before_prediction"):
            config[key] = cfg0.get(key)
    score, score_std = float(np.nanmean(fold_scores)), float(np.nanstd(fold_scores))
    config["fold_baselines"] = data.cfg0.get("fold_baselines", [])
    return {
        "score": score,
        "score_std": score_std,
        "score_raw": score_raw,
        "predictions": predictions,
        "probabilities": probabilities,
        "class_order": data.class_order,
        "repair_filler": cfg0.get("repair_filler"),
        "oof": oof_full,
        "fit_time": time.monotonic() - t_start,
        "config": config,
        "fold_scores": [float(s) for s in fold_scores],
        "fold_scores_raw": [float(s) for s in fold_scores_raw],
        "greater_is_better": metric_obj.greater_is_better,
        "postprocess": postprocess_info,
        "members_fit_time": members_fit_time,
        "fold_ids": _fold_ids(folds, list(range(len(folds))), data.labeled),
        "meta_known_from": data.meta_known_from,
    }


def blend_results(results: list[dict], y: pd.Series, metric: str,
                  weights: list[float] | None = None) -> dict:
    """Бленд с заданными весами (по умолчанию равными) OOF и test нескольких результатов.

    Для классификации усредняются вероятности и заново подбираются веса классов
    через кросс-фиттинг. Скор считается по фолдам первого результата.
    """
    t_start = time.monotonic()
    data = _prepare_blend(results, y, metric)
    w = np.ones(len(results)) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != len(results) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Веса бленда должны быть неотрицательны и совпадать по длине с results")
    w = w / w.sum()
    res = _finish_blend(data, np.tensordot(w, data.oofs, axes=1), np.tensordot(w, data.tests, axes=1),
                        {"blend_of": [r["config"] for r in results], "blend_weights": w.tolist()},
                        t_start, float(sum(r["fit_time"] for r in results)))
    logger.info("Бленд %d результатов: %s=%.5f +- %.5f (до постобработки %.5f)", len(results),
                res["config"]["metric"], res["score"], res["score_std"], res["score_raw"])
    return res


def _blend_objective(data: _BlendData) -> Metric:
    # Метрика по меткам кусочно-постоянна, для весов бленда берем гладкий logloss
    if data.task_type in CLASSIFICATION and not data.metric.needs_proba:
        return METRICS["logloss"]
    return data.metric


def _greedy_blend_weights(oofs: np.ndarray, y: np.ndarray, objective: Metric,
                          n_iter: int = 50, patience: int = 10, *, decode=None, deadline=float("inf")) -> np.ndarray:
    """Жадный отбор моделей с повторениями (Caruana): веса неотрицательны, сумма 1."""
    counts = np.zeros(len(oofs))
    total = np.zeros_like(oofs[0])
    best_score, best_counts, stale = None, None, 0
    for it in range(1, n_iter + 1):
        if it > 1 and time.monotonic() >= deadline:
            break
        step_score, step_model = None, 0
        for m in range(len(oofs)):
            pred = (total + oofs[m]) / it
            s = _score_fold(y, decode(pred) if decode else pred, objective)
            if step_score is None or _is_better(s, step_score, objective.greater_is_better):
                step_score, step_model = s, m
        total += oofs[step_model]
        counts[step_model] += 1
        if best_score is None or _is_better(step_score, best_score, objective.greater_is_better):
            best_score, best_counts, stale = step_score, counts.copy(), 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best_counts / best_counts.sum()


def optimize_blend_weights(results: list[dict], y: pd.Series, metric: str) -> dict:
    """Взвешенный бленд с честной оценкой через кросс-фиттинг.

    Для каждого фолда веса подбираются на OOF остальных фолдов и применяются к отложенному.
    Веса для test подбираются на всех OOF. Если бленд не лучше лучшей одиночной модели,
    возвращается она сама.
    """
    t_start = time.monotonic()
    data = _prepare_blend(results, y, metric)
    objective = _blend_objective(data)
    greater = data.metric.greater_is_better
    best_single = max(results, key=lambda r: r["score"] if greater else -r["score"])
    if len(results) == 1:
        return dict(best_single)

    done_mask = np.zeros(len(data.y_enc), dtype=bool)
    for _, va in data.folds:
        done_mask[va] = True
    oof_cf = np.full_like(data.oofs[0], np.nan)
    fold_weights = []
    for fit_idx, va in data.folds:
        if len(fit_idx):
            w = _greedy_blend_weights(data.oofs[:, fit_idx], data.y_enc[fit_idx], objective)
        else:
            w = np.full(len(results), 1 / len(results))
        oof_cf[va] = np.tensordot(w, data.oofs[:, va], axes=1)
        fold_weights.append(w.round(4).tolist())
    done_idx = np.flatnonzero(done_mask)
    w_all = _greedy_blend_weights(data.oofs[:, done_idx], data.y_enc[done_idx], objective)

    members_time = float(sum(r["fit_time"] for r in results))
    configs = [r["config"] for r in results]
    weighted = _finish_blend(
        data, oof_cf, np.tensordot(w_all, data.tests, axes=1),
        {"blend_of": configs, "blend_weights": w_all.round(4).tolist(), "blend_type": "weighted",
         "blend_fold_weights": fold_weights, "blend_objective": objective.name},
        t_start, members_time)
    # Равные веса ничего не подбирают, их оценка честная и часто лучше шумных подобранных весов
    w_eq = np.full(len(results), 1 / len(results))
    equal = _finish_blend(
        data, np.tensordot(w_eq, data.oofs, axes=1), np.tensordot(w_eq, data.tests, axes=1),
        {"blend_of": configs, "blend_weights": w_eq.round(4).tolist(), "blend_type": "equal"},
        t_start, members_time)
    logger.info("Бленд %d моделей: взвешенный %s=%.5f (веса %s), равный %.5f, лучшая одиночная %.5f",
                len(results), data.metric.name, weighted["score"], w_all.round(3).tolist(),
                equal["score"], best_single["score"])
    res = weighted if _is_better(weighted["score"], equal["score"], greater) else equal
    if not compare_results(best_single, res)["accept"] or not _is_better(res["score"], best_single["score"], greater):
        logger.info("Бленд не лучше лучшей одиночной модели, возвращаю ее")
        return best_single | {"blend_rejected_score": res["score"]}
    return res


_RANK_METRICS = {"pr_auc", "roc_auc", "gini"}
_LABEL_POST_METRICS = {"f1", "macro_f1", "balanced_accuracy"}
_FEATURE_OPTIONS = ("auto_features", "interval_features", "event_calendar", "fold_preprocess", "event_activity",
                    "causal_history", "hourly_extended", "history_since_positive", "history_smoothing",
                    "entity_history", "target_encoding", "rare_min_freq", "categorical_ids", "child_agg",
                    "llm_features")


def select_ensemble_pool(results, oof, scores, classification, limit=16):
    """Rank by paired CV first, deduplicate predictions on the supplied fit rows."""
    from scipy.stats import rankdata

    direction = 1 if results[0]["greater_is_better"] else -1
    order = sorted(range(len(results)), key=lambda i: -direction * scores[i] if np.isfinite(scores[i]) else np.inf)
    vectors = oof[:, :, 1] if oof.ndim == 3 and oof.shape[2] == 2 else oof
    if classification:
        vectors = rankdata(vectors, axis=1)
    vectors = vectors.reshape(len(results), -1)
    centered = vectors - vectors.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    normalized = np.divide(centered, norm[:, None], out=np.zeros_like(centered), where=norm[:, None] > 0)
    corr = np.clip(normalized @ normalized.T, -1., 1.)
    unique, discarded = [], []
    for i in order:
        duplicate = next((j for j in unique if corr[i, j] > .995 or
                          (not norm[i] and not norm[j] and np.array_equal(vectors[i], vectors[j]))), None)
        if duplicate is None:
            unique.append(i)
        else:
            discarded.append((i, duplicate, float(corr[i, duplicate]) if norm[i] else 1.))

    chosen, families, variants = [], {}, set()
    for i in unique:
        backend = results[i]["config"].get("model", "auto")
        if families.get(backend, 0) < 2 and len(chosen) < limit:
            families[backend] = families.get(backend, 0) + 1
            chosen.append(i)
    for i in [*chosen, *unique]:
        config = results[i]["config"]
        signature = (config.get("mae_objective"), bool(config.get("log_target")), bool(config.get("sqrt_target")),
                     bool(config.get("regularized_ap")), config.get("es_metric"), config.get("model"),
                     repr(sorted((config.get("params") or {}).items())),
                     tuple((key, repr(config[key])) for key in _FEATURE_OPTIONS if key in config))
        if i not in chosen and signature not in variants and len(chosen) < limit:
            chosen.append(i)
        variants.add(signature)
    return chosen, corr, discarded


def _ensemble_space(values, space, blocks=None):
    from scipy.stats import rankdata

    if space == "logit":
        p = np.clip(values, 1e-6, 1. - 1e-6)
        if p.shape[-1] == 2:
            return np.log(p[..., 1]) - np.log1p(-p[..., 1])
        return np.log(p)
    if space == "rank":
        ranks = np.empty_like(values)
        for idx in (blocks if blocks is not None else [np.arange(values.shape[1])]):
            ranks[:, idx] = rankdata(values[:, idx], axis=1) / (len(idx) + 1.)
        return ranks
    return values


def _from_ensemble_space(values, space, classification):
    from scipy.special import expit, softmax

    if not classification:
        return values
    if space == "logit":
        if values.ndim == 1:
            positive = expit(values)
            return np.column_stack([1. - positive, positive])
        return softmax(values, axis=1)
    p = np.clip(values, 0., 1.)
    total = p.sum(axis=1, keepdims=True)
    valid = np.isfinite(values).all(axis=1, keepdims=True) & (total > 0)
    return np.divide(p, total, out=np.full_like(p, np.nan), where=valid)


def _fit_stacker_matrix(values, y, metric, classification, block_ids, temporal, deadline):
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression, Ridge
    from threadpoolctl import threadpool_limits

    n_models = len(values)
    x = values.swapaxes(0, 1).reshape(len(y), -1)
    if metric.name in _L1_METRICS:
        equal = np.full(n_models, 1. / n_models)
        scale = max(.01, float(np.mean(np.abs(y - np.median(y)))))
        strength = .02 * scale

        def objective(parameters):
            weights, shift = parameters[:-1], parameters[-1]
            residual = x @ weights + shift - y
            diff = weights - equal
            signs = np.sign(residual)
            return (float(np.abs(residual).mean() + strength * (diff @ diff)),
                    np.r_[signs @ x / len(y) + 2 * strength * diff, signs.mean()])

        initial = np.r_[equal, np.median(y - x @ equal)]
        with threadpool_limits(limits=2):
            res = minimize(objective, initial, jac=True, method="L-BFGS-B",
                           bounds=[(0., None)] * n_models + [(None, None)], options={"maxiter": 70})
        parameters = res.x if np.isfinite(res.x).all() and np.isfinite(res.fun) else initial
        return (lambda array: parameters[:-1] @ array + parameters[-1]), {
            "weights": parameters[:-1].tolist(), "shift": float(parameters[-1])}

    rmsle = metric.name == "rmsle"
    if rmsle:
        x, y_fit = np.log1p(np.maximum(x, 0.)), np.log1p(np.maximum(y, 0.))
    else:
        y_fit = y
    labels = np.unique(y) if classification else None
    if classification:
        grid = (.05, .01, .2, 1.)
        make = lambda value: LogisticRegression(C=value, max_iter=150, random_state=42)
    else:
        grid = (1., .1, 10., 100.)
        make = lambda value: Ridge(alpha=value, positive=True)

    if temporal:
        inner_val = np.flatnonzero(block_ids == block_ids.max())
        inner_fit = np.flatnonzero(block_ids != block_ids.max())
    else:
        order = np.random.default_rng(42).permutation(len(y))
        split = len(order) // 5
        inner_val, inner_fit = order[:split], order[split:]
    fitted, best = grid[0], None
    with threadpool_limits(limits=2):
        if len(inner_fit) >= 12 and len(inner_val) >= 4 and (
            not classification or np.array_equal(np.unique(y[inner_fit]), labels)
        ):
            for parameter in grid:
                if time.monotonic() >= deadline:
                    break
                estimator = make(parameter).fit(x[inner_fit], y_fit[inner_fit])
                p = (estimator.predict_proba(x[inner_val]) if classification else
                     estimator.predict(x[inner_val]))
                if rmsle:
                    p = np.expm1(p)
                score, greater = _monitor_score(y[inner_val], p, metric, classification)
                if np.isfinite(score) and (best is None or _is_better(score, best, greater)):
                    fitted, best = parameter, score
        estimator = make(fitted).fit(x, y_fit)

    def predict(array):
        matrix = array.swapaxes(0, 1).reshape(array.shape[1], -1)
        if classification:
            return estimator.predict_proba(matrix)
        if rmsle:
            return np.expm1(estimator.predict(np.log1p(np.maximum(matrix, 0.))))
        return estimator.predict(matrix)

    label = "C" if classification else "alpha"
    return predict, {label: fitted, "weights": estimator.coef_.tolist(),
                     "shift": np.asarray(estimator.intercept_).tolist()}


def _fit_ensemble_strategy(kind, space, inputs, y, metric, classification, n_classes, block_ids,
                           temporal, deadline):
    def decode(prediction):
        return _from_ensemble_space(prediction, space, classification)

    weights = np.full(len(inputs), 1. / len(inputs))
    if kind == "caruana" and len(y) >= 4:
        objective = METRICS["logloss"] if classification and not metric.needs_proba else metric
        if classification and objective.name in _RANK_METRICS and np.unique(y).size < n_classes:
            objective = METRICS["logloss"]
        w = _greedy_blend_weights(inputs, y, objective, n_iter=18, patience=5, decode=decode, deadline=deadline)
        weights = .7 * w + .3 * weights
    if kind == "l2_stacker" and len(y) >= 12 and (not classification or np.unique(y).size == n_classes):
        try:
            return _fit_stacker_matrix(inputs, y, metric, classification, block_ids, temporal, deadline)
        except (FloatingPointError, RuntimeError, ValueError):
            logger.exception("Level-2 fit failed, using equal weights")
    return lambda array: decode(np.tensordot(weights, array, axes=1)), {"weights": weights.tolist()}


def _constrain_ensemble(pred, bounds, classification, nonnegative, filler=None):
    pred = repair_numeric(pred, filler, probabilities=classification, stage="ensemble")
    if classification:
        return _from_ensemble_space(pred, "prob", True)
    low, high = bounds if bounds is not None else (-np.inf, np.inf)
    if nonnegative:
        low, high = max(0., low), max(0., high)
    return np.clip(pred, low, high)


def _fit_ensemble_postprocess(pred, y, metric, allow_round):
    if allow_round:
        return lambda p: np.round(p), {"type": "round"}
    if metric.name == "logloss" and len(y) and np.unique(y).size > 1:
        from scipy.special import softmax

        def scale(p, t):
            return softmax(np.log(np.clip(p, 1e-8, 1.)) / t, axis=1)

        grid = (*np.geomspace(.2, 5., 13), 1.)
        temperature = min(grid, key=lambda t: _logloss(y, scale(pred, t)))
        return lambda p: scale(p, temperature), {"type": "temperature", "temperature": float(temperature)}
    if metric.name in _LABEL_POST_METRICS and len(y) and np.unique(y).size > 1:
        w, _ = fit_class_weights(pred, y, metric, n_passes=2, max_rows=6000)
        return lambda p: _from_ensemble_space(p * w, "prob", True), {"type": "class_weights", "weights": w.tolist()}
    return lambda p: p, {}


def apply_ensemble_meta(meta, predictions, task_type, metric, bounds=None, nonnegative=False):
    """Apply a previously selected, serialized meta model to full-history predictions."""
    from scipy.special import expit, softmax

    classification = task_type != "regression"
    space = meta["space"]
    inputs = _ensemble_space(predictions, space)
    weights = np.asarray(meta["weights"])
    if "C" in meta or "alpha" in meta:
        x = inputs.swapaxes(0, 1).reshape(inputs.shape[1], -1)
        if metric == "rmsle":
            x = np.log1p(np.maximum(x, 0.))
        prediction = x @ weights.T + np.asarray(meta["shift"])
        if metric == "rmsle":
            prediction = np.expm1(prediction)
        elif classification and prediction.shape[1] == 1:
            positive = expit(prediction[:, 0])
            prediction = np.column_stack([1. - positive, positive])
        elif classification:
            prediction = softmax(prediction, axis=1)
    else:
        prediction = _from_ensemble_space(np.tensordot(weights, inputs, axes=1), space, classification)
        if "shift" in meta:
            prediction = prediction + meta["shift"]
    filler = meta.get("repair_filler")
    prediction = _constrain_ensemble(prediction, bounds, classification, nonnegative, filler)
    post = meta.get("postprocess", {})
    if post.get("type") == "round":
        prediction = np.round(prediction)
    elif post.get("type") == "temperature":
        prediction = softmax(np.log(np.clip(prediction, 1e-8, 1.)) / post["temperature"], axis=1)
    elif post.get("type") == "class_weights":
        prediction = _from_ensemble_space(prediction * post["weights"], "prob", True)
    return _constrain_ensemble(prediction, bounds, classification, nonnegative, filler)


def _quality_pair(control, candidate):
    paired = compare_results(control, candidate)
    direction = 1 if control["greater_is_better"] else -1

    def wins(result):
        baselines = result["config"].get("fold_baselines", ())
        return sum(direction * (score - base["score"]) > 0 for score, base in zip(result["fold_scores"], baselines))

    n = paired["n_folds"]
    return bool(n > 0 and paired["n_better"] > n / 2 and paired["diff_mean"] > paired["diff_std"] / np.sqrt(n)
                and wins(candidate) >= wins(control))


def _mild_pair(control, candidate):
    """Acceptance for parameter-free averages: better on most folds and on average (f8389df rule)."""
    paired = compare_results(control, candidate)
    direction = 1 if control["greater_is_better"] else -1

    def wins(result):
        baselines = result["config"].get("fold_baselines", ())
        return sum(direction * (score - base["score"]) > 0 for score, base in zip(result["fold_scores"], baselines))

    n = paired["n_folds"]
    return bool(n > 0 and paired["n_better"] > n / 2 and paired["diff_mean"] > 0 and wins(candidate) >= wins(control))


def _ensemble_setup(data, results, limit):
    fold_ids = np.full(len(data.y_enc), -1, dtype=int)
    for k, (_, valid) in enumerate(data.folds):
        fold_ids[valid] = k
    active = np.flatnonzero(fold_ids >= 0)
    classification = data.class_order is not None
    # Full OOF correlation is affordable for ordinary rosters. Very wide multiclass
    # matrices use a bounded common sample to keep ranking and centered copies small.
    final_sample = (active if data.oofs.nbytes <= 480_000_000 else
                    active[_sample_fit(data.y_enc[active], 24_000, 42, classification)])
    final, corr, discarded = select_ensemble_pool(results, data.oofs[:, final_sample],
                                                  [r["score"] for r in results], classification, limit)
    pools = []
    for fit, _ in data.folds:
        if len(fit) < 4:
            pools.append(list(range(min(len(results), limit))))
            continue
        sample = fit[_sample_fit(data.y_enc[fit], 9000, 42, classification)]
        scores = [_score_fold(data.y_enc[sample], candidate, data.metric) for candidate in data.oofs[:, sample]]
        shortlisted, _, _ = select_ensemble_pool(results, data.oofs[:, sample], scores, classification, limit)
        pools.append(shortlisted)
    return fold_ids, final, pools, corr, discarded


def _crossfit_ensemble(data, results, setup, kind, space, deadline, nonnegative, *, try_postprocess=False):
    started = time.monotonic()
    fold_ids, final, pools, _, _ = setup
    classification = data.class_order is not None
    temporal = (data.cfg0.get("split") or {}).get("type") == "time"
    n_classes = len(data.class_order) if classification else 0
    folds = data.folds
    bound_folds = data.cfg0.get("fold_target_bounds") or [None] * len(folds)
    integer_folds = data.cfg0.get("fold_integer_target") or [None] * len(folds)
    bounds_final = data.cfg0.get("target_bounds")
    if bounds_final is None and not classification:
        bounds_final = (float(data.y_enc.min()), float(data.y_enc.max()))

    def program(ids, train, bounds, integer, filler):
        if time.monotonic() >= deadline:
            raise TimeoutError("Ensemble fit deadline")
        take = train[_sample_fit(data.y_enc[train], 6500, 42, classification)]
        y = data.y_enc[take]
        tags = fold_ids[take]
        blocks = [np.flatnonzero(tags == k) for k in np.unique(tags)]
        # A first temporal fold has no meta training examples. Its predictions are
        # the arithmetic mean, including for strategies that otherwise use logits.
        mixed_calibration = classification and len({repr(results[i]["config"].get("class_weight")) for i in ids}) > 1
        use_space = space if len(take) else ("logit" if mixed_calibration else "prob")
        features = _ensemble_space(data.oofs[np.ix_(ids, take)], use_space, blocks)
        predict, diagnostics = _fit_ensemble_strategy(kind, use_space, features, y, data.metric, classification,
                                                        n_classes, tags, temporal, deadline)
        post, post_info = (lambda p: p), {}
        if try_postprocess and len(take):
            integral = not classification and (integer if integer is not None else
                                                   np.equal(data.y_enc[train], np.round(data.y_enc[train])).all())
            post, post_info = _fit_ensemble_postprocess(
                _constrain_ensemble(predict(features), bounds, classification, nonnegative, filler), y, data.metric, integral)

        def apply(predictions):
            p = _constrain_ensemble(predict(_ensemble_space(predictions, use_space)), bounds, classification, nonnegative, filler)
            return _constrain_ensemble(post(p), bounds, classification, nonnegative, filler)

        return apply, diagnostics | {"members": list(ids), "space": use_space, "fit_rows": len(take),
                                     "postprocess": post_info, "repair_filler": filler}

    oof = np.full_like(data.oofs[0], np.nan)
    fold_meta = []
    baselines = data.cfg0.get("fold_baselines", [])
    for k, (fit, valid) in enumerate(folds):
        ids = pools[k]
        filler = baselines[k]["constant"] if k < len(baselines) else None
        if n_classes == 2 and filler is not None:
            filler = [1. - filler, filler]
        predict, meta = program(ids, fit, bound_folds[k], integer_folds[k], filler)
        oof[valid] = predict(data.oofs[np.ix_(ids, valid)])
        fold_meta.append(meta)
    filler = data.cfg0.get("repair_filler")
    fitted, plan = program(final, np.flatnonzero(fold_ids >= 0), bounds_final, data.cfg0.get("integer_target"), filler)
    config = {"blend_type": kind, "blend_space": space, "blend_weights": plan.get("weights"),
              "blend_fold_weights": [m.get("weights") for m in fold_meta],
              "fold_meta": fold_meta, "final_meta": plan, "blend_of": [results[i]["config"] for i in final]}
    result = _finish_blend(data, oof, fitted(data.tests[final]), config, started,
                           float(sum(results[i]["fit_time"] for i in final)), preprocessed=True)
    result["postprocess"] = plan["postprocess"] or None
    return result, (final, fitted)


def fit_causal_stacker(results, y, metric, *, limit=16, deadline=float("inf"), nonnegative=False):
    """Cross-fit the meta learner on earlier observable folds or the other IID folds."""
    data = _prepare_blend(results, y, metric)
    setup = _ensemble_setup(data, results, limit)
    result, _ = _crossfit_ensemble(data, results, setup, "l2_stacker", "logit" if data.class_order else "prob",
                                    deadline, nonnegative)
    return result


def select_ensemble(results, y, metric, *, limit=16, deadline=float("inf"), nonnegative=False):
    """Select with paired CV and keep a callable plan for replacing test inputs after refit."""
    data = _prepare_blend(results, y, metric)
    setup = _ensemble_setup(data, results, limit)
    fold_ids, pool, _, corr, discarded = setup
    greater = data.metric.greater_is_better
    best_idx = max(range(len(results)), key=lambda i: results[i]["score"] if greater else -results[i]["score"])
    classification = data.class_order is not None
    bounds = data.cfg0.get("target_bounds") or ((float(data.y_enc.min()), float(data.y_enc.max()))
                                                if not classification else None)
    one = lambda p: _constrain_ensemble(p[0], bounds, classification, nonnegative, data.cfg0.get("repair_filler"))
    best = dict(results[best_idx])
    best["config"] = best["config"] | {"blend_type": "best_single", "blend_space": "prob"}
    if classification:
        best["probabilities"] = one(data.tests[[best_idx]])
    else:
        best["predictions"] = one(data.tests[[best_idx]])
    reference = best
    plan = ([best_idx], one)
    winning_setup, winning_kind, winning_space = (
        (fold_ids, [best_idx], [[best_idx]] * len(data.folds), corr, discarded), "best_single", "prob")
    if data.metric.name in _RANK_METRICS:
        spaces = ("rank", "logit")
    elif data.metric.name == "logloss" or (classification and any(
        (r["config"].get("class_weight") or "default") != (results[0]["config"].get("class_weight") or "default")
        for r in results
    )):
        spaces = ("logit",)
    else:
        spaces = ("prob", "logit") if classification else ("prob",)
    candidates = [("equal_blend", spaces[0]), *(("caruana", space) for space in spaces)]
    if classification or metric in ("mae", "rmse", "rmsle", *_L1_METRICS):
        candidates.insert(1, ("l2_stacker", "logit" if classification else "prob"))
    diagnostics = []
    for kind, space in candidates:
        try:
            candidate, fitted = _crossfit_ensemble(data, results, setup, kind, space, deadline, nonnegative)
        except TimeoutError:
            break
        accept = (_mild_pair if kind == "equal_blend" else _quality_pair)(reference, candidate)
        diagnostics.append({"strategy": kind, "space": space, "scores": candidate["fold_scores"], "accepted": accept})
        if accept and _is_better(candidate["score"], best["score"], greater):
            best, plan = candidate, fitted
            winning_setup, winning_kind, winning_space = setup, kind, space
    if data.metric.name not in _RANK_METRICS:
        try:
            calibrated, fitted = _crossfit_ensemble(data, results, winning_setup, winning_kind, winning_space,
                                                     deadline, nonnegative, try_postprocess=True)
        except TimeoutError:
            calibrated = None
        if calibrated and calibrated["postprocess"]:
            accept = _quality_pair(best, calibrated) and _quality_pair(reference, calibrated)
            diagnostics.append({"strategy": winning_kind, "postprocess": calibrated["postprocess"],
                                "scores": calibrated["fold_scores"], "accepted": accept})
            if accept:
                best, plan = calibrated, fitted
    stats = {"pool": pool, "correlations": corr[np.ix_(pool, pool)].round(6).tolist(),
             "duplicates": discarded, "selected": plan[0], "strategy": best["config"]["blend_type"],
             "best_single": best_idx, "best_single_scores": reference["fold_scores"],
             "fold_scores": best["fold_scores"], "strategies": diagnostics}
    return best, plan, stats


def compare_results(a: dict, b: dict) -> dict:
    """Попарное сравнение b с a по одинаковым фолдам.

    diffs положительны, когда b лучше. accept=True, только если b лучше на большинстве фолдов
    и средняя разница больше стандартной ошибки парных разниц.
    """
    if ("fold_ids" in a or "fold_ids" in b) and not np.array_equal(a.get("fold_ids"), b.get("fold_ids")):
        raise ValueError("Cannot compare results from different validation rows")
    if a.get("fold_signature") != b.get("fold_signature"):
        raise ValueError("Cannot compare results from different validation rows")
    fa, fb = np.asarray(a["fold_scores"], float), np.asarray(b["fold_scores"], float)
    if len(fa) != len(fb):
        raise ValueError(f"Разное число фолдов: {len(fa)} и {len(fb)}, сравнение некорректно")
    ca, cb = a.get("config", {}), b.get("config", {})
    if (a.get("fold_signature") is None and "fold_ids" not in a
            and ca.get("fold_seed", ca.get("seed")) != cb.get("fold_seed", cb.get("seed"))):
        raise ValueError("Cannot compare results from different validation seeds")
    greater = a.get("greater_is_better", True)
    diffs = fb - fa if greater else fa - fb
    n_better = int((diffs > 0).sum())
    diff_mean = float(diffs.mean())
    diff_std = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
    accept = len(diffs) > 0 and n_better > len(diffs) / 2 and diff_mean > diff_std / np.sqrt(len(diffs))
    return {"accept": bool(accept), "diff_mean": diff_mean, "diff_std": diff_std,
            "n_better": n_better, "n_folds": len(diffs), "diffs": diffs.round(6).tolist()}


_AUTO_MIN_STEP = 20.0             # меньше стольких секунд на модель не запускаем (не больше 10% бюджета)
_AUTO_MAX_SEEDS = 3               # максимум моделей одного типа с разными сидами
_AUTO_SAFETY = 1.3                # запас к оценке времени следующей модели
_AUTO_TUNE_MIN_TRIALS = 8         # подбор параметров, только если влезает столько обучений LightGBM
_AUTO_TUNE_MAX_TRIALS = 40        # и не дольше стольких обучений


def tune_backend(model, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, task_type: str, metric: str,
                 config: dict, time_budget: float, *, diagnostics=None) -> dict:
    """Search before the first outer validation window and rescore winners on outer OOF."""
    if model not in REGULARIZED_PARAMS:
        return {}
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    deadline = time.monotonic() + time_budget
    metric_obj = get_metric(metric, task_type)
    metric, greater = metric_obj.name, metric_obj.greater_is_better
    base = dict(config) | {"model": model, "postprocess": False, "refit_full": False}
    if diagnostics is not None:
        diagnostics.update(n_trials=0, completed=0, prefix_max=None)

    split = base.get("split")
    if "split" not in base:
        from data_tools import detect_time_column
        clock = detect_time_column(X, X_test)
        split = {"type": "time", "column": clock} if clock else None
    temporal = (split or {}).get("type") == "time"
    if not backend_available(model):
        return {}
    if temporal:
        clock = _time_values(X[split["column"]]).reset_index(drop=True)
        targets = pd.Series(np.asarray(y))
        eligible = targets.notna() & clock.notna()
        observed = np.flatnonzero(eligible)
        if len(observed) < 12 or clock.iloc[observed].nunique() < 2:
            return {}
        labels = targets.iloc[observed]
        y_fold = pd.factorize(labels)[0] if task_type in CLASSIFICATION else labels.to_numpy()
        outer = _time_folds(clock.iloc[observed], y_fold, base.get("n_folds", DEFAULT_CONFIG["n_folds"]),
                            task_type, metric)
        fit, valid = outer[0]
        positions = observed[fit]
        first_validation = clock.iloc[observed[valid]].min()
        if base.get("label_delay_unit"):
            published = _label_available_at(clock.iloc[positions], targets.iloc[positions].to_numpy(),
                                            base["label_delay_unit"])
            positions = positions[published.lt(first_validation).to_numpy()]
        X = X.iloc[positions].reset_index(drop=True)
        y = targets.iloc[positions].reset_index(drop=True)
        if diagnostics is not None:
            diagnostics.update(prefix_max=str(clock.iloc[positions].max()) if len(positions) else None,
                               first_external_window=str(first_validation))
        if len(y) < 12 or X[split["column"]].nunique() < 4 or (task_type in CLASSIFICATION and y.nunique() < 2):
            return {}
        # Use a historical placeholder with the real as-of cutoff. Physical row order
        # within the training table must not set the outcome publication deadline.
        X_test = X.iloc[[-1]].copy()
        column = split["column"]
        tz = getattr(X_test[column].dtype, "tz", None)
        X_test[column] = first_validation if tz is None else first_validation.tz_localize("UTC").tz_convert(tz)
    else:
        labels = pd.Series(np.asarray(y))
        eligible = np.flatnonzero(labels.notna())
        labels = labels.iloc[eligible]
        if len(labels) < 12 or (task_type in CLASSIFICATION and labels.nunique() < 2):
            return {}
        groups = None
        if split:
            groups = pd.factorize(X[split["column"]].iloc[eligible], sort=True)[0]
            if len(np.unique(groups)) < 4:
                return {}
        y_fold = pd.factorize(labels, sort=True)[0] if task_type in CLASSIFICATION else labels.to_numpy()
        outer = _make_folds(y_fold, task_type, base.get("n_folds", DEFAULT_CONFIG["n_folds"]),
                            base.get("fold_seed") or base.get("seed", 42), groups)
        usable = [(fit, val) for fit, val in outer
                  if task_type == "regression" or
                  (np.unique(y_fold[fit]).size == labels.nunique() and
                   (metric not in ("roc_auc", "gini") or np.unique(y_fold[val]).size == labels.nunique()))]
        if not usable:
            return {}
        fit, valid = usable[0]
        if (len(fit) < 12 or (groups is not None and len(np.unique(groups[fit])) < 3) or
                (task_type in CLASSIFICATION and np.unique(y_fold[fit], return_counts=True)[1].min() < 3)):
            return {}
        X = X.iloc[eligible[fit]].reset_index(drop=True)
        y = labels.iloc[fit].reset_index(drop=True)
        X_test = X.iloc[[-1]].copy()
        if diagnostics is not None:
            diagnostics.update(outer_fit_rows=len(fit), outer_validation_rows=len(valid))
    base.update(n_folds=3, split=split)
    if diagnostics is not None:
        diagnostics.update(inner_folds=3, fit_rows=len(y),
                           validation_mode="prefix" if temporal else "group" if split else "iid")

    def suggest(trial):
        if model == "catboost":
            return {"learning_rate": trial.suggest_float("learning_rate", .025, .13, log=True),
                    "depth": trial.suggest_int("depth", 4, 8),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1., 24., log=True)}
        if model == "xgboost":
            return {"eta": trial.suggest_float("eta", .025, .13, log=True),
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "min_child_weight": trial.suggest_int("min_child_weight", 2, 32, log=True),
                    "lambda": trial.suggest_float("lambda", .25, 24., log=True)}
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
        }

    fixed_params = {"bagging_freq": 1} if model == "lightgbm" else {}

    def objective(trial):
        left = deadline - time.monotonic()
        estimate = trial.study.user_attrs.get("trial_seconds", 10.)
        if left < 1.3 * estimate:
            trial.study.stop()
            raise optuna.TrialPruned()
        started = time.monotonic()
        params = suggest(trial)
        res = train_and_predict(X, y, X_test, task_type, metric, base | {"params": params | fixed_params},
                                time_budget=min(left, max(20., time_budget / 3)) if model != "lightgbm" else left)
        trial.study.set_user_attr("trial_seconds", max(1., time.monotonic() - started))
        # Фолды, урезанные по времени, дают несравнимый скор
        if res["config"]["n_folds_done"] != 3:
            raise optuna.TrialPruned()
        return res["score"]

    study = optuna.create_study(direction="maximize" if greater else "minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    if model == "lightgbm":
        study.enqueue_trial({"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 20,
                             "feature_fraction": 0.8, "bagging_fraction": 0.8, "lambda_l2": 1.0})
    t0 = time.monotonic()
    study.optimize(objective, timeout=max(0.0, deadline - time.monotonic()),
                   n_trials=12, catch=(ValueError, RuntimeError, TimeoutError))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if diagnostics is not None:
        diagnostics.update(n_trials=len(study.trials), completed=len(done))
    if not done:
        logger.warning("Подбор параметров: ни одна попытка не завершилась")
        return {}
    logger.info("Подбор параметров %s: %d попыток за %.0f с, лучший %s=%.5f, параметры %s",
                model, len(done), time.monotonic() - t0, metric, study.best_value,
                {k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()})
    return dict(study.best_params) | fixed_params


def tune_lightgbm(X, y, X_test, task_type, metric, config, time_budget):
    return tune_backend("lightgbm", X, y, X_test, task_type, metric, config, time_budget)


def auto_train(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, task_type: str, metric: str,
               time_budget: float, config: dict | None = None, use_catboost: bool = False,
               max_seeds: int = _AUTO_MAX_SEEDS, lead_model: str | None = None) -> dict:
    """Рецепт: LightGBM и XGBoost, затем их сиды, пока укладываемся, затем взвешенный бленд.

    Все модели на одних и тех же фолдах. Перед каждой моделью оцениваем ее время по прошлому
    запуску того же типа и держим запас под финальный бленд, поэтому на больших данных
    рецепт обучает меньше моделей, а не выходит за бюджет. CatBoost по умолчанию выключен:
    на публичных задачах он долгий и почти ничего не добавляет. С use_catboost=True он идет
    в конце, если осталось больше половины бюджета. config - общие ключи для всех моделей.
    Возвращает словарь в формате train_and_predict плюс members и member_results.
    """
    t_start = time.monotonic()
    deadline = t_start + time_budget
    base = dict(config or {})
    seed0 = base.get("seed", DEFAULT_CONFIG["seed"])
    base.setdefault("fold_seed", seed0)
    remaining = lambda: deadline - time.monotonic()
    members: dict[str, dict] = {}
    kind_time: dict[str, float] = {}
    blend_time = [0.0]
    skipped_budget = []
    incomplete = []
    min_step = min(_AUTO_MIN_STEP, 0.1 * time_budget)

    def blend_estimate() -> float:
        # До первого замера оцениваем бленд по постобработке моделей: в нем она идет дважды
        post = max((r.get("postprocess_time", 0.0) for r in members.values()), default=0.0)
        return max(blend_time[0], 3.0 * post)

    def reserve() -> float:
        # Запас под финальный бленд, растет вместе с оценкой времени бленда
        return max(0.05 * time_budget, 1.5 * blend_estimate())

    def run(name: str, extra: dict, budget: float | None = None, force: bool = False) -> bool:
        avail = remaining() - reserve()
        if force:
            # Первая модель обязательна: без нее нет результата
            avail = max(avail, min(remaining(), min_step))
        budget = avail if budget is None else min(budget, avail)
        # Медленные модели учатся в разы дольше, их время оцениваем отдельно
        kind = extra.get("model", "lightgbm") + ("_slow" if name.endswith("_slow") else "")
        est = kind_time.get(kind)
        if not force:
            if budget < min_step:
                skipped_budget.append(name)
                logger.info("auto_train: %s пропущен, доступно %.0f с", name, budget)
                return False
            if est is not None and est * _AUTO_SAFETY > budget:
                skipped_budget.append(name)
                logger.info("auto_train: %s пропущен, оценка %.0f с больше доступных %.0f с",
                            name, est * _AUTO_SAFETY, budget)
                return False
        backend_params = base.get("params", {}) if extra.get("model") == base.get("model", "lightgbm") else {}
        cfg = base | extra | {"params": backend_params | extra.get("params", {})}
        logger.info("auto_train: %s, бюджет %.0f с, осталось %.0f с", name, budget, remaining())
        try:
            res = train_and_predict(X, y, X_test, task_type, metric, cfg, time_budget=budget)
        except LeakAuditError:
            raise
        except Exception:
            incomplete.append(name)
            logger.exception("auto_train: модель %s упала, продолжаю без нее", name)
            return False
        if res["config"]["n_folds_done"] != res["config"]["n_folds"]:
            incomplete.append(name)
            logger.info("auto_train: %s missed validation folds", name)
            return False
        members[name] = res
        kind_time[kind] = res["fit_time"]
        return True

    def blend(previous: dict | None) -> dict | None:
        strongest = max(members.values(), key=lambda result: result["score"] if result["greater_is_better"] else -result["score"])
        if previous is None or _is_better(strongest["score"], previous["score"], strongest["greater_is_better"]):
            previous = dict(strongest)
        if len(members) < 2:
            return previous
        if remaining() < 1.2 * blend_estimate():
            logger.warning("auto_train: на бленд не хватает времени, оставляю прошлый результат")
            return previous
        t0 = time.monotonic()
        try:
            res = optimize_blend_weights(list(members.values()), y, metric)
        except Exception:
            logger.exception("auto_train: бленд упал, оставляю прошлый результат")
            return previous
        res = dict(res)
        blend_time[0] = time.monotonic() - t0
        res["config"] = res["config"] | {"members": list(members)}
        if previous is not None and not _is_better(res["score"], previous["score"],
                                                   res["greater_is_better"]):
            return previous
        return res

    use_lgb = backend_available("lightgbm")
    use_xgb = backend_available("xgboost")
    use_cat = backend_available("catboost")

    # Шаг 1: два бустинга с дефолтами. Первым идет бэкенд, лучший на baseline этой задачи
    # (по умолчанию LightGBM как самый быстрый).
    if lead_model == "catboost" and use_cat:
        run("catboost", {"model": "catboost"}, budget=0.4 * (remaining() - reserve()), force=True)
        if use_lgb:
            run("lgb", {"model": "lightgbm"})
    elif use_lgb:
        run("lgb", {"model": "lightgbm"}, budget=0.4 * (remaining() - reserve()), force=True)
    elif use_cat:
        run("catboost", {"model": "catboost"}, force=True)
    if use_xgb:
        run("xgb", {"model": "xgboost"})
    if not members and use_cat and use_lgb:
        run("catboost", {"model": "catboost"})
    if not members:
        for backend in ("hgb", "linear"):
            if backend_available(backend) and run(backend, {"model": backend}, force=True):
                break
    if not members:
        raise RuntimeError("No backend completed validation")
    best = blend(None)

    # Шаг 2: сиды XGBoost и LightGBM, пока следующая модель укладывается в остаток
    first_member = next(iter(members.values()))
    task_final = first_member["config"]["task_type"]
    queue = []
    if use_lgb and task_final in CLASSIFICATION:
        queue.append(("lgb_balanced", {"model": "lightgbm", "class_weight": "balanced"}))
    elif (use_lgb and first_member.get("feature_candidates", {}).get("sqrt_target")
          and not (base.get("sqrt_target") or base.get("log_target"))):
        queue.append(("lgb_log1p", {"model": "lightgbm", "log_target": True}))

    def add_seeds(first: int, last: int) -> None:
        for k in range(first, last):
            if use_xgb:
                queue.append((f"xgb_seed{k + 1}", {"model": "xgboost", "seed": seed0 + k}))
            if use_lgb:
                queue.append((f"lgb_seed{k + 1}", {"model": "lightgbm", "seed": seed0 + k}))

            if use_catboost and use_cat and "catboost" in members:
                queue.append((f"cat_seed{k + 1}", {"model": "catboost", "seed": seed0 + k}))

    add_seeds(1, min(max_seeds, _AUTO_MAX_SEEDS))
    added = [run(name, extra) for name, extra in queue]
    if max_seeds > _AUTO_MAX_SEEDS:
        # Запас времени: подбор параметров LightGBM, медленные модели, затем еще сиды
        queue = []
        avail = remaining() - reserve()
        lgb_time = kind_time.get("lightgbm")
        if lgb_time and avail > _AUTO_TUNE_MIN_TRIALS * lgb_time:
            tuned = tune_lightgbm(X, y, X_test, task_type, metric, base,
                                  min(0.4 * avail, _AUTO_TUNE_MAX_TRIALS * lgb_time))
            if tuned:
                queue += [("lgb_tuned", {"model": "lightgbm", "params": tuned}),
                          ("lgb_tuned_seed2", {"model": "lightgbm", "params": tuned, "seed": seed0 + 1})]
        slow = {"early_stopping_rounds": 300, "num_boost_round": 10000}
        if use_xgb:
            queue.append(("xgb_slow", {"model": "xgboost", "params": {"eta": 0.02}} | slow))
        if use_lgb:
            queue.append(("lgb_slow", {"model": "lightgbm", "params": {"learning_rate": 0.02}} | slow))
        add_seeds(_AUTO_MAX_SEEDS, max_seeds)
        added += [run(name, extra) for name, extra in queue]
    if any(added):
        best = blend(best)

    if use_catboost and use_cat and "catboost" not in members:
        if remaining() > 0.5 * time_budget:
            if run("catboost", {"model": "catboost"}):
                queue = []
                add_seeds(1, max_seeds)
                for name, extra in queue:
                    if extra["model"] == "catboost":
                        run(name, extra)
                best = blend(best)
        else:
            skipped_budget.append("catboost")
            logger.info("auto_train: CatBoost skipped, %.0f%% of budget left",
                        100 * max(remaining(), 0) / time_budget)

    if best is None:
        greater = next(iter(members.values()))["greater_is_better"]
        best = dict(max(members.values(), key=lambda r: r["score"] if greater else -r["score"]))
    best["members"] = {k: {"score": r["score"], "score_std": r["score_std"], "fit_time": r["fit_time"],
                           "model": r["config"]["model"]} for k, r in members.items()}
    # Полные результаты моделей, чтобы финализатор мог пересобрать бленд без переобучения
    best["member_results"] = members
    best["fit_time"] = time.monotonic() - t_start
    best["auto_stop"] = {"reason": "queue_exhausted", "completed": list(members),
                         "skipped_for_budget": skipped_budget, "incomplete": incomplete}
    logger.info("auto_train: итог %s=%.5f +- %.5f за %.0f с из %.0f, модели %s",
                best["config"]["metric"], best["score"], best["score_std"], best["fit_time"],
                time_budget, {k: round(v["score"], 5) for k, v in best["members"].items()})
    return best


# ---------------------------------------------------------------------------
# Самопроверка на синтетике
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sklearn.datasets import make_classification, make_regression
    from sklearn.metrics import f1_score

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("selftest")
    rng = np.random.default_rng(0)

    def add_noise_columns(X: pd.DataFrame) -> pd.DataFrame:
        # Категориальная колонка и пропуски, чтобы проверить подготовку данных
        X["cat"] = rng.choice(["a", "b", "c", None], size=len(X))
        X.loc[rng.random(len(X)) < 0.05, "f0"] = np.nan
        return X

    def report(name, res):
        log.info("[%s] score=%.5f std=%.5f raw=%.5f time=%.1fs folds=%s",
                 name, res["score"], res["score_std"], res["score_raw"], res["fit_time"],
                 [round(s, 4) for s in res["fold_scores"]])

    # Регрессия
    Xr, yr = make_regression(n_samples=6000, n_features=20, n_informative=12, noise=10, random_state=0)
    Xr = add_noise_columns(pd.DataFrame(Xr, columns=[f"f{i}" for i in range(20)]))
    Xr_tr, Xr_te, yr_tr = Xr.iloc[:5000], Xr.iloc[5000:].reset_index(drop=True), pd.Series(yr[:5000])
    Xr_te.loc[0, "cat"] = "unseen"
    res = train_and_predict(Xr_tr, yr_tr, Xr_te, "regression", "rmse")
    assert res["predictions"].shape == (1000,) and np.isfinite(res["predictions"]).all()
    assert yr_tr.min() <= res["predictions"].min() and res["predictions"].max() <= yr_tr.max()
    report("regression rmse", res)
    res_noclip = train_and_predict(Xr_tr, yr_tr, Xr_te, "regression", "rmse", {"clip_target": False})
    report("regression rmse без клиппинга", res_noclip)
    report("blend регрессии", blend_results([res, res_noclip], yr_tr, "rmse"))

    # Регрессия с тяжелым хвостом и log1p
    y_heavy = pd.Series(np.expm1((yr[:5000] - yr.min()) / 150))
    res = train_and_predict(Xr_tr, y_heavy, Xr_te, "regression", "rmse", {"log_target": True})
    assert res["config"]["log_target"] and np.isfinite(res["predictions"]).all()
    report("regression log1p", res)

    # Мультикласс с дисбалансом и строковыми метками
    Xc, yc = make_classification(n_samples=8000, n_features=25, n_informative=10, n_classes=5,
                                 n_clusters_per_class=2, weights=[0.55, 0.25, 0.12, 0.05, 0.03],
                                 flip_y=0.03, random_state=1)
    Xc = add_noise_columns(pd.DataFrame(Xc, columns=[f"f{i}" for i in range(25)]))
    labels = np.array(["Normal", "DoS", "Exploits", "Backdoor", "Worms"])[yc]
    Xc_tr, Xc_te = Xc.iloc[:6500], Xc.iloc[6500:].reset_index(drop=True)
    yc_tr, yc_te = pd.Series(labels[:6500]), labels[6500:]
    res = train_and_predict(Xc_tr, yc_tr, Xc_te, "multiclass", "macro_f1")
    assert res["probabilities"].shape == (1500, 5) and len(res["class_order"]) == 5
    assert set(res["predictions"]) <= set(res["class_order"])
    report("multiclass macro_f1", res)
    raw_holdout = f1_score(yc_te, np.array(res["class_order"])[res["probabilities"].argmax(1)], average="macro")
    log.info("  holdout macro_f1: без весов %.5f, с весами %.5f, веса %s", raw_holdout,
             f1_score(yc_te, res["predictions"], average="macro"), res["postprocess"]["weights"])
    # Проверка совпадения быстрой метрики с sklearn
    enc = LabelEncoder().fit(labels)
    assert abs(_macro_f1(enc.transform(yc_te), enc.transform(res["predictions"]))
               - f1_score(yc_te, res["predictions"], average="macro")) < 1e-12

    # Бленд двух сидов модели на одинаковых фолдах
    res2 = train_and_predict(Xc_tr, yc_tr, Xc_te, "multiclass", "macro_f1", {"seed": 7, "fold_seed": 42})
    blend = blend_results([res, res2], yc_tr, "macro_f1")
    assert blend["probabilities"].shape == (1500, 5) and set(blend["predictions"]) <= set(labels)
    report("blend 2 сида", blend)
    log.info("  holdout macro_f1 бленда %.5f", f1_score(yc_te, blend["predictions"], average="macro"))
    assert abs(_logloss(enc.transform(yc_te), res["probabilities"])
               - log_loss(enc.transform(yc_te), res["probabilities"], labels=np.arange(5))) < 1e-9

    # Сравнение по фолдам: результат сам с собой не принимается
    cmp = compare_results(res, res2)
    log.info("  compare default -> seed7: %s", cmp)
    assert not compare_results(res, res)["accept"]

    # Взвешенный бленд с явно слабой моделью: ее вес должен быть мал
    res_weak = train_and_predict(Xc_tr[["f0", "f1"]], yc_tr, Xc_te[["f0", "f1"]], "multiclass", "macro_f1")
    wblend = optimize_blend_weights([res, res2, res_weak], yc_tr, "macro_f1")
    report("weighted blend", wblend)
    if wblend["config"].get("blend_type") == "weighted":
        log.info("  веса бленда %s", wblend["config"]["blend_weights"])
        assert wblend["config"]["blend_weights"][2] <= 0.2
    log.info("  holdout macro_f1 взвешенного бленда %.5f",
             f1_score(yc_te, wblend["predictions"], average="macro"))

    # auto_train на мультиклассе и регрессии с маленьким бюджетом
    auto = auto_train(Xc_tr, yc_tr, Xc_te, "multiclass", "macro_f1", time_budget=60)
    assert auto["probabilities"].shape == (1500, 5) and auto["fit_time"] < 75
    report("auto_train multiclass 60s", auto)
    log.info("  holdout macro_f1 auto_train %.5f", f1_score(yc_te, auto["predictions"], average="macro"))
    auto = auto_train(Xr_tr, yr_tr, Xr_te, "regression", "rmse", time_budget=40)
    assert auto["predictions"].shape == (1000,) and np.isfinite(auto["predictions"]).all()
    assert auto["fit_time"] < 40 * 1.1
    report("auto_train regression 40s", auto)

    # Расширенный режим: подбор параметров, медленные модели, больше сидов, бюджет соблюдается
    auto = auto_train(Xc_tr, yc_tr, Xc_te, "multiclass", "macro_f1", time_budget=150, max_seeds=4)
    assert auto["fit_time"] < 150 * 1.1
    report("auto_train multiclass extended 150s", auto)
    log.info("  модели: %s", list(auto["members"]))

    # Бинарная задача с roc_auc
    Xb, yb = make_classification(n_samples=6000, n_features=20, n_informative=8, weights=[0.85, 0.15],
                                 random_state=2)
    Xb = add_noise_columns(pd.DataFrame(Xb, columns=[f"f{i}" for i in range(20)]))
    yb = pd.Series(np.where(yb == 1, "yes", "no"))
    res = train_and_predict(Xb.iloc[:5000], yb[:5000], Xb.iloc[5000:], "binary", "roc_auc")
    assert res["probabilities"].shape == (1000, 2) and res["class_order"] == ["no", "yes"]
    report("binary roc_auc", res)
    log.info("  holdout roc_auc %.5f", roc_auc_score(yb[5000:] == "yes", res["probabilities"][:, 1]))

    # Бинарная с f1: подбор порога через веса
    res = train_and_predict(Xb.iloc[:5000], yb[:5000], Xb.iloc[5000:], "binary", "f1")
    report("binary f1", res)

    # Альтернативные модели и неизвестная метрика
    for model in ("xgboost", "catboost"):
        res = train_and_predict(Xc_tr, yc_tr, Xc_te, "multiclass", "macro_f1",
                                {"model": model, "n_folds": 3})
        report(f"multiclass {model}", res)
    res = train_and_predict(Xr_tr, yr_tr, Xr_te, "regression", "something_weird",
                            {"model": "catboost", "n_folds": 3})
    report("regression catboost, неизвестная метрика", res)

    # Бюджет времени: раунды должны урезаться
    res = train_and_predict(Xc_tr, yc_tr, Xc_te, "multiclass", "macro_f1",
                            {"params": {"learning_rate": 0.01}}, time_budget=5)
    assert res["fit_time"] < 15
    report("multiclass budget=5s", res)

    log.info("Все проверки пройдены")
