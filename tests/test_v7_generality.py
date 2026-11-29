"""Generality safeguards for hidden tasks: metric text, labels, templates and child aggregates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_tools import (_causal_aggregates, _static_aggregates, _verify_causal, _agg_name, detect_metric,
                        positive_class_spec)
from postgres_loader import Table
from submission import class_column_map, make_submission
from training import METRICS, _cross_fit_class_weights, get_metric


@pytest.mark.parametrize("text, expected", [
    ("Основная метрика — **Average Precision (PR-AUC)** по вероятности класса 1", "pr_auc"),
    ("Основная метрика — **MAE** в минутах. RMSE не используется.", "mae"),
    ("Evaluation metric: **Macro-averaged F1 score**", "macro_f1"),
    ("The submission is scored by AUC-PR.", "pr_auc"),
    ("Метрика качества — SMAPE", "smape"),
    ("Метрика: средняя абсолютная процентная ошибка", "mape"),
    ("Метрика — логарифмическая функция потерь", "logloss"),
    ("Metric: micro-averaged F1", "accuracy"),
    ("Метрика: коэффициент детерминации", "r2"),
    ("Metric: Brier score", "brier"),
    ("Метрика: F1-мера", "f1"),
    ("Metric: quadratic weighted kappa", None),
])
def test_metric_text(text, expected):
    assert detect_metric(text) == expected


def test_new_metrics_registered():
    assert get_metric("smape", "regression").name == "smape"
    assert get_metric("micro_f1", "multiclass").name == "accuracy"
    assert get_metric("brier", "binary").greater_is_better is False
    y, p = np.array([1., 2., 4.]), np.array([1., 3., 2.])
    assert METRICS["wmape"].func(y, p) == pytest.approx(3 / 7)
    assert METRICS["medae"].func(y, p) == pytest.approx(1.)


@pytest.mark.parametrize("text, labels, expected", [
    ("Positive class: `engaged = 1`", [0, 1], {"positive_class": 1}),
    ("positive class: yes", ["yes", "no"], {"positive_class": "yes"}),
    ("positive class: maybe", ["yes", "no"], {}),
    ("положительный класс — 1.0", [0., 1.], {"positive_class": 1.0}),
    ("no declaration", [0, 1], {"positive_class": 1}),
])
def test_positive_class_never_raises(text, labels, expected):
    assert positive_class_spec(text, pd.Series(labels * 3), "binary") == expected


def test_class_column_map_variants():
    assert class_column_map([0, 1, 2], ["class_0", "class_1", "class_2"]) == {"class_0": 0, "class_1": 1, "class_2": 2}
    assert class_column_map(["A", "B"], ["prob_A", "prob_B"]) == {"prob_A": 0, "prob_B": 1}
    assert class_column_map([0.0, 1.0], ["0", "1"]) == {"0": 0, "1": 1}
    assert class_column_map(["x", "y"], ["a", "b"]) is None


def test_probability_template_with_prefixed_class_names(tmp_path):
    pd.DataFrame({"id": [1, 2], "class_0": [0., 0.], "class_1": [0., 0.]}).to_csv(tmp_path / "s.csv", index=False)
    proba = np.array([[.2, .8], [.6, .4]])
    problems = make_submission(proba, pd.Series(["1", "2"]), tmp_path / "s.csv", tmp_path / "out.csv",
                               probabilities=True, class_order=[0, 1])
    assert problems == []
    out = pd.read_csv(tmp_path / "out.csv")
    assert out["class_1"].tolist() == [.8, .4]


def test_ids_normalized_between_template_and_export(tmp_path):
    pd.DataFrame({"id": ["10", "11"], "y": [0., 0.]}).to_csv(tmp_path / "s.csv", index=False)
    problems = make_submission(np.array([1.5, 2.5]), pd.Series(["11.0", "10.0"]), tmp_path / "s.csv",
                               tmp_path / "out.csv", answer_kind="regression")
    assert problems == []
    assert pd.read_csv(tmp_path / "out.csv")["y"].tolist() == [2.5, 1.5]


def _child_frames():
    table = Table("public", "tx", ("client_id", "ts", "amount", "kind"))
    t0 = pd.Timestamp("2025-01-01")
    child = pd.DataFrame({
        "client_id": pd.array(["a", "a", "a", "b", "b"], dtype="string"),
        "__t": [t0, t0 + pd.Timedelta(days=1), t0 + pd.Timedelta(days=10), t0, t0 + pd.Timedelta(days=2)],
        "amount": [1., 3., 100., 5., np.nan],
        "kind": ["x", "y", "x", "x", "x"],
    })
    events = pd.DataFrame({"client_id": ["a", "a", "b", "c", "a"],
                           "event_time": [t0 + pd.Timedelta(days=1), t0 + pd.Timedelta(days=5), t0 + pd.Timedelta(days=3),
                                          t0 + pd.Timedelta(days=3), t0]})
    return table, child, events


def test_causal_aggregates_use_only_strictly_earlier_rows():
    table, child, events = _child_frames()
    feats = _causal_aggregates(table, child, "client_id", ["amount"], [("kind", ["x", "y"])],
                               events, "client_id", "event_time")
    count = feats[_agg_name(table, None, "count")].tolist()
    # Event at exactly the time of a child row must not see it (strict <).
    assert count == [1, 2, 2, 0, 0]
    assert feats[_agg_name(table, "amount", "mean")].tolist()[:3] == [1., 2., 5.]
    assert feats[_agg_name(table, "amount", "max")].iloc[1] == 3.
    assert feats[_agg_name(table, "kind", "share_y")].iloc[1] == pytest.approx(.5)
    assert feats[_agg_name(table, None, "days_since_last")].iloc[1] == pytest.approx(4.)
    _verify_causal(table, child, "client_id", ["amount"], events, "client_id", "event_time", feats)
    # The future row (day 10, amount 100) never contributes to any event before it.
    assert feats[_agg_name(table, "amount", "sum")].max() < 100


def test_verify_detects_leaky_features():
    table, child, events = _child_frames()
    feats = _causal_aggregates(table, child, "client_id", ["amount"], [], events, "client_id", "event_time")
    feats.loc[1, _agg_name(table, None, "count")] = 3
    with pytest.raises(ValueError, match="replay mismatch"):
        _verify_causal(table, child, "client_id", ["amount"], events, "client_id", "event_time", feats)


def test_static_aggregates():
    table, child, _ = _child_frames()
    frame, count = _static_aggregates(table, child.drop(columns="__t"), "client_id", ["amount"],
                                      [("kind", ["x"])], child["__t"])
    assert frame.loc["a", count] == 3 and frame.loc["b", count] == 2
    assert frame.loc["a", _agg_name(table, "amount", "sum")] == 104
    assert frame.loc["b", _agg_name(table, "kind", "share_x")] == 1.


def test_causal_class_weights_use_only_earlier_folds():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < .1).astype(int)
    proba1 = np.clip(.3 * y + rng.random(600) * .4, 0, 1)
    oof = np.column_stack([1 - proba1, proba1])
    folds = [(None, np.arange(i * 100, (i + 1) * 100)) for i in range(6)]
    metric = METRICS["f1"]
    raw = float(np.mean([metric.func(y[va], oof[va].argmax(1)) for _, va in folds]))
    weights, scores, info = _cross_fit_class_weights(oof, y, folds, metric, raw, causal=True)
    assert info["type"] == "class_weights"
    if scores is not None:
        # The first window has no earlier window to tune on and keeps the raw argmax.
        assert scores[0] == pytest.approx(metric.func(y[:100], oof[:100].argmax(1)))


def test_template_class_unseen_in_training_gets_zero(tmp_path):
    pd.DataFrame({"id": [1, 2], "A": [0., 0.], "B": [0., 0.], "C": [0., 0.]}).to_csv(tmp_path / "s.csv", index=False)
    proba = np.array([[.3, .7], [.9, .1]])
    assert class_column_map(["A", "B"], ["A", "B", "C"]) == {"A": 0, "B": 1, "C": None}
    problems = make_submission(proba, pd.Series(["1", "2"]), tmp_path / "s.csv", tmp_path / "out.csv",
                               probabilities=True, class_order=["A", "B"])
    assert problems == []
    out = pd.read_csv(tmp_path / "out.csv")
    assert out["C"].tolist() == [0., 0.] and out["B"].tolist() == [.7, .1]


# ---------------------------------------------------------------- LLM brain roles
import solution
from pipeline import apply_llm_features


def test_llm_features_are_row_local_and_skip_invalid():
    train = pd.DataFrame({"a": [1., 2., 4.], "b": [2., 0., 2.], "g": ["M", "F", "M"], "t": ["M", "M", "F"]})
    test = pd.DataFrame({"a": [3.], "b": [3.], "g": ["F"], "t": ["F"]})
    specs = [["ratio", "a", "b"], ["eq", "g", "t"], ["concat", "g", "t"], ["log1p", "a", ""],
             ["ratio", "a", "missing"], ["bogus", "a", "b"]]
    tr, te, names = apply_llm_features(train, test, specs)
    assert len(names) == 4
    assert tr["llm__ratio__a__b"].tolist()[0] == .5 and np.isnan(tr["llm__ratio__a__b"].iloc[1])
    assert tr["llm__eq__g__t"].tolist() == [1., 0., 0.] and te["llm__eq__g__t"].tolist() == [1.]
    # Test rows never influence train values (row-local): recompute train alone and compare.
    alone, _, _ = apply_llm_features(train, train.iloc[:1], specs)
    pd.testing.assert_frame_equal(alone[names], tr[names])


def test_brain_schemas_validate_and_strip_extras():
    plan = solution._llm_schema("plan", {"candidates": [1, 2, 3]})
    assert solution._validate_llm_object({"order": [2, 0], "reason": "x", "extra": 1}, plan) == {"order": [2, 0], "reason": "x"}
    with pytest.raises(ValueError):
        solution._validate_llm_object({"order": [7]}, plan)
    feats = solution._llm_schema("features", {})
    value = solution._validate_llm_object({"features": [{"op": "ratio", "a": "x", "b": "y", "note": "drop me"}]}, feats)
    assert value["features"][0] == {"op": "ratio", "a": "x", "b": "y"}
    with pytest.raises(ValueError):
        solution._validate_llm_object({"features": [{"op": "exec", "a": "x"}]}, feats)


class _FakeBrain:
    def __init__(self, answers):
        self.enabled, self.answers, self.calls = True, answers, []
        self.remaining = {"features": 1, "plan": 1}

    def ask(self, kind, prompt, payload, deadline):
        self.calls.append((kind, payload))
        self.remaining[kind] -= 1
        return self.answers.get(kind)


def test_propose_features_validates_against_the_schema(tmp_path):
    pd.DataFrame({"id": [1, 2, 3], "x": [1, 2, 3], "y": [4, 5, 6], "c": ["a", "b", "a"], "target": [0, 1, 0]}
                 ).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"id": [4], "x": [1], "y": [2], "c": ["a"]}).to_csv(tmp_path / "test.csv", index=False)
    brain = _FakeBrain({"features": {"features": [
        {"op": "ratio", "a": "x", "b": "y"}, {"op": "ratio", "a": "x", "b": "c"},   # text operand rejected
        {"op": "log1p", "a": "target"}, {"op": "eq", "a": "c", "b": "c"},          # target / self rejected
        {"op": "concat", "a": "c", "b": "x"}]}})
    spec = {"target_column": "target", "id_columns": ["id"], "task_type": "binary", "metric": "roc_auc"}
    proposals = solution.propose_features(brain, "task", spec, tmp_path, 1e18)
    assert proposals == [["ratio", "x", "y"], ["concat", "c", "x"]]
    sent = brain.calls[0][1]["columns"]
    assert {row["name"] for row in sent} == {"x", "y", "c"}            # no id/target, no data rows
    assert all(set(row) <= {"name", "type", "nunique", "description"} for row in sent)


def test_plan_queue_reorders_without_dropping():
    variants = [{"model": "catboost", "auto_features": True}, {"model": "catboost", "rare_min_freq": 5},
                {"model": "catboost", "fold_preprocess": True}, {"model": "lightgbm"}]
    brain = _FakeBrain({"plan": {"order": [2, 2, 9, 0], "reason": "r"}})
    planned = solution.plan_queue(brain, "task", {"metric": "mae"}, {"backend": "catboost", "score": 1.},
                                  variants, 1e18)
    assert planned == [variants[2], variants[0], variants[1], variants[3]]
    assert solution.plan_queue(_FakeBrain({}), "t", {}, {"backend": "catboost"}, variants, 1e18) == variants
    # Linear/HGB swaps are never planned ahead of feature work.
    with_tail = variants + [{"model": "hgb"}, {"model": "linear"}]
    brain = _FakeBrain({"plan": {"order": [3, 0]}})
    planned = solution.plan_queue(brain, "t", {}, {"backend": "catboost"}, with_tail, 1e18)
    assert planned[-2:] == [{"model": "hgb"}, {"model": "linear"}] and planned[0] == variants[3]
    assert len(brain.calls[0][1]["candidates"]) == 4
