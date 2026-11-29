"""Сборка, проверка и безопасная запись submission.csv.

Ошибка формата = 0 баллов, какой бы хорошей ни была модель. Поэтому модуль:
- берёт названия и порядок столбцов из sample_submission.csv, а порядок id из test.csv;
- поддерживает три вида ответа, которые могут встретиться на скрытых задачах:
    1. метка класса или число (регрессия): столбцы `id, target`;
    2. вероятность одного класса (ROC-AUC, LogLoss): `id, target`, значения от 0 до 1;
    3. вероятности по каждому классу: `id, класс_A, класс_B, ...`, сумма по строке = 1;
- чинит то, что можно починить без вреда (пропуски, тип чисел, мелкие выходы за [0, 1]);
- не затирает уже записанный хороший файл плохим;
- пишет атомарно: сначала во временный файл, потом подменяет. Если платформа
  остановит процесс на 3-м часу посреди записи, старый файл останется целым.
"""

import os
import re
import sys
import tempfile
from publication import prepare_publication
from pathlib import Path

import numpy as np
import pandas as pd

PROBA_TOLERANCE = 1e-6  # выход за [0, 1] меньше этого — ошибка округления, обрезаем молча
ROW_SUM_TOLERANCE = 0.01  # сумма вероятностей в строке может отличаться от 1 не больше чем на столько


# ---------- Проверка ----------

def _is_real_number(dtype):
    return pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)


def validate_submission(submission: pd.DataFrame, expected_ids: pd.Series, columns: list[str],
                        allowed_labels: set | None = None, probabilities: bool = False, *,
                        answer_kind=None) -> list[str]:
    """Проверяет таблицу ответа по правилам task.md. Возвращает список проблем (пустой = всё OK).

    columns: ожидаемые столбцы в нужном порядке (как в sample_submission.csv)
    allowed_labels: допустимые классы, если ответ — метка класса
    probabilities: True, если ответ — вероятности (один столбец или по столбцу на класс)
    """
    if list(submission.columns) != columns:
        return [f"столбцы {list(submission.columns)}, ожидались {columns}"]

    id_col = expected_ids.name if expected_ids.name in columns else columns[0]
    probabilities = answer_kind == "probabilities" if answer_kind else probabilities
    numeric = probabilities or answer_kind == "regression"
    answer_cols = [c for c in columns if c != id_col]
    problems = []

    if len(submission) != len(expected_ids):
        problems.append(f"строк {len(submission)}, ожидалось {len(expected_ids)}")
    elif not np.array_equal(submission[id_col].to_numpy(), expected_ids.to_numpy()):
        problems.append("порядок или состав id не совпадает с test.csv")
    if submission[id_col].duplicated().any():
        problems.append("повторяющиеся id")

    for col in answer_cols:
        answers = submission[col]
        if answers.isna().any():
            problems.append(f"пропусков в '{col}': {int(answers.isna().sum())}")
        is_number = _is_real_number(answers.dtype)
        if numeric and not is_number:
            problems.append(f"в '{col}' ожидались числа, а пришёл тип {answers.dtype}")
        if is_number and not np.isfinite(answers.dropna()).all():
            problems.append(f"бесконечности в '{col}'")
        if probabilities and is_number:
            if ((answers < 0) | (answers > 1)).any():
                problems.append(f"в '{col}' значения вне [0, 1]: возможно, переданы классы вместо вероятностей")

    if probabilities and len(answer_cols) > 1 and not problems:
        row_sums = submission[answer_cols].sum(axis=1)
        if (row_sums - 1).abs().max() > ROW_SUM_TOLERANCE:
            problems.append(f"сумма вероятностей в строке должна быть 1, а она до {row_sums.max():.3f}")

    if allowed_labels is not None and len(answer_cols) == 1:
        unknown = set(submission[answer_cols[0]].dropna()) - set(allowed_labels)
        if unknown:
            problems.append(f"классы вне допустимого списка: {sorted(map(str, unknown))[:5]}")
    return problems


# ---------- Починка ----------

def _match_dtype(answers: pd.Series, sample_column: pd.Series) -> tuple[pd.Series, list[str]]:
    """Приводит ответы к типу из sample_submission, если это не меняет смысла.

    Пример: в шаблоне классы 0/1 (целые), а модель вернула 0.0/1.0 или True/False.
    Сравнение строк '1' и '1.0' дало бы «неизвестный класс», поэтому приводим к int.
    """
    if not pd.api.types.is_integer_dtype(sample_column):
        return answers, []
    if pd.api.types.is_bool_dtype(answers):
        return answers.astype(int), ["True/False приведены к 1/0, как в шаблоне"]
    if pd.api.types.is_float_dtype(answers):
        finite = answers.dropna()
        if len(finite) and np.allclose(finite, finite.round()):
            return answers.round().astype("Int64"), ["дробные числа вида 1.0 приведены к целым, как в шаблоне"]
    return answers, []


def target_filler(y, metric, n_classes=0):
    """Compute the repair value from the caller's eligible fit labels."""
    if n_classes:
        return (np.bincount(y, minlength=n_classes) / len(y)).tolist(), "class_prior"
    y = np.asarray(y)
    y = y[np.isfinite(y)]
    if not len(y):
        raise ValueError("No eligible training labels to repair a prediction")
    if metric in ("mae", "mape", "medae", "wmape", "smape"):
        return float(np.median(y)), "median"
    return float(np.mean(y)), "mean"


def repair_numeric(values, filler, *, probabilities=False, stage="submission"):
    """Repair whole rows using the fit prior, preserving the count before clipping."""
    p = np.asarray(values)
    nonfinite = ~np.isfinite(p)
    bad = nonfinite
    if probabilities:
        outside = ~nonfinite & ((p < -PROBA_TOLERANCE) | (p > 1 + PROBA_TOLERANCE))
        bad = nonfinite | outside
    rows = bad.any(axis=1) if p.ndim == 2 else bad
    if not rows.any():
        return p
    count = int(rows.sum())
    level = "Warning" if count * 100 >= len(p) else "INFO"
    reasons = f" nonfinite_values={int(nonfinite.sum())}"
    if probabilities:
        reasons += f" out_of_range_values={int(outside.sum())}"
    print(f"{level}: PREDICTION_REPAIR stage={stage} invalid_rows={count}/{len(p)} fraction={count/len(p):.6f}{reasons}",
          file=sys.stderr, flush=True)
    if rows.all():
        raise ValueError(f"All predictions are unusable ({stage})")
    if filler is None:
        raise ValueError("Невалидные прогнозы: значения вне [0, 1] или отсутствует статистика train для ремонта")
    repaired = p.astype(float, copy=True)
    repaired[rows] = filler
    return repaired


def _repair_single(answers: pd.Series, allowed_labels: set | None, probabilities: bool, filler=None) -> tuple[pd.Series, list[str]]:
    """Чинит один столбец ответа. Возвращает исправленные ответы и список исправлений."""
    fixes = []
    is_numeric = _is_real_number(answers.dtype)
    if is_numeric and allowed_labels is None:
        values = answers.to_numpy(dtype=float, na_value=np.nan)
        answers = pd.Series(repair_numeric(values, filler, probabilities=probabilities), index=answers.index)
        if probabilities:
            answers = answers.clip(0, 1)
    elif answers.isna().any():
        if answers.isna().all():
            raise ValueError("All predicted labels are missing")
        if filler is None:
            raise ValueError("Missing training mode for label repair")
        count = int(answers.isna().sum())
        if count * 100 >= len(answers):
            print(f"Warning: PREDICTION_REPAIR stage=submission invalid_rows={count}/{len(answers)}",
                  file=sys.stderr, flush=True)
        fixes.append(f"{int(answers.isna().sum())} пропусков заменены самым частым классом '{filler}'")
        answers = answers.fillna(filler)
    return answers, fixes


def _repair_class_probabilities(table: pd.DataFrame, filler=None) -> tuple[pd.DataFrame, list[str]]:
    """Replace invalid rows with the training prior and normalize roundoff."""
    fixes = []
    values = repair_numeric(table.to_numpy(dtype=float, na_value=np.nan), filler, probabilities=True)
    table = pd.DataFrame(values.clip(0, 1), columns=table.columns)
    row_sums = table.sum(axis=1)
    close = (row_sums - 1).abs() <= ROW_SUM_TOLERANCE
    if close.all() and not np.allclose(row_sums, 1):
        table = table.div(row_sums, axis=0)
        fixes.append("вероятности в строках нормированы, чтобы сумма была ровно 1")
    return table, fixes


# ---------- Сборка и запись ----------

def _write_atomic(table: pd.DataFrame, output_path: Path, state, score) -> None:
    """Пишет CSV во временный файл рядом и подменяет им старый одним действием (os.replace)."""
    with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=".submission-",
                                     suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        table.to_csv(tmp_path, index=False, encoding="utf-8")
        if os.name == "posix":
            # The grader can collect the finished CSV under a separate user.
            # A separate grader account may need to read the published predictions.
            tmp_path.chmod(0o644)
        prepare_publication(tmp_path, state, score)
        os.replace(tmp_path, output_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _find_id_column(columns: list[str], test_ids: pd.Series) -> str:
    """Ищет столбец id по названию: имя из test.csv → столбец 'id' → первый столбец."""
    if test_ids.name in columns:
        return test_ids.name
    lowered = {c.lower(): c for c in columns}
    return lowered.get("id", columns[0])


def _canonical_key(value):
    """Canonical text of an identifier or class name: trims spaces and '12.0' -> '12'."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text.lower()
    if np.isfinite(number) and number == int(number) and abs(number) < 2 ** 53:
        return str(int(number))
    return repr(number)


_CLASS_AFFIXES = ("probability", "proba", "prob", "class", "label", "target", "pred", "score", "p")


def class_column_map(class_order, answer_cols):
    """Map template probability columns to classes ({column: class position or None}).

    Every training class must match exactly one column; template columns for classes never seen
    in training map to None (probability 0). Returns None when the names are ambiguous."""
    names = [str(c) for c in class_order]
    if sorted(names) == sorted(answer_cols):
        return {column: names.index(column) for column in answer_cols}
    if set(names) <= set(answer_cols) and len(set(answer_cols)) == len(answer_cols):
        return {column: (names.index(column) if column in names else None) for column in answer_cols}
    canonical = {}
    for i, name in enumerate(names):
        canonical.setdefault(_canonical_key(name), []).append(i)
    mapping = {}
    for column in answer_cols:
        candidates = [column]
        stripped = column.strip()
        for affix in _CLASS_AFFIXES:
            for pattern in (rf"^{affix}[\s_:\-.]*(.+)$", rf"^(.+?)[\s_:\-.]*{affix}$"):
                match = re.match(pattern, stripped, re.I)
                if match:
                    candidates.append(match.group(1))
        found = {i for candidate in candidates for i in canonical.get(_canonical_key(candidate), [])
                 if len(canonical.get(_canonical_key(candidate), [])) == 1}
        if len(found) > 1:
            return None
        mapping[column] = found.pop() if found else None
    matched = [i for i in mapping.values() if i is not None]
    if len(matched) != len(set(matched)) or set(matched) != set(range(len(names))):
        return None
    return mapping


def make_submission(predictions, test_ids: pd.Series, sample_path: str | Path, output_path: str | Path,
                    allowed_labels: set | None = None, probabilities: bool = False,
                    class_order: list | None = None, *, publication_state=None, score=None,
                    answer_kind=None, filler=None) -> list[str]:
    """Собирает submission.csv из предсказаний, проверяет и сохраняет.

    predictions:    ответы по строкам test.csv в том же порядке. Варианты:
                    - список или массив (n,): метка класса, число или вероятность;
                    - массив (n, k): вероятности по k классам (например, model.predict_proba);
                    - DataFrame с названиями классов в столбцах.
    test_ids:       столбец id из test.csv (pd.Series)
    sample_path:    sample_submission.csv: из него берём названия, порядок и типы столбцов
    output_path:    куда писать (обычно submission.csv рядом с task.md)
    allowed_labels: для меток класса — допустимые классы (обычно уникальные значения target в train)
    probabilities:  True, если ответ — вероятности (метрики ROC-AUC, LogLoss и т.п.)
    class_order:    для массива (n, k): какому классу соответствует каждый столбец
                    (например, model.classes_). Без него считаем, что порядок как в шаблоне.

    Возвращает список проблем. Пустой список = файл записан и корректен.
    Если проблемы есть, файл НЕ записывается: старый хороший ответ остаётся на месте.
    """
    columns = pd.read_csv(sample_path, nrows=0).columns.tolist()
    id_col = _find_id_column(columns, test_ids)
    sample = pd.read_csv(sample_path, dtype={id_col: str}, keep_default_na=False)
    expected_ids = sample[id_col]
    keys = test_ids.astype("string")
    for ids in (keys, expected_ids):
        if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
            return ["Пустые или повторяющиеся ID в test или шаблоне"]
    positions = pd.Index(keys).get_indexer(expected_ids)
    if len(keys) == len(expected_ids) and (positions < 0).any():
        # Same IDs written differently (e.g. 12 vs 12.0, padding spaces) after the PostgreSQL export.
        norm_keys = keys.map(_canonical_key)
        norm_expected = expected_ids.map(_canonical_key)
        if not norm_keys.duplicated().any() and not norm_expected.duplicated().any():
            positions = pd.Index(norm_keys).get_indexer(norm_expected)
            if not (positions < 0).any():
                print("[submission] ID сопоставлены после нормализации записи", flush=True)
    if len(keys) != len(expected_ids) or (positions < 0).any():
        return ["Состав ID в test и шаблоне различается"]
    answer_cols = [c for c in columns if c != id_col]
    answer_kind = answer_kind or ("probabilities" if probabilities or len(answer_cols) > 1 else
                                  "labels" if allowed_labels is not None else "regression")
    probabilities = answer_kind == "probabilities"
    if len(test_ids) == 0:
        return ["test пустой: нечего записывать"]

    fixes = []
    if len(answer_cols) == 1:
        values = np.asarray(predictions)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values.reshape(-1)  # (n, 1) → (n,)
        if values.ndim != 1:
            return [f"шаблон ждёт один столбец ответа, а пришло предсказаний формы {values.shape}"]
        answers = pd.Series(values)
        if answer_kind != "labels" or allowed_labels is not None:
            try:
                answers, fixes = _repair_single(answers, allowed_labels, probabilities, filler)
            except ValueError as exc:
                return [str(exc)]
        if answer_kind == "labels" and allowed_labels is not None:
            answers, dtype_fixes = _match_dtype(answers, sample[answer_cols[0]])
            fixes += dtype_fixes
        answer_table = pd.DataFrame({answer_cols[0]: answers.to_numpy()})
    elif answer_kind == "regression":
        values = np.asarray(predictions)
        if publication_state != "SCHEMA_FALLBACK" or values.shape != (len(test_ids), len(answer_cols)):
            return ["Неподдерживаемый формат: мультитаргетная регрессия"]
        answer_table = pd.DataFrame(values, columns=answer_cols)
    else:
        # Вероятности по классам: выстраиваем столбцы в порядке шаблона
        if isinstance(predictions, pd.DataFrame):
            missing = [c for c in answer_cols if c not in predictions.columns]
            if missing:
                return [f"в предсказаниях нет столбцов для классов {missing[:5]}"]
            answer_table = predictions[answer_cols].reset_index(drop=True)
        else:
            values = np.asarray(predictions)
            expected = len(class_order) if class_order is not None else len(answer_cols)
            if values.ndim != 2 or values.shape[1] != expected:
                return [f"шаблон ждёт {len(answer_cols)} столбцов вероятностей, а пришло форма {values.shape}"]
            if class_order is None:
                mapping = {column: i for i, column in enumerate(answer_cols)}
            else:
                mapping = class_column_map(class_order, answer_cols)
            if mapping is None:
                names = [str(c) for c in class_order]
                return [f"class_order {names[:5]} не совпадает с классами шаблона {answer_cols[:5]}"]
            answer_table = pd.DataFrame({column: (values[:, mapping[column]] if mapping[column] is not None
                                                  else np.zeros(len(values))) for column in answer_cols})
        if not probabilities:
            return ["Ожидался один столбец меток класса"]
        if not all(map(_is_real_number, answer_table.dtypes)):
            return ["В столбцах вероятностей ожидались числа"]
        if filler is not None and class_order is not None:
            mapping = class_column_map(class_order, answer_cols)
            if mapping is None:
                return ["Столбцы prior не совпадают с классами шаблона"]
            filler = [filler[mapping[c]] if mapping[c] is not None else 0. for c in answer_cols]
        try:
            answer_table, fixes = _repair_class_probabilities(answer_table, filler)
        except ValueError as exc:
            return [str(exc)]

    if len(answer_table) != len(test_ids):
        return [f"предсказаний {len(answer_table)}, а строк в test {len(test_ids)}"]
    for fix in fixes:
        print(f"[submission] исправлено: {fix}", flush=True)

    answer_table = answer_table.iloc[positions].reset_index(drop=True)
    answer_table.insert(0, id_col, expected_ids)
    submission = answer_table[columns]  # порядок столбцов как в шаблоне
    problems = validate_submission(submission, expected_ids, columns, allowed_labels, answer_kind=answer_kind)
    if problems:
        print(f"[submission] НЕ записан: {'; '.join(problems)}", flush=True)
        return problems

    _write_atomic(submission, Path(output_path), publication_state, score)
    print(f"[submission] записан {output_path}: {len(submission)} строк, столбцы {columns}", flush=True)
    return []
