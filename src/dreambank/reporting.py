"""Export dashboard aggregates from existing CLI tables or an executed notebook."""
from datetime import datetime, timezone
import json
import logging
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from dreambank.analytics import extended as ext
from dreambank.analytics.config import DEFAULT_AGES
from dreambank.analytics.constants import EMOTIONS
from dreambank.dashboard import build_dashboard

logger = logging.getLogger(__name__)


def snapshot_from_namespace(namespace):
    ns = namespace
    ages = ns["AGES"]
    emotions = ns["EMOTIONS"]
    age_means = ns["age_means"].reindex(ages)
    age_means.index.name = "Возраст"
    gender_order = ["Женщины", "Мужчины"]
    gender = ns["gender_means"].reindex(gender_order)
    ext = ns["ext"]

    def with_age(frame):
        frame = frame.reindex(ages).copy()
        frame.insert(0, "Возраст (начало интервала)", [int(age.split("–")[0]) for age in ages])
        return frame

    length = ns["length_bins"]
    rates = length[length["n_dreams"] >= 30].pivot(
        index="age_group", columns="length_bin", values="rate_per_1000"
    )
    rates.columns = [f"{label} токенов" for label in rates]
    null_slopes = ns["null_slopes"]
    counts, edges = np.histogram(null_slopes, bins=25)
    histogram = pd.DataFrame({
        "Интервал": [f"{left:.3f}…{right:.3f}" for left, right in zip(edges[:-1], edges[1:])],
        "Симуляции": counts,
    })
    miami = ns["plot_data"][["prevalence", "ci_low", "ci_high"]] * 100
    barb = ns["plot_b"][["diff_b_minus_a", "boot_ci_low", "boot_ci_high"]]
    intervals = ["Оценка", "Нижняя граница 95% ДИ", "Верхняя граница 95% ДИ"]
    miami.columns = intervals
    barb.columns = intervals
    miami.index.name = "Серия"
    barb.index.name = "Категория NRC"

    mde = ns["mde_df"].copy()
    mde["Базовая доля, %"] = mde["base_rate"] * 100
    mde["mde_pp"] = mde["mde"] * 100

    tables = {
        "age_emotions": age_means[emotions].T.rename_axis("Категория NRC").reset_index(),
        "age_vader": with_age(age_means[["vader"]].rename(columns={"vader": "VADER compound"})),
        "age_length": with_age(age_means[["token_count"]].rename(columns={"token_count": "Токенов"})),
        "age_mattr": with_age(age_means[["mattr_50"]].rename(columns={"mattr_50": "MATTR-50"})),
        "age_topics": ns["topic_by_age"].reindex(ages).T.rename_axis("Тема").reset_index(),
        "gender_length": gender[["token_count"]].rename(columns={"token_count": "Токенов"})
        .rename_axis("Группа").reset_index(),
        "gender_emotions": gender[emotions].T.rename_axis("Категория NRC").reset_index(),
        "words_common": ns["common"][["word", "female", "male"]]
        .rename(columns={"word": "Слово", "female": "Женщины", "male": "Мужчины"}),
        "words_female": ns["female_words"][["word", "difference"]]
        .rename(columns={"word": "Слово", "difference": "Женщины − мужчины"}),
        "words_male": ns["male_words"][["word", "difference"]].assign(
            difference=lambda frame: -frame["difference"]
        ).rename(columns={"word": "Слово", "difference": "Мужчины − женщины"}),
        "anger_length": with_age(rates),
        "anger_null": histogram,
        "miami": miami.reset_index(),
        "barb": barb.reset_index(),
        "school": with_age(ns["school_by_age"].rename(columns={
            "school_topic_base": "С именами", "school_topic_no_names": "Без имён",
        })),
    }
    for series in ("norms-f", "norms-m"):
        matrix = ext.odds_ratio_matrix(ns["cooc_tables"][series], "mh_odds_ratio", emotions)
        tables[series] = matrix.rename_axis("Категория NRC").reset_index()
    for effect, frame in mde.groupby("deff", sort=True):
        tables[f"mde_{effect:g}"] = frame.pivot(
            index="Базовая доля, %", columns="design", values="mde_pp",
        ).reset_index()

    snapshot = {
        "schema": 1,
        "source": "notebooks/DreamPoly.ipynb",
        "observed_slope": float(ns["observed_slope"]),
        "tables": {
            key: {
                **json.loads(frame.to_json(orient="split", index=False, double_precision=15)),
                "types": ["number" if pd.api.types.is_numeric_dtype(dtype) else "string"
                          for dtype in frame.dtypes],
            }
            for key, frame in tables.items()
        },
    }
    return snapshot


def write_json(destination, value):
    """Publish complete JSON atomically, readable by the separate Grafana UID."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write("\n")
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export(namespace, destination):
    """Backward-compatible export of an already executed notebook namespace."""
    write_json(destination, snapshot_from_namespace(namespace))


def export_results(output: Path | str, corpus_id: str) -> tuple[Path, Path]:
    """Read this run's CSVs and write charts.json plus grafana/dreambank.json.

    No notebook or analytical experiment is executed. Existing panel selections
    and transformations are shared with the notebook export.
    """
    started = time.monotonic()
    output = Path(output)
    logger.info('Exporting dashboard aggregates from %s; corpus=%s', output, corpus_id)

    def read(name, *, index=None):
        path = output / name
        if not path.is_file():
            raise ValueError(f'Dashboard input is missing: {path}; run the full pipeline first')
        frame = pd.read_csv(path, encoding='utf-8-sig', index_col=index)
        if frame.empty:
            raise ValueError(f'Dashboard input is empty: {path}')
        return frame

    def age_index(frame):
        frame.index = frame.index.astype(str)
        if frame.index.has_duplicates or set(frame.index) != set(ages):
            raise ValueError("Dashboard age groups must match the eight configured Izzy series")
        return frame

    ages = [band.label for band in DEFAULT_AGES]
    age = age_index(read('izzy_by_age.csv', index='age_group'))
    topics = age_index(read('topics_by_age.csv', index='age_group'))
    gender = read('gender_comparison.csv', index='metric')[['female_mean', 'male_mean']].T
    gender.index = ['Женщины', 'Мужчины']
    words = read('words_by_gender.csv')
    summary = read('extended/aggression_lexical_markers_by_series.csv')
    miami = summary.loc[summary['dictionary'].eq('strict')].set_index('series_id').loc[
        ['miami-home', 'miami-lab']]
    barb = read('extended/barb_sanders_b_vs_b2.csv', index='metric').loc[list(EMOTIONS)]
    cooccurrence = read('extended/nrc_emotion_cooccurrence.csv')
    slopes = read('extended/izzy_anger_null_slopes.csv')['slope'].to_numpy(dtype=float)
    observed = read('extended/izzy_anger_observed_slope.csv')['observed_slope']
    if len(observed) != 1 or len(slopes) != 200 or not np.isfinite(observed.to_numpy(dtype=float)).all() or not np.isfinite(slopes).all():
        raise ValueError('Dashboard slope inputs must contain 200 finite simulation values and one observed value')
    namespace = {
        'AGES': ages,
        'EMOTIONS': list(EMOTIONS),
        'age_means': age,
        'topic_by_age': topics,
        'gender_means': gender,
        'ext': ext,
        'length_bins': read('extended/izzy_anger_by_age_and_length_bin.csv'),
        'null_slopes': slopes,
        'observed_slope': float(observed.iloc[0]),
        'plot_data': miami,
        'plot_b': barb,
        'mde_df': read('extended/minimum_detectable_difference.csv'),
        'common': words.nlargest(15, 'shared'),
        'female_words': words.nlargest(12, 'difference'),
        'male_words': words.nsmallest(12, 'difference'),
        'school_by_age': age_index(read('extended/school_topic_share_by_age.csv', index=0)),
        'cooc_tables': {series: frame for series, frame in cooccurrence.groupby('series_id')},
    }
    snapshot = snapshot_from_namespace(namespace)
    snapshot.update(source='dreambank.pipeline', corpus=corpus_id,
                    run_id=datetime.now(timezone.utc).isoformat())
    dashboard = build_dashboard(snapshot)
    charts = output / 'charts.json'
    dashboard_path = output / 'grafana' / 'dreambank.json'
    # A named temporary file defaults to 0600; Grafana runs as another UID.
    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_path.parent.chmod(0o755)
    write_json(charts, snapshot)
    write_json(dashboard_path, dashboard)
    logger.info('Dashboard export complete in %.2fs: %s; %s; %s data panels',
                time.monotonic() - started, charts, dashboard_path, len(snapshot['tables']))
    return charts, dashboard_path
