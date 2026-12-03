"""Run the system on the local HTML snapshot and write a timestamped result folder."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import argparse
import json
import time
import tempfile
import os
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from dreambank.analytics import (
    GenderComparison,
    GenderConfig,
    IzzyAgeConfig,
    IzzyEmotionsByAge,
    IzzyLengthVocabulary,
    IzzyTopics,
    IzzyTopicsConfig,
    WordsByGender,
    WordsByGenderConfig,
)

from dreambank.analytics.extended_pipeline import (
    run_aggression,
    run_barb_sanders,
    run_cooccurrence,
    run_izzy_stability,
    run_length_anger,
    run_names_topics,
)
from dreambank.parsing import ParsedArchive, parse_html, read_archive, write_tables
from dreambank.scraping.scraper import default_html_root

logger = logging.getLogger()
SPB = ZoneInfo("Europe/Moscow")
_EXPERIMENTS = (
    ("IzzyEmotionsByAge", "эмоции по возрасту"),
    ("IzzyLengthVocabulary", "длина и словарь"),
    ("IzzyTopics", "темы"),
    ("GenderComparison", "сравнение по полу"),
    ("WordsByGender", "слова по полу"),
    ("Aggression", "маркеры агрессии, Miami, MDE"),
    ("LengthAnger", "длина и лексика гнева"),
    ("IzzyStability", "устойчивость половин Izzy"),
    ("Cooccurrence", "совместная встречаемость эмоций"),
    ("BarbSanders", "Barb Sanders: половины и b vs b2"),
    ("NamesTopics", "имена и темы"),
)

def results_root() -> Path:
    return Path(__file__).resolve().parent / "results"


def default_output_dir() -> Path:
    """``src/dreambank/results/DD_MM_YYYY_HH_MM`` in Saint Petersburg time."""
    stamp = datetime.now(SPB).strftime("%d_%m_%Y_%H_%M")
    return results_root() / stamp


@dataclass(frozen=True)
class PipelineConfig:
    """Local snapshot in, a new timestamped folder under ``src/dreambank/results`` out."""

    html_root: Path = field(default_factory=default_html_root)
    output: Path = field(default_factory=default_output_dir)
    workers: int = 1

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError("workers must be positive")


def run(config: PipelineConfig | None = None) -> ParsedArchive:
    """Parse the snapshot and write the same tables and figures as the notebook."""
    from dreambank.corpus import verify

    settings = config if config is not None else PipelineConfig()
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    durations = {}
    stage = time.monotonic()
    snapshot = verify(settings.html_root)
    durations['Проверка SHA-256'] = time.monotonic() - stage
    logger.info("Corpus %s; input=%s output=%s workers=%s", snapshot["id"], settings.html_root, settings.output, settings.workers)
    output = Path(settings.output)
    html = Path(settings.html_root).resolve()
    if output.resolve() == html or html in output.resolve().parents:
        raise ValueError("Output directory must be outside the fixed HTML snapshot")
    workers = min(len(_EXPERIMENTS), settings.workers)
    logger.info("Effective worker count: %s", workers)
    figures = output / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (output / "run.json").unlink(missing_ok=True)
    (output / "runtime-ready.json").unlink(missing_ok=True)

    # Probe actual write permission before doing expensive calculations.
    with tempfile.TemporaryFile(dir=output):
        pass
    logger.info("Starting HTML parsing")
    stage = time.monotonic()
    archive = parse_html(settings.html_root)
    durations['Парсинг HTML'] = time.monotonic() - stage
    counts = {"series": len(archive.series), "records": len(archive.dreams), "unique_texts": len(archive.unique_dreams)}
    if counts != snapshot["counts"]:
        raise ValueError(f"Parsed counts differ from fixed snapshot: {counts}")
    logger.info("HTML parsing completed in %.2fs", time.monotonic() - stage)
    logger.info(
        "Собрал информацию из %s: %s серий, %s записей, %s уникальных текстов",
        settings.html_root,
        len(archive.series),
        len(archive.dreams),
        len(archive.unique_dreams),
    )
    stage = time.monotonic()
    processed = output / "processed"
    write_tables(archive, processed)
    durations['Экспорт таблиц'] = time.monotonic() - stage
    logger.info("Обработал архив: %s", processed)
    logger.info("Table export completed in %.2fs", time.monotonic() - stage)
    stage = time.monotonic()
    _run_experiments(processed, output, figures, workers)
    durations['Пул экспериментов'] = time.monotonic() - stage
    from dreambank.reporting import export_results

    stage = time.monotonic()
    logger.info("Exporting Grafana dashboard from completed analysis results")
    charts, dashboard = export_results(output, snapshot["id"])
    run_id = json.loads(charts.read_text())["run_id"]
    logger.info("Dashboard export completed in %.2fs: %s", time.monotonic() - stage, output / "grafana")
    durations['Экспорт дашборда'] = time.monotonic() - stage
    from dreambank.runtime import system_info
    from dreambank.reporting import write_json

    write_json(output / "run.json", {
        "run_id": run_id, "corpus": snapshot["id"], "counts": counts,
        "workers": workers, "dashboard": str(dashboard.relative_to(output)),
        "duration_seconds": time.monotonic() - started,
        "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
        "stages_seconds": durations, "system": system_info(),
    })
    logger.info("Записал результаты: %s", output)
    return archive


def _run_experiments(processed: Path, output: Path, figures: Path, workers: int) -> None:
    workers = min(len(_EXPERIMENTS), workers)
    if workers == 1:
        archive = read_archive(processed)
        for name, detail in _EXPERIMENTS:
            logger.info("Запустил эксперимент %s: %s", name, detail)
            stage = time.monotonic()
            _execute(name, archive, output, figures)
            logger.info("Закончил эксперимент %s in %.2fs", name, time.monotonic() - stage)
        return
    logger.info("Считаю эксперименты параллельно, процессов: %s", workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = {}
        for name, detail in _EXPERIMENTS:
            logger.info("Запустил эксперимент %s: %s", name, detail)
            running[pool.submit(_run_experiment, name, processed, output, figures)] = name
        for finished in as_completed(running):
            finished.result()
            logger.info("Закончил эксперимент %s", running[finished])


def _run_experiment(name: str, processed: Path, output: Path, figures: Path) -> str:
    import matplotlib

    matplotlib.use("Agg", force=True)
    started = time.monotonic()
    _execute(name, read_archive(processed), Path(output), Path(figures))
    logger.info("Experiment %s duration %.2fs", name, time.monotonic() - started)
    return name


def _execute(name: str, archive: ParsedArchive, output: Path, figures: Path) -> None:
    if name == "IzzyEmotionsByAge":
        emotions = IzzyEmotionsByAge(IzzyAgeConfig(figure_path=figures / "01_emotions_by_age.png"))
        emotions.prepare(archive)
        emotions.analyze()
        emotions.to_csv(output / "izzy_by_age.csv")
        _close(emotions.plot())
        return
    if name == "IzzyLengthVocabulary":
        length = IzzyLengthVocabulary(IzzyAgeConfig(figure_path=figures / "02_length_vocabulary.png"))
        length.prepare(archive)
        length.analyze()
        _close(length.plot())
        return
    if name == "IzzyTopics":
        topics = IzzyTopics(IzzyTopicsConfig(figure_path=figures / "03_topics_by_age.png"))
        topics.prepare(archive)
        topics.analyze()
        topics.to_csv(output / "topics_by_age.csv")
        topics.get_results().terms.to_csv(output / "topic_terms.csv", index=False, encoding="utf-8-sig")
        _close(topics.plot())
        return
    if name == "GenderComparison":
        gender = GenderComparison(GenderConfig(figure_path=figures / "04_gender_metrics.png"))
        gender.prepare(archive)
        gender.analyze()
        gender.to_csv(output / "gender_comparison.csv")
        _close(gender.plot())
        return
    if name == "WordsByGender":
        words = WordsByGender(WordsByGenderConfig(figure_path=figures / "05_words_by_gender.png"))
        words.prepare(archive)
        words.analyze()
        words.to_csv(output / "words_by_gender.csv")
        _close(words.plot())
        return
    if name == "Aggression":
        run_aggression(archive, output, figures)
        return
    if name == "LengthAnger":
        run_length_anger(archive, output, figures)
        return
    if name == "IzzyStability":
        run_izzy_stability(archive, output, figures)
        return
    if name == "Cooccurrence":
        run_cooccurrence(archive, output, figures)
        return
    if name == "BarbSanders":
        run_barb_sanders(archive, output, figures)
        return
    if name == "NamesTopics":
        run_names_topics(archive, output, figures)
        return
    raise ValueError(f"Unknown experiment: {name}")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html-root", type=Path, default=default_html_root())
    parser.add_argument("--output", type=Path, default=default_output_dir())
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        run(PipelineConfig(html_root=args.html_root, output=args.output, workers=args.workers))
    except Exception:
        logger.exception("Analysis failed: input=%s output=%s workers=%s", args.html_root, args.output, args.workers)
        raise SystemExit(1)


def _close(figure: object) -> None:
    import matplotlib.pyplot as plt

    plt.close(figure)
