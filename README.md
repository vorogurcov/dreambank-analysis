# DreamBank analysis

Анализ корпуса сновидений [DreamBank](https://dreambank.net/) (Adam Schneider, G. William Domhoff): лексика, эмоции, темы и статистическая устойчивость выводов.

Пайплайн проверяет фиксированный HTML-снимок, разбирает его в таблицы и выполняет 11 экспериментов. Один запуск сохраняет **CSV, Parquet, PNG и дашборд Grafana**. Ноутбук для этого не запускается. Grafana показывает агрегаты того же прогона и остаётся опциональной для расчётов.

```text
Фиксированный HTML → проверка SHA-256 → парсинг → 11 экспериментов
                                                   ├── CSV / Parquet
                                                   ├── PNG
                                                   └── charts.json → grafana/dreambank.json → Grafana
```

Корпус: **97 серий, 45 246 записей в сериях, 35 026 уникальных точных текстов**. Основа — архив Zenodo v2 плюс фиксированное локальное дополнение Hazel. Происхождение, расхождения счётчиков и ограничения лицензий — в [docs/DATA.md](docs/DATA.md). DreamBank указывает CC BY-NC-SA 4.0, Zenodo — CC BY 4.0; проект не перелицензирует чужие данные.

## Методы

| Раздел | Содержание |
|---|---|
| IzzyEmotionsByAge | NRC-эмоции и VADER-тональность по возрастам Izzy |
| IzzyLengthVocabulary | Длина записей и разнообразие словаря MATTR-50 |
| IzzyTopics | TF–IDF/NMF, восемь тем по возрастам |
| GenderComparison | College: Mann–Whitney, BH-поправка, размеры эффектов |
| WordsByGender | Частоты слов после стемминга |
| Aggression | Широкий/строгий словари, Miami home/lab, MDE и Fisher-power |
| LengthAnger | Пуассоновская модель с offset длины, HC3 и кластеры по блокам |
| IzzyStability | Устойчивость показателей внутри возрастных папок |
| Cooccurrence | Совместная встречаемость NRC с поправкой на длину, MH OR |
| BarbSanders | Половины `b`, сравнение `b` и `b2`, контроль профилей |
| NamesTopics | Влияние имён на темы Izzy |

Словарные показатели измеряют лексические маркеры. Они не определяют сюжет или переживания. Записи одного дневника зависимы; используются устойчивые ошибки и bootstrap по блокам. Выводы относятся к выбранным сериям, возраст не отделён от эпохи и стиля дневника.

Источник: Domhoff & Schneider (2008), [Studying dream content using the archive and search engine on DreamBank.net](https://doi.org/10.1016/j.concog.2008.06.010).

## Запуск с локальной Grafana

Нужны Docker Engine и Docker Compose. Для первой сборки нужны реестры образов и PyPI, для первой подготовки корпуса — Zenodo. Проверенная платформа — Linux amd64. Python 3.12.3 и зависимости из `uv.lock` устанавливаются в образе.

Из корня полученной копии проекта:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
mkdir -p data results/current
docker compose build analysis
docker compose --profile dashboard pull grafana
docker compose run --rm prepare
docker compose run --rm analysis
docker compose --profile dashboard up -d --wait grafana
```

Откройте **http://localhost:3000/d/dreambank-dreampoly**. Локальный просмотр доступен без регистрации и пароля, с правами Viewer. Порт привязан только к `127.0.0.1`; эта конфигурация предназначена для локальной демонстрации.

Дашборд создаётся в конце анализа. Grafana загружает его из файла и проверяет изменения каждые 5 секунд. Встроенный источник TestData используется для чтения сохранённых реальных агрегатов; случайные данные не генерируются. Набор панелей показывает выбранные показатели экспериментов, полный набор результатов остаётся в CSV/Parquet.

Результаты доступны на хосте в `results/current/` после удаления контейнера аналитики:

- `processed/` — три исходные таблицы в CSV и Parquet;
- основные CSV и `extended/` — результаты экспериментов, включая сохранённые симуляции;
- `figures/`, `figures/extended/` — 13 PNG;
- `charts.json` — агрегаты дашборда с версией корпуса и идентификатором прогона;
- `grafana/dreambank.json` — готовый дашборд с данными;
- `run.json` — сведения об успешно завершённом запуске.

Тексты сновидений и KWIC-аудит содержатся в локальных таблицах. Перед распространением результатов проверьте их содержимое и условия использования данных. Дашборд содержит только агрегаты.

## Повторный запуск и настройки

```bash
# Повторный расчёт обновляет CSV, PNG и дашборд одного прогона.
docker compose run --rm analysis
# Если Grafana уже запущена, новый файл подхватится автоматически.
```

Подготовку `prepare` повторять не требуется. При повторном вызове она проверяет существующий корпус без скачивания. Аналитика работает с `network_mode: none` и входом только для чтения. Ошибка целостности, отсутствующий вход или запрет записи завершают запуск с ненулевым кодом.

Настройки перед командами Compose:

```bash
export DREAMBANK_WORKERS=2                 # положительное число, максимум 11 рабочих процессов
export DREAMBANK_DATA_DIR="$PWD/data"     # здесь находится html/
export DREAMBANK_RESULTS_DIR="$PWD/results/demo-2"
export GRAFANA_PORT=3001                   # если 3000 занят
mkdir -p "$DREAMBANK_RESULTS_DIR"
docker compose run --rm analysis
docker compose --profile dashboard up -d --wait grafana
```

При смене каталога результатов команда `up -d --wait grafana` пересоздаст контейнер с новым подключением. Для сохранения истории используйте отдельный каталог на каждый запуск. Повторный запуск в прежний каталог перезаписывает результаты; одновременная запись двух анализов в один каталог не поддерживается. Дашборд в браузере может потребовать перезагрузки после обновления файла.

Остановить Grafana, сохранив её локальное состояние и все файлы результатов:

```bash
docker compose --profile dashboard down
```

## Запуск без Grafana и автономная демонстрация

Для файлов достаточно `docker compose run --rm analysis`; Grafana не запускается. Первый раз выполните сборку и подготовку данных, как описано выше. Экспорт JSON создаётся вместе с остальными результатами без сетевых запросов и без доступа к Grafana.

Для защиты заранее скачайте оба образа и подготовьте данные. Анализ и дашборд используют локальные файлы. На другой компьютер той же архитектуры можно перенести образы, исходники с Compose/provisioning, `data/` и `results/`:

```bash
docker save dreambank:coursework grafana/grafana:13.3.0 -o dreambank-images.tar
# На другом компьютере:
docker load -i dreambank-images.tar
```

Для автономной подготовки HTML из заранее сохранённого архива Zenodo:

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/data" dreambank:coursework \
  python -m dreambank.corpus --html-root /data/offline-html --archive /data/dreambank.tar.xz
```

## Локальный запуск и тесты

Нужны Python 3.12.3 и uv. Из корня проекта:

```bash
uv sync --locked
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m dreambank.corpus \
  --html-root notebooks/data/raw/html
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m dreambank \
  --html-root notebooks/data/raw/html --output results/local --workers 2
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

Эталоны входят в `tests/reference/`; для тестов нужен подготовленный HTML. Отсутствие данных является ошибкой. `notebooks/DreamPoly.ipynb` сохраняет исследовательский вариант; `grafana/refresh.py` остаётся отдельным совместимым путём экспорта ноутбука, для основного запуска не требуется.
