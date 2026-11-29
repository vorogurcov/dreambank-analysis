# Единый пайплайн анализа и Grafana

Проверено 29 ноября 2026 года в `/home/lavvvr/Study/dreambank-analysis`, существующая ветка `feat/docker-containerization`. Ранее сделанная фиксация корпуса и Docker-поставка сохранены. Этот этап добавляет получение дашборда из того же прогона, что создаёт CSV/Parquet/PNG. Ни ноутбук, ни аналитические методы при экспорте повторно не выполняются.

## Что изменено

- `src/dreambank/reporting.py`: чтение готовых CSV, существующие преобразования агрегатов, атомарная запись `charts.json` и `grafana/dreambank.json`. Записаны версия корпуса и UTC-идентификатор прогона; JSON доступен отдельному UID Grafana (0644, каталог 0755).
- `src/dreambank/dashboard.py`: перенесено существующее оформление 20 панелей. В описание добавлено происхождение данных и идентификатор прогона.
- `src/dreambank/analytics/extended_pipeline.py`: сохранены уже вычислявшиеся 200 нулевых наклонов и наблюдаемый наклон в двух дополнительных CSV. Вычисления не изменены.
- `src/dreambank/pipeline.py`: экспорт после завершения всех экспериментов; общий `run_id` и путь дашборда в `run.json`, логи этапа экспорта.
- `grafana/dashboard.py`, `grafana/export_notebook.py`: совместимые адаптеры прежних функций; ручной путь через ноутбук сохранён.
- `compose.yaml`, `grafana/provisioning/{datasources,dashboards}/dreambank.yaml`: отдельная подготовка данных, автономный контейнер аналитики и опциональная Grafana 13.3.0 с автоматической загрузкой JSON. Аналитика без сети, данные только для чтения. Grafana доступна только через `127.0.0.1`, анонимный Viewer, без внешнего аккаунта; штатные обновления/телеметрия/предустановка плагинов отключены. Healthcheck и `up --wait` ожидают готовности сервера. Встроенный TestData декодирует реальные сохранённые frames; случайные данные не создаются.
- `Dockerfile`: зависимости выделены в кешируемый слой, установка по неизменённому `uv.lock`.
- `tests/test_reporting.py`, `tests/test_dreambank.py`: преобразования и значения, фильтры и единицы, top15/top12, симуляции, отрицательные сценарии, атомарность/права, совместимость адаптеров и связка метаданных полного прогона.
- `README.md`: только описание проекта, методы и инструкции запуска, повторного расчёта, просмотра, настроек, остановки, автономного переноса и тестов. История правок и протокол проверки находятся здесь.

## Команды и результаты

Все Python-проверки проекта выполнялись из корня с локальной `.venv`, Python 3.12.3, вне файловой песочницы Codex. Playwright установлен отдельно во временное окружение uv для проверки браузера; зависимостей проекта не добавлено.

| Команда / проверка | Статус |
|---|---|
| `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_reporting.py` | PASS, 6 тестов; независимо повторено ревьюером |
| `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` | PASS, финальный запуск 29 тестов / 104,684 с; `.work/grafana-unittest-final.log` |
| `docker compose config -q` | PASS |
| `docker compose build analysis` | PASS; `.work/grafana-analysis-build.log` |
| `docker compose --profile dashboard pull grafana` | PASS; `.work/grafana-compose-pull.log` |
| `docker build -t dreambank:coursework .work/grafana-clean-kit` | PASS, финальный образ из чистого комплекта; `.work/grafana-build-final.log` |
| `LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)" docker compose run --rm prepare` | PASS, чистое получение в `data/html`; `.work/grafana-prepare.log` |
| Та же команда подготовки повторно | PASS, проверка снимка без скачивания; `.work/grafana-prepare-repeat.log` |
| `LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)" docker compose run --rm analysis` | PASS, полный первый прогон; `.work/grafana-analysis-run1.log` |
| `docker compose --profile dashboard up -d --wait grafana` | PASS, Healthy, localhost:3000; `.work/grafana-start-ready.log` |
| `OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python .work/compare_grafana.py` | PASS, исходные таблицы и все графики; `.work/grafana-comparison.log` |
| `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python .work/check_grafana.py` | PASS, обслуживаемый дашборд и все 20 frames точно равны экспортированному JSON; `.work/grafana-frames1.log` |
| `uv run --no-project --python .venv/bin/python --with playwright python .work/check_grafana_ui_all.py` | PASS, все 20 панелей последовательно прокручены и отрисованы, без JS-ошибок, No data или внешних запросов браузера; `.work/grafana-ui-all.log` |
| `git diff --check`; `git diff --exit-code -- pyproject.toml uv.lock` | PASS |

Чистый комплект создан из `git ls-files` и `git ls-files --others --exclude-standard`; он не содержит локального HTML, результатов и `.venv`. Проверенный финальный образ аналитики: `sha256:eaa6de6cb2db3e9c71ea87b7a127be23543d646f910f0abd9808dd6a5a666fa9`. Grafana 13.3.0: `grafana/grafana@sha256:488984b716c0862639f91a698adbe2862677a5a07bad42da5f03f3030883b205`. Реальный контейнер аналитики проверен ревьюером: UID/GID 1000:1000, `network=none`, `/data` readonly, `/results` writable. Grafana работает от штатного UID472; доступ к файлам проверен реальным запуском.

Помощники в `.work/` и их журналы — локальные материалы аудита. Обычный запуск не зависит от этих помощников и описан целиком в README.

## Сохранность результатов

Сравнение выполнено с полным запуском исходного CLI до изменений: `src/dreambank/results/29_11_2026_20_50/`. Все исходные **30 CSV и 3 Parquet** сравнены целиком через `pandas.testing.assert_frame_equal`, `rtol=1e-8`, `atol=1e-8`. Нормализован только исторический префикс `source_file`, описанный в DATA.md. Все исходные **13 PNG совпали побайтно**.

Новые артефакты: два CSV сохранённых симуляций, `charts.json`, `grafana/dreambank.json`; `run.json` расширен метаданными. Итого полный прогон даёт **32 CSV, 3 Parquet, 13 PNG**, JSON агрегатов, JSON дашборда и метаданные успеха. В дашборд попадают только агрегаты и слова с частотами, без текстов сновидений.

## Независимое ревью и исправления

Реализацию экспорта выполнил один субагент; другой субагент независимо прочитал фактический diff, исходные требования, тесты и журналы. Ревьюер подтвердил неизменность алгоритмов построения панелей и преобразований, самостоятельно повторил тесты, проверил mounts/network/UID и содержимое обслуживаемого дашборда.

Исправлены замечания:

1. Чистая установка должна скачивать Grafana: добавлена явная команда `compose pull`, политика `missing` позволяет также запуск из заранее загруженного образа.
2. Все три JSON связываются одним `run_id`; добавлена проверка в полном тесте пайплайна.
3. Mount разделён на каталоги `datasources/` и `dashboards/`, чтобы сохранить штатные provisioning-каталоги образа.
4. Браузерная проверка расширена с первого экрана до всех 20 панелей с прокруткой, проверкой наличия таблиц/графиков и ошибок.

При runtime-проверке найдены и разобраны два промежуточных неуспеха:

- **FAIL → исправлено:** Docker 29 не публиковал localhost-порт для сети `internal: true`. Grafana переведена на обычную Compose bridge-сеть с сохранением привязки только к `127.0.0.1`. Изоляция аналитики `network_mode: none` сохранена. Исходный браузерный отказ соединения устранён; последующие проверки проходят. Наблюдавшаяся гонка старта также закрыта healthcheck и `up --wait`.
- **Неподходящая проверка → заменена:** прямой `POST /api/ds/query` для `raw_frame` вызывает 500 в Grafana 13.3.0, поскольку этот сценарий исполняется во frontend, а backend-handler отсутствует. Это подтверждено [официальным исходным кодом](https://github.com/grafana/grafana/blob/v13.3.0/pkg/tsdb/grafana-testdata-datasource/scenarios.go). Правильная проверка — равенство обслуживаемых frames и реальное отображение всех панелей браузером; обе выполнены. Тип данных и панели ради прохождения неподходящего backend-теста не заменялись.

## Ограничения

История происхождения Hazel и расхождение лицензий остаются описанными в DATA.md. Перенос на другую архитектуру и фактический `docker save/load` на другом компьютере — NOT RUN. Ручная публикация через старый API-скрипт и полный повтор ноутбука — NOT RUN; основной сценарий их не использует. Конфигурация анонимного Viewer предназначена для локального просмотра и публикует порт только на loopback.

Коммиты, push, публикация образов, изменения GitHub/Miro и внешнее развёртывание не выполнялись. Локальная Grafana запущена для просмотра результатов.

## Повторный расчёт и окончательная сверка

**PASS** — повторена команда `LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)" docker compose run --rm analysis` при работающей Grafana. Журнал `.work/grafana-analysis-run2.log`. Новый `run_id`: `2026-11-29T18:30:30.823305+00:00`; первый: `2026-11-29T18:25:51.457169+00:00`.

**PASS** — повторный `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python .work/check_grafana.py` подтвердил, что обслуживаемая Grafana версия содержит новый идентификатор и все 20 frames равны новому файлу. Журнал `.work/grafana-frames2.log`. Контейнер Grafana стартовал `2026-11-29T18:28:25.532738112Z`, до второго расчёта: обновление произошло через file provisioning без перезапуска сервера.

**PASS** — повторное сравнение файлов `.work/compare_grafana.py`: исходные 30 CSV/3 Parquet соответствуют, все 13 PNG снова побайтно равны исходной реализации. Журнал `.work/grafana-comparison-repeat.log`.

**PASS** — браузерная проверка повторена после обновления, все 20 панелей отрисованы без ошибок и внешних запросов. Журнал `.work/grafana-ui-repeat.log`. Снимки первого экрана, словарных графиков и школьной темы/трёх MDE-графиков: `.work/grafana-panel-group-{0,9,19}.png`; просмотрены основным агентом и независимым ревьюером.

Итоговое независимое заключение после повторного прогона: существенных незакрытых замечаний нет. **PASS** — побайтная сверка 37 файлов сборки и Compose с чистым комплектом; **PASS** — проверка diff на посторонние результаты и типичные форматы секретов (32 изменённых/новых файла, без вывода содержимого совпадений). `pyproject.toml` и `uv.lock` не менялись. Обязательных блокеров нет.
