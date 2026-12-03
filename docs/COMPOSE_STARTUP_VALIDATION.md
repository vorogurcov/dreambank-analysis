# Единый запуск Compose

Проверено 02.12.2026 из корня проекта, ветка `feat/docker-containerization`.

```bash
docker compose --profile dashboard up --build -d --wait
```

Compose создаёт каталоги и выполняет `prepare → analysis → Grafana → dashboard-metrics`.
Подготовка инициализирует владельца подключённых каталогов от root, затем сбрасывает права
до UID/GID аналитики. Анализ работает без сети, `/data` подключён только для чтения.
Сервис технических метрик читает файлы и API Grafana, без Docker socket.

## Проверки

| Проверка | Результат |
|---|---|
| `docker compose --profile dashboard config -q`; `git diff --check` | PASS |
| Полный unittest из корня с `.venv`, вне песочницы | PASS, 35 тестов / 96,825 с |
| Первый запуск с отсутствующими каталогами данных и результатов | PASS, корпус получен из Zenodo, SHA-256 и 292 файла проверены, оба сервиса дашбордов healthy |
| Повреждённый снимок | PASS, prepare завершился с ошибкой; analysis, Grafana и metrics не запустились |
| Повторный `docker compose run --rm analysis` | PASS, новый run_id и оба дашборда; Grafana не перезапускалась |
| API и браузер | PASS, все 20 аналитических и 6 технических панелей; JSON совпадает с файлами, JS-ошибок нет |
| Согласованность метрик | PASS, run_id одинаков в run.json, runtime.json и маркере готовности; времена и SHA-256 pipeline.py проверены |
| Сравнение с измеренным ранее вариантом | PASS, 32 CSV с atol=rtol=1e-8, 3 Parquet по значениям, 13 PNG по SHA-256 |

Команда unittest:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

Онлайн-проверка выполнена отдельным проектом `dreambank-compose-clean` с
`DREAMBANK_DATA_DIR=/tmp/dreambank-compose-clean-data`,
`DREAMBANK_RESULTS_DIR=/tmp/dreambank-compose-clean-results`, `GRAFANA_PORT=3310`.
Данные в эти каталоги вручную не копировались. Использовался кеш образов и зависимостей;
повторная загрузка всего реестра без кеша отдельно не проверялась.

При проверке исходный web-download Zenodo несколько раз отдавал архив с неверной SHA-256.
Проверка SHA-256 блокировала его использование. Загрузчик получил ограничение в три
попытки и поддержку продолжения HTTP Range с проверкой Content-Range; ответ 200
на Range перезаписывает частичный файл. Источник переведён на официальный URL content
из API той же записи Zenodo. Размер 8 319 932 байта подтверждён метаданными Zenodo;
ожидаемый SHA-256, файлы корпуса, выборки и дедупликация не менялись.
В финальной онлайн-проверке первая передача не прошла SHA-256, следующая завершила получение
проверенного корпуса. Тесты покрывают повтор, продолжение, игнорирование Range
сервером и исчерпание попыток без частичного снимка.

В этом запуске prepare занял 269,874 с, pipeline — 39,686 с, подтверждение готовности
Grafana после анализа — 22,328 с. От начала prepare до готовности — 342,896 с.
Это один функциональный запуск на общем хосте, не новый бенчмарк ускорения.
Сборка/загрузка образов и запуск контейнера prepare не входят в этот таймер.
При повторном анализе ожидание Grafana не означает новый старт сервера.

Локальные журналы: `.work/compose-startup-unittest.log`,
`.work/compose-startup-warm.log`, `.work/compose-startup-repeat.log`,
`.work/compose-startup-invalid.log`, `.work/compose-startup-clean-api.log`,
`.work/compose-startup-clean-browser.log`.

Изменены `compose.yaml`, `README.md`, `src/dreambank/pipeline.py`,
`src/dreambank/corpus.py`, `src/dreambank/resources/corpus.json`;
добавлены `src/dreambank/runtime.py`, `tests/test_runtime.py` и тест загрузки
в `tests/test_distribution.py`. Аналитические методы и зависимости не менялись.
На этапе описанных проверок 02.12.2026 коммиты, push, публикация и изменения
посторонних контейнеров не выполнялись.

Перед публикацией 03.12.2026 полный unittest повторён из корня с локальной `.venv`:
PASS, 35 тестов / 91,338 с. `docker compose --profile dashboard config -q` и
`git diff --check` также прошли. Журнал: `.work/pre-push-unittest.log`.
