"""Prepare Compose mounts and publish technical metrics of the latest run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import time
import urllib.request

from dreambank.dashboard import SOURCE, raw_query
from dreambank.reporting import write_json

logger = logging.getLogger(__name__)
RUNTIME_UID = 'dreambank-runtime'


def system_info():
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return 'недоступно'

    cpu = next((line.split(':', 1)[1].strip() for line in read('/proc/cpuinfo').splitlines()
                if line.startswith('model name')), platform.machine())
    memory = next((int(line.split()[1]) / 1048576 for line in read('/proc/meminfo').splitlines()
                   if line.startswith('MemTotal:')), None)
    return {'cpu': cpu, 'logical_cpus': os.cpu_count(), 'host_ram_gib': memory,
            'python': platform.python_version(), 'platform': platform.platform(),
            'cpu_max': read('/sys/fs/cgroup/cpu.max'),
            'memory_max': read('/sys/fs/cgroup/memory.max'),
            'pipeline_sha256': hashlib.sha256(Path(__file__).with_name('pipeline.py').read_bytes()).hexdigest()}


def prepare_stack(html_root, output, uid, gid, archive=None):
    from dreambank.corpus import prepare

    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    # Docker creates missing bind directories as root. Only initialise the mount
    # directories; download and extraction run as the configured analysis user.
    for path in (html_root.parent, output, output / 'grafana'):
        path.mkdir(parents=True, exist_ok=True)
        if os.geteuid() == 0:
            os.chown(path, uid, gid)
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
    for path in (output / 'run.json', output / 'runtime-ready.json',
                 output / 'startup.json', output / 'grafana/runtime.json'):
        path.unlink(missing_ok=True)
    prepare(html_root, archive)
    write_json(output / 'startup.json', {'started_at': started_at,
               'prepare_seconds': time.monotonic() - started})


def build_runtime_dashboard(run, startup, ready_at):
    finished = datetime.fromisoformat(run['finished_at'])
    ready = datetime.fromisoformat(ready_at)
    metrics = {
        'run_id': run['run_id'], 'ready_at': ready_at,
        'analysis_seconds': run['duration_seconds'],
        'after_analysis_to_grafana_ready_seconds': max(0, (ready - finished).total_seconds()),
    }
    if startup and datetime.fromisoformat(startup['started_at']) <= datetime.fromisoformat(run['started_at']):
        metrics.update(prepare_seconds=startup['prepare_seconds'],
                       startup_to_ready_seconds=(ready - datetime.fromisoformat(startup['started_at'])).total_seconds())
    panels = []

    def text(title, content, y, height):
        panels.append({'id': len(panels) + 1, 'title': title, 'type': 'text',
                       'gridPos': {'x': 0, 'y': y, 'w': 24, 'h': height},
                       'options': {'mode': 'markdown', 'content': content}})

    def chart(title, kind, data, x, y, width, height):
        table = {'columns': ['Этап', 'Секунды'], 'types': ['string', 'number'], 'data': data}
        options = {'xField': 'Этап', 'showValue': 'always', 'orientation': 'vertical',
                   'legend': {'showLegend': False}, 'tooltip': {'mode': 'single'}}
        if kind == 'stat':
            options = {'reduceOptions': {'calcs': ['lastNotNull'], 'fields': '', 'values': False},
                       'textMode': 'value', 'graphMode': 'none', 'colorMode': 'value'}
        panels.append({'id': len(panels) + 1, 'title': title, 'type': kind,
                       'gridPos': {'x': x, 'y': y, 'w': width, 'h': height},
                       'datasource': SOURCE, 'targets': [raw_query(table)], 'options': options,
                       'fieldConfig': {'defaults': {'unit': 'suffix: с', 'decimals': 2}, 'overrides': []}})

    counts = run['counts']
    text('Последний успешный запуск',
         f"**run_id:** `{run['run_id']}` · **рабочих процессов:** {run['workers']}\n\n"
         f"{counts['series']} серий / {counts['records']} записей / {counts['unique_texts']} уникальных текстов. "
         "Данные — run.json, startup.json и проверка готовности Grafana. "
         "Время поднятия начинается внутри prepare: получение корпуса включено, сборка/загрузка образов "
         "и запуск контейнера prepare исключены. Открытие браузера и публикация этой панели исключены.", 0, 5)
    chart('Анализ внутри Python', 'stat', [['Анализ', run['duration_seconds']]], 0, 5, 8, 4)
    chart('После анализа до подтверждения Grafana ready', 'stat',
          [['Ожидание', metrics['after_analysis_to_grafana_ready_seconds']]], 8, 5, 8, 4)
    if 'startup_to_ready_seconds' in metrics:
        chart('От начала prepare до Grafana ready', 'stat',
              [['Поднятие', metrics['startup_to_ready_seconds']]], 16, 5, 8, 4)
    chart('Этапы последнего анализа', 'barchart', list(map(list, run['stages_seconds'].items())), 0, 9, 24, 10)
    system = run['system']
    ram = system['host_ram_gib']
    text('Инфраструктура и границы измерений',
         f"**CPU:** {system['cpu']} · **логических CPU:** {system['logical_cpus']} · "
         f"**RAM хоста, ГиБ:** {round(ram, 2) if ram is not None else 'недоступно'}\n\n"
         f"**Python:** {system['python']} · **система:** {system['platform']}\n\n"
         f"**cgroup cpu.max:** `{system['cpu_max']}` · **memory.max:** `{system['memory_max']}`\n\n"
         f"**SHA-256 pipeline.py:** `{system['pipeline_sha256']}`\n\n"
         "RAM хоста не является пиковым потреблением контейнера; CPU% не измеряется. "
         "Ожидание после анализа включает выход CLI, планирование Compose, запуск Grafana и healthcheck. "
         "При повторном расчёте с уже работающей Grafana это задержка подтверждения нового результата, "
         "а не новый старт сервера. Сумма этапов не включает импорт Python.", 19, 8)
    dashboard = {'uid': RUNTIME_UID, 'title': 'DreamBank · Последний запуск',
                 'description': f"Технические метрики; run_id: {run['run_id']}",
                 'schemaVersion': 41, 'tags': ['DreamBank', 'runtime'], 'editable': True,
                 'timepicker': {'hidden': True}, 'panels': panels,
                 'links': [{'title': 'Результаты анализа', 'type': 'link',
                            'url': '/d/dreambank-dreampoly', 'targetBlank': False}]}
    return metrics, dashboard


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def publish_latest(output, grafana_url):
    run = json.loads((output / 'run.json').read_text())
    health = fetch_json(grafana_url + '/api/health')
    if health.get('database') != 'ok':
        raise ValueError('Grafana database is not ready')
    startup_path = output / 'startup.json'
    startup = json.loads(startup_path.read_text()) if startup_path.exists() else None
    metrics, dashboard = build_runtime_dashboard(run, startup, datetime.now(timezone.utc).isoformat())
    write_json(output / 'runtime.json', metrics)
    write_json(output / 'grafana/runtime.json', dashboard)
    # File provisioning is asynchronous. Do not mark the product ready until
    # Grafana serves the exact panels for this run, rather than a stale dashboard.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        current = json.loads((output / 'run.json').read_text())
        if current['run_id'] != run['run_id']:
            raise ValueError('Analysis changed while publishing runtime metrics')
        try:
            served = fetch_json(grafana_url + '/api/dashboards/uid/' + RUNTIME_UID)
            if served['dashboard']['panels'] == dashboard['panels']:
                write_json(output / 'runtime-ready.json', {'run_id': run['run_id']})
                logger.info('Runtime dashboard ready; run_id=%s', run['run_id'])
                return run['run_id']
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError('Grafana did not provision the current runtime dashboard')


def watch(output, grafana_url):
    published = None
    while True:
        try:
            run = json.loads((output / 'run.json').read_text())
            if run['run_id'] != published:
                (output / 'runtime-ready.json').unlink(missing_ok=True)
                published = publish_latest(output, grafana_url)
        except (OSError, ValueError, TimeoutError) as error:
            (output / 'runtime-ready.json').unlink(missing_ok=True)
            logger.warning('Runtime dashboard is not ready: %s', error)
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'publish'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--html-root', type=Path, default=Path('/data/html'))
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--uid', type=int, default=1000)
    parser.add_argument('--gid', type=int, default=1000)
    parser.add_argument('--grafana-url', default='http://grafana:3000')
    args = parser.parse_args()
    if args.uid < 0 or args.gid < 0:
        parser.error('uid/gid must be nonnegative')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    if args.action == 'prepare':
        prepare_stack(args.html_root, args.output, args.uid, args.gid, args.archive)
    else:
        watch(args.output, args.grafana_url.rstrip('/'))


if __name__ == '__main__':
    main()
