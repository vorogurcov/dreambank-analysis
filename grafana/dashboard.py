"""Optional API publisher; dashboard generation lives in the installed package."""
import base64
from getpass import getpass
import json
from pathlib import Path
import os
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from dreambank.dashboard import (DASH_UID, SOURCE, build_dashboard, override, panel_options, raw_query)

ROOT = "http://localhost:3000"


def publish(path: Path):
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    dashboard = build_dashboard(snapshot)
    token = os.environ.get("GRAFANA_TOKEN")
    if token:
        authorization = f"Bearer {token}"
    else:
        username = os.environ.get("GRAFANA_USER", "admin")
        password = os.environ.get("GRAFANA_PASSWORD")
        if password is None:
            password = getpass(f"Пароль Grafana ({username}): ")
        encoded = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        authorization = f"Basic {encoded}"

    opener = build_opener(ProxyHandler({}))

    def request(route, method="GET", payload=None, missing_ok=False):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") if payload else None
        req = Request(ROOT + route, data=body, method=method, headers={"Content-Type": "application/json"})
        req.add_unredirected_header("Authorization", authorization)
        try:
            with opener.open(req, timeout=25) as response:
                return json.load(response)
        except HTTPError as error:
            if missing_ok and error.code == 404:
                return None
            details = error.read().decode("utf-8", errors="replace")
            raise SystemExit(f"Grafana HTTP {error.code}: {details}") from error
        except URLError as error:
            raise SystemExit(f"Grafana недоступна по адресу {ROOT}: {error.reason}") from error

    source_route = f"/api/datasources/uid/{SOURCE['uid']}"
    existing_source = request(source_route, missing_ok=True)
    if existing_source is None:
        request("/api/datasources", "POST", {**SOURCE, "name": "DreamPoly · Данные ноутбука",
                                             "isDefault": False, "access": "proxy"})
    elif existing_source["type"] != SOURCE["type"]:
        raise SystemExit(f"Другой источник уже использует идентификатор {SOURCE['uid']}.")

    collection = "/apis/dashboard.grafana.app/v1/namespaces/default/dashboards"
    route = f"{collection}/{DASH_UID}"
    resource = {"apiVersion": "dashboard.grafana.app/v1", "kind": "Dashboard",
                "metadata": {"name": DASH_UID}, "spec": dashboard}
    previous = request(route, missing_ok=True)
    if previous is None:
        request(collection, "POST", resource)
    else:
        resource["metadata"] = previous["metadata"]
        request(route, "PUT", resource)
    saved = request(route)
    expected = [(panel["id"], panel.get("targets")) for panel in dashboard["panels"]]
    actual = [(panel["id"], panel.get("targets")) for panel in saved["spec"]["panels"]]
    if actual != expected:
        raise SystemExit("Grafana вернула неполный дашборд или изменила данные панелей.")
    return ROOT + request(f"/api/dashboards/uid/{DASH_UID}")["meta"]["url"]
