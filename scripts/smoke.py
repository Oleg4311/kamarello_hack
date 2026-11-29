"""Проверка запущенного ДЕМО: загрузка синтетического файла -> очередь -> CSV/XLSX.

Только стандартная библиотека. Не запускайте против развёрнутого backend:
скрипт создаёт задачу, поэтому принимает лишь локальные адреса.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from urllib.parse import urlsplit

LOCAL_HOSTS = {"localhost", "127.0.0.1"}
# Системные прокси не должны перехватывать запросы к localhost.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(url: str, data: bytes | None = None, headers: dict | None = None) -> bytes:
    with OPENER.open(urllib.request.Request(url, data=data, headers=headers or {}), timeout=30) as response:
        return response.read()


def wait_for(url: str, deadline: float) -> bytes:
    while True:
        try:
            return fetch(url)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.time() > deadline:
                raise
            time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local demo smoke test")
    parser.add_argument("--backend", default="http://localhost:8765")
    parser.add_argument("--frontend", default="http://localhost:5174")
    args = parser.parse_args()
    for url in (args.backend, args.frontend):
        if urlsplit(url).hostname not in LOCAL_HOSTS:
            parser.error(f"only local addresses are allowed: {url}")

    deadline = time.time() + 120
    wait_for(f"{args.backend}/api/health", deadline)
    assert b'id="root"' in wait_for(args.frontend, deadline), "frontend page is unexpected"

    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="synthetic-smoke.mp4"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
        "synthetic bytes, not a video\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    created = json.loads(
        fetch(f"{args.backend}/api/jobs", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    )
    job_url = f"{args.backend}/api/jobs/{created['job_id']}"

    while True:
        job = json.loads(fetch(job_url))
        if job["status"] in {"done", "failed"}:
            break
        assert time.time() < deadline, f"job is stuck in {job['status']}"
        time.sleep(1)

    assert job["status"] == "done", job
    assert job["metrics"]["mode"] == "generated-mock-adapter", job["metrics"]
    csv_text = fetch(f"{args.backend}{job['csv_url']}").decode("utf-8-sig")
    assert csv_text.startswith("filename,product_name,"), csv_text[:80]
    assert fetch(f"{args.backend}{job['xlsx_url']}").startswith(b"PK"), "xlsx is unexpected"
    print(f"OK: demo job done, {job['rows_count']} synthetic rows, CSV and XLSX downloaded")


if __name__ == "__main__":
    main()
