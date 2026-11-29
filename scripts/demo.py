"""Локальный демо-запуск одной командой: backend + демо-worker + frontend.

ВАЖНО: это демонстрация интерфейса и цепочки "загрузка -> очередь -> отчёт".
Видео НЕ анализируется, строки отчёта генерируются случайно (синтетические данные).

    pip install -r backend/requirements.txt
    npm ci --prefix frontend
    python scripts/demo.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="ShelfVision local demo (synthetic results)")
    parser.add_argument("--backend-port", type=int, default=8765)
    parser.add_argument("--frontend-port", type=int, default=5174)
    args = parser.parse_args()

    node = shutil.which("node")
    vite = ROOT / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"
    if not node or not vite.exists():
        print("Frontend dependencies are missing. Run: npm ci --prefix frontend")
        return 1

    backend_url = f"http://127.0.0.1:{args.backend_port}"
    frontend_url = f"http://localhost:{args.frontend_port}"

    with tempfile.TemporaryDirectory(prefix="shelfvision-demo-", ignore_cleanup_errors=True) as tmp:
        empty_samples = Path(tmp) / "samples"
        empty_samples.mkdir()

        env = dict(os.environ)
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
                "LENTA_STORAGE_DIR": str(Path(tmp) / "storage"),
                # Пустой каталог: демо не подставляет файлы из backend/sample_data.
                "LENTA_SAMPLE_DATA_DIR": str(empty_samples),
                "LENTA_USE_CV_DETECTOR": "0",
                # Демо всегда локальное и никогда не подключается к развёрнутому backend.
                "BACKEND_URL": backend_url,
                "WORKER_TOKEN": "",
                "POLL_INTERVAL_SECONDS": "1",
                "CORS_ORIGINS": f"{frontend_url},http://127.0.0.1:{args.frontend_port}",
                "VITE_API_URL": backend_url,
            }
        )

        commands = [
            (
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                 "--port", str(args.backend_port)],
                ROOT / "backend",
            ),
            ([sys.executable, str(ROOT / "worker" / "worker.py")], ROOT),
            (
                [node, str(vite), "--host", "127.0.0.1", "--port", str(args.frontend_port), "--strictPort"],
                ROOT / "frontend",
            ),
        ]

        processes: list[subprocess.Popen] = []
        try:
            for command, cwd in commands:
                processes.append(subprocess.Popen(command, cwd=cwd, env=env))

            print(f"\nDEMO (synthetic results): {frontend_url}  API docs: {backend_url}/docs")
            print("Press Ctrl+C to stop.\n", flush=True)

            while all(process.poll() is None for process in processes):
                time.sleep(0.5)
            print("One of the processes exited, stopping the demo.")
            return 1
        except KeyboardInterrupt:
            return 0
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
