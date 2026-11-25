"""Background imports: one worker thread runs them one at a time (each takes minutes of CPU), and each job keeps its
state in <root>/<job id>/job.json so the backend can ask how far it got and fetch the result when it is done."""
from __future__ import annotations

import json
import queue
import re
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

from .paper import PaperError

JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

Worker = Callable[[Path, Path, Path, int | None, Callable[[str, int, str], None]], Path]


class JobQueue:
    def __init__(self, root: str | Path, worker: Worker):
        self.root = Path(root)
        self.worker = worker
        self._queue: queue.Queue[str] = queue.Queue()
        self._live: set[str] = set()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def folder(self, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id or ""):
            raise ValueError("Mã job không hợp lệ.")
        return self.root / job_id

    def _write(self, job_id: str, **state) -> dict:
        path = self.folder(job_id) / "job.json"
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"id": job_id}
        current.update(state, updated=time.time())
        path.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
        return current

    def submit(self, job_id: str, pdf: Path, audio: Path, level: int | None) -> dict:
        """pdf and audio must already sit in the job's folder (see folder())."""
        state = self._write(job_id, status="queued", step="queued", progress=0, message="Đang chờ đến lượt",
                            level=level, pdf=pdf.name, audio=audio.name, error=None)
        with self._lock:
            self._live.add(job_id)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="mocktest-jobs", daemon=True)
                self._thread.start()
        self._queue.put(job_id)
        return state

    def status(self, job_id: str) -> dict | None:
        path = self.folder(job_id) / "job.json"
        if not path.exists():
            return None
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("status") in ("queued", "running") and job_id not in self._live:
            # The service restarted while the job was waiting or running: it will never finish.
            state = self._write(job_id, status="failed", error="Dịch vụ xử lý đã khởi động lại giữa chừng. Hãy tải lại đề.")
        if state.get("status") == "queued":
            state["position"] = list(self._queue.queue).index(job_id) + 1 if job_id in self._queue.queue else 0
        return state

    def result(self, job_id: str) -> Path | None:
        path = self.folder(job_id) / "work" / "result.zip"
        state = self.status(job_id)
        return path if state and state.get("status") == "done" and path.exists() else None

    def delete(self, job_id: str) -> bool:
        folder = self.folder(job_id)
        if job_id in self._live or not folder.exists():
            return False
        shutil.rmtree(folder, ignore_errors=True)
        return True

    def _run(self) -> None:
        while True:
            job_id = self._queue.get()
            folder = self.folder(job_id)
            state = json.loads((folder / "job.json").read_text(encoding="utf-8"))
            try:
                self._write(job_id, status="running", step="pdf", progress=1, message="Bắt đầu xử lý")
                self.worker(folder / state["pdf"], folder / state["audio"], folder / "work", state.get("level"),
                            lambda step, pct, msg: self._write(job_id, step=step, progress=pct, message=msg))
                self._write(job_id, status="done", step="done", progress=100, message="Xong")
            except PaperError as exc:
                self._write(job_id, status="failed", error=str(exc))
            except Exception as exc:  # a broken file or a bug: keep the service alive, report it
                traceback.print_exc()
                self._write(job_id, status="failed", error=f"Lỗi khi xử lý: {exc}")
            finally:
                with self._lock:
                    self._live.discard(job_id)
                self._queue.task_done()
