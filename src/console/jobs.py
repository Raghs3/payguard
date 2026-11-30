"""One background job at a time, with progress the browser can poll."""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger("payguard.console.jobs")


class Busy(RuntimeError):
    pass


class Job:
    def __init__(self, name):
        self.name = name
        self.lock = threading.Lock()
        self.running = False
        self.error = None
        self.message = ""
        self.thread = None

    def start(self, work):
        """Run `work(job)` in the background. Raises Busy if it is already running."""
        with self.lock:
            if self.running:
                raise Busy(f"{self.name} is already running")
            self.running, self.error, self.message = True, None, "Starting"

        def wrapper():
            try:
                work(self)
            except Exception as exc:
                logger.exception("%s failed", self.name)
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self.running = False

        self.thread = threading.Thread(target=wrapper, daemon=True)
        self.thread.start()

    def state(self):
        return {"running": self.running, "error": self.error, "message": self.message}
