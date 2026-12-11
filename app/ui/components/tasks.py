"""Background task runner: work happens in threads, all widget callbacks run on the Tk main thread."""
from __future__ import annotations

import logging
import queue
import threading
import traceback
from typing import Any, Callable

log = logging.getLogger(__name__)


class TaskRunner:
    """Run ``fn`` in a daemon thread and deliver progress/result through a queue polled via ``after``.

    Tkinter is not thread-safe, so worker threads never touch widgets: they put messages on the queue and
    ``_poll`` (scheduled on the main loop) dispatches the callbacks.
    """

    def __init__(self, root, interval_ms: int = 40):
        self.root = root
        self.interval = interval_ms
        self._q: queue.Queue = queue.Queue()
        self._polling = False
        self._alive = True

    def run(self, fn: Callable[..., Any], on_done: Callable[[Any], None] | None = None,
            on_error: Callable[[BaseException], None] | None = None,
            on_progress: Callable[..., None] | None = None, pass_progress: bool = False) -> threading.Thread:
        def progress(*args):
            self._q.put(("progress", on_progress, args))

        def target():
            try:
                res = fn(progress) if pass_progress else fn()
                self._q.put(("done", on_done, (res,)))
            except BaseException as exc:  # noqa: BLE001 - forwarded to the UI thread
                log.error("Background task failed: %s\n%s", exc, traceback.format_exc())
                self._q.put(("error", on_error, (exc,)))

        t = threading.Thread(target=target, daemon=True)
        t.start()
        if not self._polling:
            self._polling = True
            self.root.after(self.interval, self._poll)
        return t

    def _poll(self):
        if not self._alive:
            return
        try:
            while True:
                kind, cb, args = self._q.get_nowait()
                if cb:
                    try:
                        cb(*args)
                    except Exception:  # a UI callback bug must not kill the poller
                        log.exception("UI callback failed")
        except queue.Empty:
            pass
        self.root.after(self.interval, self._poll)

    def stop(self):
        self._alive = False
