"""How far a long computation is, for progress bars such as the app's.

The code that waits listens with ``listen(callback)``; the code that works reports with
``update(fraction, text)`` and divides its work with ``part(start, end, text)``. Parts
nest, so each can split its own share further: a fantasy batch gives every recipe a part,
and inside it TabPFN reports each estimator it has finished. The callback receives the
share of the whole work that is done (0 to 1, never decreasing) and the texts of the open
parts, outermost first. Without a listener (in the benchmark, in plain Python use) every
call returns at once.

    with progress.listen(lambda done, text: print('{:.0%} {}'.format(done, text))):
        campaign.propose(10)

The listener belongs to the thread that set it, so the sessions of the app, which Streamlit
runs in threads of their own, do not see each other's reports.
"""
import threading
import time
from contextlib import contextmanager

SEPARATOR = ' · '
_local = threading.local()


class _Listener:
    """The callback and the open parts: ``(start, end, text)`` of each, as shares of the whole work."""

    def __init__(self, callback):
        self.callback = callback
        self.parts = [(0.0, 1.0, None)]
        self.done = 0.0

    def report(self, fraction, text=None):
        start, end, _ = self.parts[-1]
        fraction = min(max(float(fraction), 0.0), 1.0)
        self.done = max(self.done, start + (end - start) * fraction)
        texts = [t for _, _, t in self.parts if t] + ([text] if text else [])
        self.callback(self.done, SEPARATOR.join(texts))


def _listener():
    return getattr(_local, 'listener', None)


def active():
    """True while a listener waits for reports in this thread."""
    return _listener() is not None


@contextmanager
def listen(callback):
    """Send the reports of the code run inside to ``callback(done, text)``. A listener that is
    already waiting in this thread keeps getting them; ``callback`` then gets none."""
    if _listener() is not None:
        yield
        return
    _local.listener = _Listener(callback)
    try:
        yield
    finally:
        _local.listener = None


@contextmanager
def part(start, end, text=None):
    """The work done inside is the share ``start`` to ``end`` (fractions of the enclosing part).
    ``text`` says what it is; it is shown before the texts of the parts inside. When the
    part ends, its share counts as done, even if it finished early."""
    listener = _listener()
    if listener is None:
        yield
        return
    low, high, _ = listener.parts[-1]
    start, end = min(max(float(start), 0.0), 1.0), min(max(float(end), 0.0), 1.0)
    listener.parts.append((low + (high - low) * start, low + (high - low) * max(start, end), text))
    try:
        listener.report(0.0)
        yield
        listener.report(1.0)
    finally:
        listener.parts.pop()


def update(fraction, text=None):
    """``fraction`` of the current part is done; ``text`` adds a detail, such as "3 of 8 estimators"."""
    listener = _listener()
    if listener is not None:
        listener.report(fraction, text)


def shares(weights):
    """``[(start, end)]`` of consecutive parts in proportion to ``weights`` (all-zero: equal parts)."""
    weights = [max(float(w), 0.0) for w in weights]
    total = sum(weights)
    if total <= 0:
        weights, total = [1.0] * len(weights), float(len(weights) or 1)
    out, start = [], 0.0
    for weight in weights:
        end = start + weight / total
        out.append((start, min(end, 1.0)))
        start = end
    return out


class TimeLeft:
    """Seconds still to go, from the pace since the work first moved; None until that pace is
    known (at least 2% of the work and 2 seconds), so the time spent loading a model before
    the first step is not counted as pace."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.anchor = None

    def __call__(self, done):
        now = self.clock()
        if self.anchor is None:
            if done > 0:
                self.anchor = (now, done)
            return None
        since, first = self.anchor
        if done - first < 0.02 or now - since < 2.0:
            return None
        return (now - since) / (done - first) * (1.0 - done)
