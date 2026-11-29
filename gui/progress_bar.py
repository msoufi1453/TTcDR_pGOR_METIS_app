"""A progress bar for the model's long computations: how much is done, what is running, and
about how long is left (from ``metis.progress`` reports).

Streamlit asks a running script to rerun when the user changes something on the page, and
does so at the next element the script draws. A progress bar draws all the time, so a click
would throw away minutes of work. The bar therefore holds such a rerun back until the
computation is done and then passes it on: the work is kept and shown. (This needs
``runner.fastReruns = false``, set in .streamlit/config.toml; with Streamlit's default a
click starts a new run at once and stops this one.) A stop is not held back: Streamlit's
Stop button still stops a long computation at its next report.
"""
import time
from contextlib import contextmanager

from metis import progress

try:                                    # Streamlit's signal to rerun the script (an internal class)
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
    HELD = (RerunException,)
except ImportError:                     # another Streamlit version: reruns are not held back
    HELD = ()

MIN_INTERVAL = 0.2                      # seconds between two updates of the bar


def about(seconds):
    """"about 40 s" or "about 3 min"."""
    return 'about {:.0f} s'.format(max(seconds, 1.0)) if seconds < 90 else 'about {:.0f} min'.format(seconds / 60.0)


class Bar:
    """The bar in its slot; ``metis.progress`` calls it with ``(done, text)``."""

    def __init__(self, slot, text):
        self.text, self.left = text, progress.TimeLeft()
        self.bar = slot.progress(0, text=text)
        self.shown, self.last = None, 0.0
        self.held = None                # a rerun the user asked for while the work ran

    def __call__(self, done, text):
        left = self.left(done)          # on every report, so the pace counts from the first one
        self.text = text or self.text   # a part without a text keeps the last one
        now = time.monotonic()
        if self.held is not None or (now - self.last < MIN_INTERVAL and done < 1.0):
            return
        line = self.text if left is None or done >= 1.0 else '{} ({} left)'.format(self.text, about(left))
        state = (int(done * 100), line)
        if state == self.shown:
            return
        try:
            self.bar.progress(state[0], text=line)
        except HELD as request:         # the user changed something: finish first, then rerun
            self.held = request
        self.shown, self.last = state, now


@contextmanager
def shown(slot, text):
    """Show a bar in ``slot`` (an ``st.empty()``) while the code inside runs; ``text`` until the
    first report. Store the results inside the block: a rerun the user asked for meanwhile is
    passed on to Streamlit when the block ends, as if it had come then."""
    bar = Bar(slot, text)
    try:
        with progress.listen(bar):
            yield bar
    except BaseException as error:
        if bar.held is None:
            slot.empty()
        elif not isinstance(error, HELD):
            raise bar.held from None
        raise
    if bar.held is not None:
        raise bar.held
    slot.empty()
