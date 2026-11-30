"""TabPFN surrogate.

``version='v3.5'`` is what every benchmark TabPFN arm uses (amendment 5); it needs
``uv sync --extra tabpfn35`` (package 9.x, non-commercial weights, licence accepted once
with a Prior Labs account or through the ``TABPFN_TOKEN`` environment variable).
``version='v2'`` (still the class default, for old configurations) needs ``uv sync
--extra tabpfn`` (package 2.0.x). The two extras are mutually exclusive, and ``fit``
refuses to run on the wrong one, so a run never silently uses a different model than
its configuration says.

Speed: about 0.5-0.8 s per replay round on an RTX 5090 laptop GPU; about 30-38 s to score
1,000 candidates with 8 estimators on an i7-8665U laptop CPU (4 s with 1 estimator).

Progress: while ``metis.progress`` listens, every prediction reports each estimator it has
finished. TabPFN 9.x runs several estimators in one forward pass when the data is small,
so they would all finish at the end; ``one_estimator_per_pass`` gives each its own pass on
a CPU, so the reports come at even intervals. On the i7-8665U that is as fast (28-35 s
against 28-32 s for 1,000 candidates and 100 measurements) and moves predictions by about
1e-6.
"""
import threading
from contextlib import contextmanager

import numpy as np

from .. import progress
from .base import Prediction, Surrogate, as_1d_float, as_2d_float

_SETTINGS = threading.Lock()        # TabPFN's batching setting is global: one prediction at a time changes it


def tabpfn_available():
    """True if the ``tabpfn`` package imports."""
    try:
        import tabpfn  # noqa: F401
    except ImportError:
        return False
    return True


class TabPFNSurrogate(Surrogate):
    """TabPFN regressor (v2 or v3.5); ``std`` comes from its predictive bar distribution.

    TabPFN infers in context, so ``fit`` is cheap and ``predict`` does the work. Inputs
    are chunked to bound memory. TabPFN cannot take per-sample noise variances, so
    ``accepts_noise`` is False and replicate stds are ignored.

    The std is the spread of TabPFN's predictive distribution for a *measurement*, so it
    includes the noise TabPFN infers; it cannot be split into latent and noise parts.
    Judged against noise-free truth (metis_bench calibration metrics), its intervals
    therefore over-cover, while the GP reports latent std. Keep this in mind when
    comparing calibration.

    The weights download on first use; pass ``model_path`` to use a local copy on an
    offline cluster. ``device`` is passed to TabPFN ('cpu', 'cuda' or 'auto').
    """

    name = 'tabpfn'
    accepts_noise = False

    def __init__(self, n_estimators=8, device='cpu', model_path='auto', chunk_size=2000, random_state=0, version='v2',
                 one_estimator_per_pass=False):
        self.version = version
        self.n_estimators = n_estimators
        self.device = device
        self.model_path = model_path
        self.chunk_size = chunk_size
        self.random_state = random_state
        self.one_estimator_per_pass = one_estimator_per_pass

    def fit(self, X, y, noise_var=None):
        """Build the regressor for ``version`` and load ``X``, ``y`` as context.

                Raises if the installed ``tabpfn`` package does not match ``version`` (2.0.x for 'v2',
                9.x for 'v3.5'). A generator ``random_state`` draws a fresh seed per fit.
        """
        import tabpfn
        from tabpfn import TabPFNRegressor

        random_state = self.random_state
        if isinstance(random_state, np.random.Generator):
            random_state = int(random_state.integers(2 ** 31 - 1))
        self.seed_ = random_state
        major = int(str(getattr(tabpfn, '__version__', '0')).split('.')[0])
        if self.version == 'v2':
            if major >= 3:
                raise RuntimeError('TabPFN v2 arm needs the tabpfn 2.0.x package (uv sync --extra tabpfn); '
                                   'installed: {}'.format(tabpfn.__version__))
            self.model_ = TabPFNRegressor(n_estimators=self.n_estimators, device=self.device,
                                          model_path=self.model_path, random_state=random_state,
                                          ignore_pretraining_limits=True)
        elif self.version == 'v3.5':
            if major < 9:
                raise RuntimeError('TabPFN-3.5 arm needs the tabpfn 9.x package (uv sync --extra tabpfn35); '
                                   'installed: {}'.format(getattr(tabpfn, '__version__', '?')))
            from tabpfn.constants import ModelVersion
            options = {'device': self.device, 'random_state': random_state, 'ignore_pretraining_limits': True}
            if self.n_estimators != 'auto':
                options['n_estimators'] = self.n_estimators
            self.model_ = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, **options)
        else:
            raise ValueError('unknown TabPFN version {}'.format(self.version))
        self.model_.fit(as_2d_float(X), as_1d_float(y))
        return self

    def predict(self, X):
        """Mean and std of the predictive distribution, in chunks of ``chunk_size`` rows."""
        return self._predict(X)[0]

    def predict_interval(self, X, level=0.8):
        """The interval comes from the quantiles of TabPFN's predictive distribution, not
        from a normal approximation. Like ``std`` it describes a measurement, noise included."""
        tail = (1.0 - float(level)) / 2.0
        prediction, quantiles = self._predict(X, quantiles=[tail, 1.0 - tail])
        return prediction, quantiles[0], quantiles[1]

    def predict_distribution(self, X, probabilities):
        """The quantiles of TabPFN's own predictive distribution (not a normal approximation),
        from the same model call as the mean and std."""
        prediction, quantiles = self._predict(X, quantiles=[float(p) for p in probabilities])
        values = np.column_stack(quantiles) if len(prediction) else np.empty((0, len(probabilities)))
        return prediction, values

    def _predict(self, X, quantiles=None):
        X = as_2d_float(X)
        means, stds, parts = [], [], []
        options = {} if quantiles is None else {'quantiles': [float(q) for q in quantiles]}
        starts = list(range(0, len(X), self.chunk_size))
        with self._passes():
            for c, start in enumerate(starts):
                rows = X[start:start + self.chunk_size]
                where = 'rows {:,}-{:,} of {:,}, '.format(start + 1, start + len(rows), len(X)) if len(starts) > 1 else ''
                with progress.part(c / len(starts), (c + 1) / len(starts)):
                    out = self._run(rows, options, where)
                means.append(np.asarray(out['mean'], dtype=float))
                variance = out['criterion'].variance(out['logits']).detach().cpu().numpy()
                stds.append(np.sqrt(np.maximum(variance.astype(float), 0.0)))
                if quantiles is not None:
                    parts.append([np.asarray(q, dtype=float) for q in out['quantiles']])
        prediction = Prediction(mean=np.concatenate(means) if means else np.empty(0),
                                std=np.concatenate(stds) if stds else np.empty(0))
        if quantiles is None:
            return prediction, None
        return prediction, [np.concatenate([p[k] for p in parts]) if parts else np.empty(0)
                            for k in range(len(quantiles))]

    def _run(self, X, options, where=''):
        """One TabPFN prediction. While ``metis.progress`` listens, a report follows each finished
        estimator ("estimator 3 of 8"): TabPFN hands over the estimators' outputs one at a time
        (``_iter_forward_executor``, the loop its own ``show_progress_bar`` counts)."""
        model = self.model_
        if not progress.active() or not hasattr(model, '_iter_forward_executor'):
            return model.predict(X, output_type='full', **options)
        original = model._iter_forward_executor
        total = max(int(getattr(model, 'n_estimators_', None) or self.n_estimators), 1)

        def counted(*args, **kwargs):
            for done, output in enumerate(original(*args, **kwargs), start=1):
                yield output
                progress.update(done / total, '{}estimator {} of {}'.format(where, done, total))

        model._iter_forward_executor = counted
        try:
            return model.predict(X, output_type='full', **options)
        finally:
            del model._iter_forward_executor

    @contextmanager
    def _passes(self):
        """With ``one_estimator_per_pass`` on a CPU: TabPFN's own setting for one forward pass per
        estimator (``max_batched_estimator_rows = 0``) during the prediction, then the old value."""
        devices = getattr(self.model_, 'devices_', None) or ()
        on_cpu = bool(devices) and all(getattr(d, 'type', str(d)) == 'cpu' for d in devices)
        if not (self.one_estimator_per_pass and on_cpu):
            yield
            return
        from tabpfn.settings import settings
        with _SETTINGS:
            before = settings.tabpfn.max_batched_estimator_rows
            settings.tabpfn.max_batched_estimator_rows = 0
            try:
                yield
            finally:
                settings.tabpfn.max_batched_estimator_rows = before

    def clone(self):
        """An unfitted twin with the same settings and seed, for fantasies.

        Fitting it just loads the context, so a fantasy is one more row of in-context
        data, not retraining. (A deep copy would also copy the network weights.)
        """
        return TabPFNSurrogate(n_estimators=self.n_estimators, device=self.device, model_path=self.model_path,
                               chunk_size=self.chunk_size, random_state=getattr(self, 'seed_', self.random_state),
                               version=self.version, one_estimator_per_pass=self.one_estimator_per_pass)

    def describe(self):
        """Name, version, estimators and, once fitted, the device used (e.g. cuda:0)."""
        out = {'name': self.name, 'version': self.version, 'n_estimators': self.n_estimators}
        if self.one_estimator_per_pass:
            out['one_estimator_per_pass'] = True
        model = getattr(self, 'model_', None)
        if model is not None:   # the device the model actually ran on, e.g. cuda:0 or cpu
            devices = getattr(model, 'devices_', None) or getattr(model, 'device_', None)
            out['device_used'] = str(devices[0] if isinstance(devices, (tuple, list)) else devices)
        return out
