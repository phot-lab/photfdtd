"""Sample scalar material or multimode waveguide dispersion in micrometres."""
import numpy as np


def dispersion(model, lmbda1, lmbda2, **kwargs):
    """Return index samples and wavelengths. Unavailable modes are NaN."""
    count = kwargs.get("point", 100)
    if type(count) is not int or count <= 0:
        raise ValueError("point must be a positive integer")
    evaluate = model if callable(model) else getattr(model, "index", None)
    if not callable(evaluate):
        raise ValueError("Provide an index function, Material or Waveguide")
    wavelengths = np.linspace(lmbda1, lmbda2, count)
    samples = [np.asarray(evaluate(w)) for w in wavelengths]
    if all(a.ndim == 0 for a in samples):
        return np.array(samples), wavelengths
    if any(a.ndim != 1 for a in samples):
        raise ValueError("Index must be a scalar or a list of modal indices")
    # Use a new padded matrix. Do not extend the model's own mode lists,
    # and do not synthesize a zero-index branch beyond cutoff.
    values = np.full((max(map(len, samples)), count), np.nan,
                     dtype=np.result_type(float, *(a.dtype for a in samples)))
    for i, modes in enumerate(samples):
        values[:len(modes), i] = modes
    return values, wavelengths

