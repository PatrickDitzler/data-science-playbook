"""Plain-text progress bars for libraries that import ``tqdm.auto``."""

from __future__ import annotations

import importlib.util
import sys


def plain_progress_bars() -> None:
    """Make ``tqdm.auto`` give plain-text progress bars when ipywidgets is not installed.

    Inside Jupyter, ``tqdm.auto`` tries to draw widget progress bars. Without ipywidgets it
    cannot, so it prints "TqdmWarning: IProgress not found" as soon as it is imported. The
    Hugging Face libraries import it. So does NLTK, indirectly: when a resource such as
    its stop-word list is not on disk, ``nltk.data.find`` looks in the Hugging Face cache.
    This only changes which progress bar is used. It hides no warning.
    """
    if "tqdm.auto" in sys.modules or importlib.util.find_spec("ipywidgets") is not None:
        return
    if importlib.util.find_spec("tqdm") is None:
        return
    import tqdm.std

    sys.modules["tqdm.auto"] = tqdm.std
