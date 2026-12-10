"""Fine-tuning: train a downloaded Hugging Face model a bit further on your own data.

Needs the optional ``finetune`` extra. Modules: ``device`` (pick hardware, estimate the
run time), ``data`` (turn tables into model inputs), ``classifier`` (``train_classifier``),
``lora`` (``train_lora``), and ``evaluate`` (score labels and generated text).

Importing the package only quiets Hugging Face output: no download progress bars, errors
only. The heavy libraries load inside the functions, so the import stays fast.
"""

import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


from dskit._progress import plain_progress_bars

plain_progress_bars()
