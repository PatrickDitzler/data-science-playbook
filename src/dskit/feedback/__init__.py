"""Feedback context experiment: invented feedback from made-up tools, read into one store.

This package is an experiment and a work in progress. Its functions, file formats, and
store schema may change without notice, and every result it gives comes from invented
data. Only the first stage is built: :mod:`dskit.feedback.synth` makes an invented
world of feedback, :mod:`dskit.feedback.readers` reads each tool's export into common
records, and :mod:`dskit.feedback.store` keeps them in one SQLite file. Cleaning,
tagging, an automatic taxonomy, flagging, and context packs for a language model are
not built yet.
"""
