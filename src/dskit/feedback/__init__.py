"""Feedback context experiment: invented feedback from made-up tools, read into one store.

This package is an experiment and a work in progress. Its functions, file formats, and
store schema may change without notice, and every result it gives comes from invented
data. Three stages are built. Stage 1: :mod:`dskit.feedback.synth` makes an invented
world of feedback, :mod:`dskit.feedback.readers` reads each tool's export into common
records, and :mod:`dskit.feedback.store` keeps them in one SQLite file. Stage 2:
:mod:`dskit.feedback.clean` cleans the records by source type and splits them into
passages, :mod:`dskit.feedback.signal` marks the passages that state something, and
:mod:`dskit.feedback.score`, the only module that reads the truth, measures both.
Stage 3: :mod:`dskit.feedback.tag` tags passages through one interface with several
channels, rolls the tags up to items, and keeps every run and tag in the store, and
:mod:`dskit.feedback.score` scores them. An automatic taxonomy, flagging, and context
packs for a language model are not built yet.
"""
