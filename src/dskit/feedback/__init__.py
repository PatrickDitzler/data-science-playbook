"""Feedback context experiment: invented feedback from made-up tools, read into one store.

This package is an experiment and a work in progress. Its functions, file formats, and
store schema may change without notice, and every result it gives comes from invented
data. Five stages are built. Stage 1: :mod:`dskit.feedback.synth` makes an invented
world of feedback, :mod:`dskit.feedback.readers` reads each tool's export into common
records, and :mod:`dskit.feedback.store` keeps them in one SQLite file. Stage 2:
:mod:`dskit.feedback.clean` cleans the records by source type and splits them into
passages, :mod:`dskit.feedback.signal` marks the passages that state something, and
:mod:`dskit.feedback.score`, the only module that reads the truth, measures both.
Stage 3: :mod:`dskit.feedback.tag` tags passages through one interface with several
channels, rolls the tags up to items, and keeps every run and tag in the store, and
:mod:`dskit.feedback.score` scores them. Stage 4: :mod:`dskit.feedback.taxonomy` finds
a taxonomy in the passages' text with no labels and keeps its versions,
:mod:`dskit.feedback.flags` lets flags on wrong tags win for their items, retrain the
tagger, and propose splits, merges, and new nodes, and :mod:`dskit.feedback.browse`
builds the small store the app's flagging page reads. Stage 5:
:mod:`dskit.feedback.context` reads a tagging run from the store and answers a question
with summary tables and a context pack that fits a token budget, through a small phrase
parser with no language model, and :mod:`dskit.feedback.score` scores the packs on
questions with known answers.
"""
