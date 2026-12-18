"""The analysis stage: preprocess, merge, CCF and plots.

:mod:`~sothis.analysis.preprocess`, :mod:`~sothis.analysis.merge`,
:mod:`~sothis.analysis.ccf_map` and :mod:`~sothis.analysis.plot` are plain
functions that ``sothis analyse`` calls directly; each also has a small command
line (``python -m sothis.analysis.preprocess --help``). ``scripts/`` holds the
model builder, the weighted CCF and the telluric masking, run as scripts;
``utils/`` their shared helpers.
"""
