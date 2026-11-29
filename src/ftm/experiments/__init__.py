"""Experiments: synthetic (known truth) and historical (real data, point in time).

Every experiment writes results/experiments/<EXP-ID>/ with result.json (metadata, settings, metrics, verdicts on the
pre-registered hypotheses), tables as CSV, and a qros run manifest (qros-run.json) so quant-research-os can ingest it.
"""
