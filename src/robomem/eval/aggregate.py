"""Aggregate multiple runs under runs/ into one comparison table (method x category x metric).

The target output is the paper main table: columns split by memory_type /
challenge, so it is visible which category the method actually wins on
(expected: update, counting, long horizon).
"""


def collect(runs_dir: str = "runs") -> list[dict]:
    raise NotImplementedError


def to_table(rows: list[dict], by: str = "challenge") -> str:
    raise NotImplementedError
