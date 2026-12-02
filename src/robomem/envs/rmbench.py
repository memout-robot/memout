"""RMBench -- arXiv:2603.01229.

Status: not integrated. Rules will be provided separately; do not download or
guess the format yet.

To fill in: task shape (closed-loop vs offline QA), metrics, data location,
relationship to RoboMME.
"""

from .base import Env


class RMBenchEnv(Env):
    PAPER = "https://arxiv.org/abs/2603.01229"

    def episodes(self):  # noqa: D102
        raise NotImplementedError

    def stream(self, episode_id):  # noqa: D102
        raise NotImplementedError
