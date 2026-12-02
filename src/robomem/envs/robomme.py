"""RoboMME: the second closed-loop benchmark (pi0.5 + VLM subgoal predictor).

Upstream code is an installed dependency. Set ROBOMME_ENV to the Python
environment prefix when the automatic workstation/cluster discovery cannot
find it.

Interface shape unconfirmed (whether its adapter contract matches RoboMemArena's).
"""

from .base import ClosedLoopEnv


class RoboMMEEnv(ClosedLoopEnv):
    def episodes(self):  # noqa: D102
        raise NotImplementedError

    def stream(self, episode_id):  # noqa: D102
        raise NotImplementedError

    def reset(self, task_id, seed):  # noqa: D102
        raise NotImplementedError

    def step(self, action_chunk):  # noqa: D102
        raise NotImplementedError
