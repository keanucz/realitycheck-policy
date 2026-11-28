# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/entry.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Contest SDK adapter. Isolate per-episode controller state and replay retried steps."""

import copy
from collections import OrderedDict
from threading import Lock

from rc_sdk.policy import Policy

from .policy import RoutedWaypointACT, is_ring


class RingACTPolicy(Policy):
    controller = RoutedWaypointACT

    def load(self):
        self.prototype = self.controller()
        self.prototype.load()
        self.episodes = OrderedDict()
        self.lock = Lock()

    def act(self, obs):
        episode, step = obs["episode_id"], obs["step"]
        with self.lock:
            if episode not in self.episodes:
                if step != 0:
                    raise ValueError(
                        "The first request for an episode must be step zero"
                    )
                if len(self.episodes) >= 32:
                    self.episodes.popitem(last=False)
                self.episodes[episode] = (copy.deepcopy(self.prototype), {})
            self.episodes.move_to_end(episode)
            controller, replies = self.episodes[episode]
            if step not in replies:
                replies[step] = controller.act(obs)
            return replies[step]


class TeamRingACTPolicy(RingACTPolicy):
    def load(self):
        from policy.rc_v1.policy import NataliePolicyV1

        super().load()
        self.team = NataliePolicyV1()
        self.team.load()

    def act(self, obs):
        if is_ring(obs["instruction"]):
            return super().act(obs)
        return self.team.act(obs)
