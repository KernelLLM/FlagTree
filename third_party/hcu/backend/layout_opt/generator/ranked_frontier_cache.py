"""Reuse completed rankings that share the same remaining search problem."""

from collections import OrderedDict


class CompletedFrontiers:
    """Keep the best completed nonordinary physical prefixes per boundary.

    For a single boundary, every prefix has the same feasible suffixes and
    adds the same cost for each suffix. A later prefix can be discarded if
    one completed occurrence of that prefix, or enough distinct completed
    prefixes, match or improve its cost. The caller records only prefixes
    whose subtrees have finished and whose physical prefix differs from the
    ordinary layout.
    """

    def __init__(self, wanted, capacity=8192):
        if wanted < 1 or capacity < 0:
            raise ValueError("Wanted must be positive and capacity nonnegative")
        self.wanted = wanted
        self.capacity = capacity
        self._entries = OrderedDict()

    def __len__(self):
        return len(self._entries)

    def dominates(self, key, prefix, score):
        ranks = self._entries.get(key)
        if ranks is None:
            return False
        self._entries.move_to_end(key)
        current = ranks.get(prefix)
        return (current is not None and current <= score
                or len(ranks) == self.wanted and max(ranks.values()) <= score)

    def record(self, key, prefix, score):
        if not self.capacity:
            return
        ranks = self._entries.get(key)
        if ranks is None:
            self._entries[key] = {prefix: score}
            if len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
            return

        self._entries.move_to_end(key)
        current = ranks.get(prefix)
        if current is not None:
            if current <= score:
                return
            # Its improved cost becomes available at this point in DFS order.
            del ranks[prefix]
        elif len(ranks) == self.wanted:
            # Reversed insertion order makes the latest tied prefix the first
            # eviction candidate without comparing physical labels.
            worst = max(reversed(ranks), key=ranks.__getitem__)
            if ranks[worst] <= score:
                return
            del ranks[worst]
        ranks[prefix] = score
