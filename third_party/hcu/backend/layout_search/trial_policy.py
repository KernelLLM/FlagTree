"""Local, source-independent admission of physical layout experiments."""
from collections import Counter, defaultdict

from .operator_admission import dense_direct_proposals
from .trial_frontier import Edit, OBJECTIVES, local_reason
from .trial_geometry import Geometry, Snapshot


class TrialPolicy:
    def __init__(self, *, compact=True):
        self.compact = compact
        self.snapshots = {}
        self.edits = {}
        self.omissions = Counter()
        self.feedback = {}

    def snapshot(self, catalog, physical=None):
        # Keep the live catalog: two views can have the same IR fingerprint.
        key = id(catalog)
        if key not in self.snapshots:
            self.snapshots[key] = (catalog, Snapshot(catalog, physical))
        return self.snapshots[key][1]

    def scope(self, space, reduce_dense, check_budget):
        if not self.compact or not reduce_dense or not hasattr(space, 'heuristic_proposals'):
            return
        proposals = space.heuristic_proposals
        dense = dense_direct_proposals(proposals, check_budget)
        if dense:
            space.statistics['prepropagation_omissions'] = {'complete-cover': len(dense)}
            space.heuristic_proposals = tuple(p for p in proposals if id(p) not in dense)

    def observe(self, source, catalog):
        self.feedback[id(source)] = self.snapshot(catalog).natural.feedback_sums

    def prepare(self, catalog, variant, baseline):
        snapshot = self.snapshot(catalog)
        geometry = snapshot.geometry(variant.specification)
        edit = describe(variant, geometry, catalog.get('wave_size', 64),
                        catalog.get('heuristic_original_topology', variant.plan.topology.num_warps),
                        variant.specification == baseline)
        self.edits[variant.plan.id] = edit
        if not self.compact:
            return True
        feedback = self.feedback.get(id(variant.source))
        reason = local_reason(edit, snapshot.natural)
        if feedback and not edit.late and geometry.feedback_sums and geometry.feedback_sums != feedback:
            reason = 'feedback-order'
        if reason:
            self.omissions[reason] += 1
            return False
        return True

    def local_trials(self, pending, check_budget):
        """Factor repeated site experiments before verification, with fallback.

        The partition is local to one immutable source, representation, launch
        and snapshot. Do not suppress typed slots needed for cross-call matching.
        """
        groups = defaultdict(list)
        transfers = defaultdict(list)
        control = None
        for key in pending:
            check_budget()
            edit = self.edits.get(key)
            if edit and edit.baseline:
                control = key
            if not edit or edit.direct:
                continue
            if edit.geometry.matrices and edit.waves not in edit.issue_waves:
                # Preserve direct supply and terminal assignments. Compare
                # repeated internal partitions within one endpoint corridor.
                groups[edit.direction, edit.regions, edit.packets, edit.reordered].append(key)
            elif not edit.geometry.matrices and edit.payload:
                transfers[edit.mode, edit.goal, edit.direction, edit.regions, edit.reordered].append(key)
        for group in groups.values():
            if len(group) < 2:
                continue
            witnesses = {min(group, key=lambda k: self.edits[k].preference(i)) for i in range(len(OBJECTIVES))}
            others = set(group) - witnesses
            if others:
                yield 'region:repeated-effect', witnesses, others
        by_control = defaultdict(set)
        for keys in transfers.values():
            # Keep peer trials independent of the planning baseline. A
            # failed control must not invalidate an existing peer cover.
            paired = set()
            if len(keys) > 1 and any(self.edits[k].transfer_pressure for k in keys):
                for reason, witnesses, alternatives in self._transfer_trials(keys, check_budget):
                    paired.update(witnesses, alternatives)
                    yield reason, witnesses, alternatives
            if control is None:
                continue
            for key in keys:
                check_budget()
                if key in paired:
                    continue
                reason = self.edits[key].control_pressure(self.edits[control])
                if reason:
                    by_control[reason].add(key)
        for reason, alternatives in by_control.items():
            yield 'region:' + reason, {control}, alternatives

    def _transfer_trials(self, keys, check_budget):
        """Keep every physical tradeoff, including different exchange levels.

        Sort by cost so a witness can never itself be covered later. Only
        costly edits need a witness. Each failed witness restores its own
        dependents through the existing native-verification fallback.
        """
        frontier = []
        covered = defaultdict(set)
        ranked = sorted((self.edits[k].transfer_resources, self.edits[k].rank, k) for k in keys)
        for cost, _, key in ranked:
            check_budget()
            reason = self.edits[key].transfer_pressure
            for best, witness in frontier:
                # Equal costs can conceal a different ordered lane permutation.
                if best == cost:
                    break
                if all(a <= b for a, b in zip(best, cost)):
                    if reason:
                        covered[reason, witness].add(key)
                    break
            else:
                frontier.append((cost, key))
        for (reason, witness), alternatives in covered.items():
            yield 'region:' + reason, {witness}, alternatives


def describe(variant, geometry=None, wave_size=64, original=0, baseline=False):
    """An opaque variant retains an independent assignment at full resolution."""
    attribution = variant.rule_attribution
    rule = attribution.primary.code if attribution else 'unknown'
    return Edit(variant.plan.topology.num_warps, variant.late_pipeline, variant.structural_mode,
                geometry or Geometry((), (), (), ()), rule, wave_size, variant.plan.id,
                original, baseline)
