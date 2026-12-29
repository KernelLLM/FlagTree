import unittest

from triton.backends.hcu.layout_source_visits import SCHEMA, _map, _tree, pair_visit_mappings, project_visit_costs


def sequence(path, region, *children, aliases=()):
    return dict(kind="sequence", path=path, region=region, children=list(children), aliases=list(aliases))


def control(kind, key, count, *children, guard=None):
    return dict(kind=kind, key=key, count=count, guard=guard, children=list(children))


def source(scope):
    return dict(schema=SCHEMA, source_sha256="s", context_sha256="c", scope=scope,
                source_tree=_tree(scope, "source", root=True))


def arm(contract, scope, name):
    return _map(contract, scope, name) | dict(proved=True, arm_id=name)


class VisitProjectionTest(unittest.TestCase):
    def test_same_source_dynamic_loop_charges_distinct_arm_work(self):
        loop = control("loop", "f/loop", None, sequence("entry/0/0", "f/body"), guard="same")
        root = sequence("entry", "f/root", loop)
        a = arm(source(root), root, "a")
        b = arm(source(root), root, "b")
        self.assertEqual(len(a["shared_controls"]), 1)
        self.assertFalse(b["private_attachments"])
        joined = pair_visit_mappings(a, b)
        self.assertEqual(joined["region_tree"]["children"][0]["trip_count"], None)
        self.assertEqual(project_visit_costs(a, {"f/body": (2, 3)}), {"source/entry/0/0": (2.0, 3.0)})
        self.assertEqual(project_visit_costs(b, {"f/body": (1, 1)}), {"source/entry/0/0": (1.0, 1.0)})

    def test_different_dynamic_bound_or_peeled_loop_is_not_shared(self):
        loop = control("loop", "f/loop", 4, sequence("entry/0/0", "f/body"))
        fixed = source(sequence("entry", "f/root", loop))
        shortened = control("loop", "f/loop", 3, sequence("entry/0/0", "f/body"))
        tail = control("branch", "f/tail", None, sequence("entry/1/0", "f/tail"),
                       sequence("entry/1/1", None), guard="arm-only")
        b = arm(fixed, sequence("entry", "f/root", shortened, tail), "b")
        self.assertFalse(b["shared_controls"])
        own = b["private_attachments"]["source/entry"]
        self.assertEqual([item["kind"] for item in own], ["loop", "branch"])
        self.assertEqual(own[0]["trip_count"], 3)
        self.assertEqual(project_visit_costs(b, {"f/body": (2, 2), "f/tail": (1, 1)}),
                         {"arm:b/entry/0/0": (2.0, 2.0), "arm:b/entry/1/0": (1.0, 1.0)})
        unknown_old = control("loop", "f/loop", None, sequence("entry/0/0", "f/body"), guard="old")
        unknown_new = control("loop", "f/loop", None, sequence("entry/0/0", "f/body"), guard="new")
        c = arm(source(sequence("entry", "f/root", unknown_old)), sequence("entry", "f/root", unknown_new), "c")
        self.assertFalse(c["shared_controls"])
        self.assertIsNone(c["private_attachments"]["source/entry"][0]["trip_count"])

    def test_cfg_join_is_counted_once_per_executed_branch(self):
        yes = sequence("entry/0/0", "f/join")
        no = sequence("entry/0/1", "f/join")
        branch = control("branch", "f/if", None, yes, no, guard="same")
        root = sequence("entry", "f/root", branch)
        a = arm(source(root), root, "a")
        self.assertEqual(project_visit_costs(a, {"f/join": (5, 5)}),
                         {"source/entry/0/0": (5.0, 5.0), "source/entry/0/1": (5.0, 5.0)})
        b = arm(source(root), root, "b")
        joined = pair_visit_mappings(a, b)
        self.assertEqual(joined["region_tree"]["children"][0]["kind"], "branch")
        self.assertEqual(joined["priced_region_ids"], ["source/entry", "source/entry/0/0", "source/entry/0/1"])

    def test_following_unconditional_edges_charges_same_visit_and_keeps_tail(self):
        loop = control("loop", "f/extra", 3, sequence("entry/jump/jump/0/0", "f/tail"))
        end = sequence("entry/jump/jump", "f/end", loop)
        mid = sequence("entry/jump", "f/mid", aliases=(end,))
        root = sequence("entry", "f/root", aliases=(mid,))
        a = arm(source(root), root, "a")
        self.assertEqual(project_visit_costs(a, {"f/root": (1, 1), "f/mid": (2, 2), "f/end": (3, 3)}),
                         {"source/entry": (6.0, 6.0)})
        self.assertEqual(project_visit_costs(a, {"f/tail": (4, 4)}), {"arm:a/entry/jump/jump/0/0": (4.0, 4.0)})

    def test_never_drops_a_real_unmapped_price_or_pairs_one_arm_twice(self):
        root = sequence("entry", "f/root")
        a = arm(source(root), root, "a")
        with self.assertRaisesRegex(ValueError, "priced-normal-region-has-no-visit"):
            project_visit_costs(a, {"f/missing": (1, 1)})
        with self.assertRaisesRegex(ValueError, "inconsistent-visit-pool-or-arm-ids"):
            pair_visit_mappings(a, a)


if __name__ == "__main__":
    unittest.main()
