from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from triton.backends.hcu import layout_loop_operand_span as operand_span
from triton.backends.hcu import layout_grid_predicate as grid


class ContentTies(TestCase):

    def test_operand_span_keeps_default_on_same_score(self):
        chosen, scores = self.operand_winner([(1, 0, "a", 100), (4, 0, "z", 100)])
        self.assertIsNone(chosen)
        self.assertEqual(scores["decision"], "compiler-default")

    def test_operand_span_breaks_improving_tie_without_preferring_smaller_w(self):
        candidates = [(1, 0, "z", 80), (4, 0, "m", 100), (8, 0, "a", 80), (2, 1, "b", 80)]
        for rows in (candidates, list(reversed(candidates))):
            chosen, _ = self.operand_winner(rows)
            self.assertEqual(chosen, "a")

    def test_predicate_keeps_default_on_same_score(self):
        baseline = self.grid_row(4, "z", 100)
        other = self.grid_row(1, "a", 100)
        chosen, ratio = grid._rank([other, baseline], baseline, "original")
        self.assertIs(chosen, baseline)
        self.assertEqual(ratio, 1.0)

    def test_predicate_breaks_improving_tie_by_retained_content(self):
        baseline = self.grid_row(4, "m", 100)
        low = self.grid_row(1, "z", 80)
        high = self.grid_row(8, "a", 80)
        for rows in ([baseline, low, high], [high, low, baseline]):
            chosen, ratio = grid._rank(rows, baseline, "original")
            self.assertIs(chosen, high)
            self.assertEqual(ratio, 1.25)

    @staticmethod
    def operand_winner(candidates):
        pool = {str(w): [dict(num_warps=w, trial=t, early_sha256=key,
                             normal_ttgir_sha256=key, ns=ns)] for w, t, key, ns in candidates}

        def score(_module, _binding, _profile, _native, row):
            return dict(score_ns=row["ns"], work_contract="same matrix task")

        options = SimpleNamespace(arch="gfx936", layout_execution_context="test",
                                  layout_analytic_resource_fallback_profile="test")
        with patch.object(operand_span, "physical_profile", return_value={}), patch.object(operand_span, "_score", score):
            return operand_span.choose(4, pool, options, None, lambda row: row["normal_ttgir_sha256"])

    @staticmethod
    def grid_row(waves, identity, cost):
        original = dict(predicted_kernel_time_ns=cost)
        return dict(w=waves, t=0, proof=[{}], normal=identity, models=dict(original=original))


if __name__ == "__main__":
    main()
