# HCU layout candidate construction

The static policy is `layout-static.v3`. Set `TRITON_HCU_LAYOUT_SEARCH=1` before importing Triton.
Use a fresh directory and consume the iterator to completion.

```python
from triton.backends.hcu.layout_search import CandidateLimits, generate_layout_candidates

limits = CandidateLimits()
with generate_layout_candidates(graph, sources, directory, limits) as pool:
    plans = list(pool.iter_operator_plans())
    report = pool.report
```

This path uses the CPU and native compiler. It accepts no measurements and does not load the cost model.
Ordinary JIT is unchanged. The production caller owns baseline preflight, exact final mapping comparison,
model submission, executable continuation and device checks. Offline `all-candidates` lowers every
distinct published mapping.

## Rules

`CandidateLimits.heuristic_rules` accepts a tuple of the following names. All seven are enabled by default.
An empty tuple keeps framework baselines and natural propagation at the original launch.
Original and planning baselines, natural propagation and operator composition have separate attribution
labels. They are always framework operations.

| Name | Decision |
| --- | --- |
| `wave` | Legal launch topologies and coverage or replication boundaries within a launch |
| `memory` | Contiguous access, packing, low bit ownership and proven main and tail segments |
| `record` | Coordinate projection, record subgroups, metadata and atomic protocols |
| `collective` | Reduction and scan ownership, surviving axes and publication parents |
| `matrix` | Fragment parents, A/B supply, reader packing, coordinated stores and supported kpack |
| `handoff` | Producer or consumer ownership, conversion placement and compatible consumers |
| `shared` | Private LDS descriptors and related supply or publication interfaces |

## Construction and evidence

1. The discovery worker builds a single natural closure, consults arrival guidance once and freezes
   the incremental native relations for the proposed pins. Catalog seeds and terminal encodings are
   requested explicitly. A frozen parent cannot invent a missing native relation.
2. `LocalCandidateSpace` resolves template slots into ordered requests. Reuse is scoped to the snapshot,
   options, ordered pins, protected operations and ports, and replay base. Explicit frontier replays
   preserve coupled native relations. Linked SCF snapshots use a complete set of resident encoding IDs.
3. Each late snapshot has one assignment stream. The allocation index connects actual changes to
   private readers and writers. On the original topology it also connects the two supply sides and
   terminal of the same matrix instruction. Indirect packing needs a proved tile mapping. Each recipe
   keeps its descriptor control, compilation identity and independent native verification.
4. `operator_dependencies.assignments_stream` emits sparse substitutions in schedule order. It retains
   call positions, streams, bindings, rejected template slots and the exact storage view of each
   producer and consumer. Canonical substitutions are deduplicated before full mappings are built.
   Historical composition experiments live in `diagnostics/products.py`.
5. Inspect `recipe-aliases.json`, `typed-occurrences.json`, `equivalent-plans/` and
   `operator-aliases.json` for provenance. Operator aliases contain sparse call and raw plan ID pairs.
   Unlisted calls use the original mapping. Final artifact equivalence remains a separate check.

## Completion and limits

The default `operator_plan_limit` is `None`. An explicit limit below the distinct mapping count raises
`CandidateBudgetExceeded` after the baseline and marks the pool incomplete. Request exhaustion,
timeouts or interrupted verification cannot certify a partial pool. Page size only controls transport.
More than 800 mappings produce a `large_pool` breakdown by call, topology, structure and primary rule.
A joint plan contributes one substitution per changed call.

`discovery_complete` describes discovery and uninterrupted native work. `policy_complete` requires
the full static policy to finish. `enumeration_exhausted` records that the policy stream was drained
without truncation. This scope excludes arbitrary Cartesian products. Also check
`native_verification_complete` and `final_layout_verification_complete` when consuming evidence.
The `construction` and `structure_admission` records separate inference, propagation, assignment
counts, verification dispatch time, shared controls, related pairs and avoided combinations.
