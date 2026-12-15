# HCU layout candidate construction

The static policy is `layout-static.v7`. Set `TRITON_HCU_LAYOUT_SEARCH=1` before importing Triton.
See [HCU pass coverage and limits](layout-pass-coverage-cn.md) for the candidate suffix contracts.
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

1. TTIR planning uses the official pass order and parameters through the first MMA
   rewrite. Canonicalization then creates the snapshot before the second
   RemoveLayoutConversions. The matrix rule can request a balanced wave partition
   and infer a coalesced read through reshape and transpose from a dot operand. Each topology and
   structural input has its own immutable graph. The production coordinator never
   discovers another pool on a lowered graph.
   Already encoded TTGIR follows its input contract without repeating the pipeline.
2. The worker builds the natural closure, proposes heuristic requests and performs bounded
   incremental expansion. A reachable MFMA parent can supply a loop field, reduction or
   store through a proved data path. The target reduction's native Slice mapping also feeds
   survivor projection. Replay keeps the base and tries linked choices on the same graph.
3. For eligible single-use reads feeding dot operands, the shared rule can materialize a
   private allocation before scheduling. The ordinary route remains a separate choice.
   Each eligible edge, the two edges of one dot and the full proved set are independent
   choices. The `supplyN` keys in the descriptor map select the projected edges. Their
   ordinals remain stable when other edges are skipped. A recipe name alone does not
   identify a route.
   `sealed-plans.json` records the kernel plan IDs for every input before candidate suffixes.
   The plan and worker delta bind each supply mode and its expected descriptors. The suffix
   may reuse a planned allocation in a ring buffer or read a fragment directly from a
   transient pipeline tile. Verification checks allocation origins,
   execution roles and the original typed loop fields, allowing appended pipeline state.
   Constrained allocations are checked in final TTGIR before scoring and again
   during LLVM lowering.
4. `operator_dependencies.assignments_stream` emits sparse substitutions in schedule order. It retains
   call positions, streams, bindings, rejected template slots and the exact storage view of each
   producer and consumer. Canonical substitutions are deduplicated before full mappings are built.
   Historical composition experiments live in `diagnostics/products.py`.
5. Inspect `recipe-aliases.json`, `typed-occurrences.json`, `equivalent-plans/` and
   `operator-aliases.json` for provenance. Operator aliases contain sparse call and raw plan ID pairs.
   Unlisted calls use the original mapping. Final artifact equivalence remains a separate check.

## Admission of single-call edits

After sealing, native verification and equivalence merging, the operator iterator applies
static admission to canonical single-call edits. The original mapping and actual multi-call
edits remain eligible. The kernel iterator still exposes the verified domain.

* For a single recipe family, defer `compute-io-direction`, retargeted `shared-atomic-interface`,
  `split-m` at 16 waves or with LDS, `split-n` at 8 or more waves, and `balanced-mn` with LDS.
  A projected dot supply inherits its input recipes, including independent aliases.
* A wave-count ratio of at least eight in either direction can defer a combined LDS route only
  when a unique verified, retained unprojected assignment exists in the same snapshot.
  Preserve descriptor-only controls. Explicit projections include factory routes.
* Group producer-consumer pairs by source, topology, snapshot, structural mode, complete
  supply selection and encoding. When distinct edges exceed four times the total number of
  producer and consumer ports, retain a deterministic minimum edge cover and independently
  supported recipes. Set `CandidateLimits(reduce_dense_handoffs=False)` to disable this step.

`operator_admission` counts distinct mappings before admission, deferred edits by reason,
and eligible mappings. `operator_source_policy_omissions` identifies each deferred call
and canonical kernel ID. The explicit budget applies to eligible mappings. Its
`all_verified_plans_included` flag also reflects policy omissions.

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
counts, verification dispatch time, supply inputs and generated supply variants.
