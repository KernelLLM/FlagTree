# HCU Wave TTGIR layout pass

On gfx936, set `FLAGTREE_LAYOUT_TUNING_PASS=wave-unified-ttgir` to enable the TTGIR preset for eligible Triton JIT launches. It rates verified ordinary TTGIR and lowers the selected layout to machine code. Explicit TLE layouts take priority when a Wave candidate proposes a different layout.

The implicit online Wave pipeline and the TTGIR preset default to K=2 and X=4. K bounds the number of priced layout seeds per graph node before propagation. X bounds the number of distinct alternatives retained per warp count in addition to that warp count's ordinary compiler layout.

| Option | Environment variable | Default |
| --- | --- | ---: |
| `layout_wave_k` | `FLAGTREE_WAVE_K` | 2 |
| `layout_wave_x` | `FLAGTREE_WAVE_X` | 4 |

Both options accept positive integers. Explicit JIT or compiler options take precedence over environment values. The compiler binds the effective budget and scoring policy before the JIT cache lookup and records the budget in `layout_analytic_search.wave_generation`. The width worker uses the bound values for its search. Explicitly selecting `wave-unified` retains K=16 and X=12 when no budget is supplied. Set `FLAGTREE_LAYOUT_TUNING_PASS=off` to use the ordinary compiler pipeline.
