"""Per-search compiler inputs and checked readers. No process-wide selection state."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable

from .core.identity import load_candidate


@dataclass(frozen=True)
class SearchContext:
    source: object
    options: object
    grid: tuple
    backend_cls: type
    metadata: dict
    report: dict
    fixed_sha: str
    started: float
    root: Path
    ttir_file: Path
    parse_module: Callable
    branch_options: dict
    frozen_normal: Callable | None
    frozen_normal_identity: Callable | None

    @cached_property
    def physical(self):
        from .core.physical import PhysicalInputs
        return PhysicalInputs(self)

    def load_cost_input(self, row, scored):
        return load_candidate(self.root, row, self.parse_module, scored=scored)

    def describe_verified_event(self, row):
        return self.frozen_normal_identity(row["num_warps"], row["trial"], compiler_default=row["trial"] == 0)

    def load_verified_event(self, row):
        candidate_metadata = dict(self.metadata)
        module = self.frozen_normal(row["num_warps"], row["trial"], candidate_metadata,
                                    compiler_default=row["trial"] == 0)
        if module is None:
            return None
        if not module.verify() or module.get_int_attr("ttg.num-warps") != row["num_warps"]:
            raise ValueError("invalid verified ordinary event module")
        return module, candidate_metadata.get("tensordesc_meta")

    def local_allocation_config(self):
        from .core.physical import LDS_ALLOCATION_PREFIX

        return dict(target=self.options.arch, backend=f"{self.backend_cls.__module__}.{self.backend_cls.__name__}",
                    prefix=LDS_ALLOCATION_PREFIX, custom_lds_size=0,
                    instrumentation_active=bool(getattr(self.backend_cls, "instrumentation", None)))

    def measure_local(self, normal):
        from triton._C.libtriton import ir, hcu, passes
        from .models.matrix.cost import measure_normal_shared_bytes

        if self.local_allocation_config()["instrumentation_active"]:
            raise ValueError("instrumentation can override the Normal shared allocation")
        return measure_normal_shared_bytes(normal, self.options.arch, ir, hcu, passes)
