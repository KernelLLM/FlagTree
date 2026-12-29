"""Load and bind an already selected, verified variant."""
from __future__ import annotations
import json

from .artifacts import finalize_selected_binary, read_verified_variant
from .contracts import ContractError
from . import cta_partition, launch_facts


def load_selected_variant(directory):
    """Caller must hold the appropriate GPU coordination lock before preflight."""
    from triton.compiler.compiler import IRSource
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from .module_lifetime import SelectedKernel
    from .compiler import check_lds_capacity
    lowered = read_verified_variant(directory)
    check_lds_capacity(lowered.metadata)
    binary = finalize_selected_binary(directory)
    context = ir.context()
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    source = IRSource(str(lowered.directory / 'final.ttgir'), context, backend)
    source.module.context = context
    source.context = context
    group = {'kernel.json': str(lowered.directory / 'compiler-metadata.json'),
             'kernel.ttgir': str(lowered.directory / 'final.ttgir'),
             'kernel.llir': str(lowered.directory / 'kernel.llir'),
             'kernel.amdgcn': str(lowered.directory / 'kernel.amdgcn'),
             'kernel.hsaco': str(binary)}
    proof = cta_partition.validated(lowered, None, module=source.module)
    spans = launch_facts.private_spans(lowered)
    indices = launch_facts.index_packets(lowered)
    facts = lowered.certificate.get('launch_facts')
    if facts:
        class SpecializedKernel(SelectedKernel):
            def launch_plan(self, grid):
                logical = launch_facts.native_grid(facts, grid)
                physical = cta_partition.physical_grid(proof, logical) if proof else logical
                return physical, facts['integers'], tuple(p for p in (proof, indices) if p), spans

            def __getitem__(self, grid):
                physical, integers, checks, ranges = self.launch_plan(grid)
                launch = super().__getitem__(physical)
                if not integers and not checks and not ranges:
                    return launch

                def checked(*args, **kwargs):
                    launch_facts.check_native_integers(integers, args)
                    for check in checks:
                        cta_partition.check_storage(check, args)
                    if ranges:
                        launch_facts.check_private_storage(ranges, args)
                    return launch(*args, **kwargs)

                return checked

        kernel = SpecializedKernel(source, group, lowered.id)
    else:
        kernel = SelectedKernel(source, group, lowered.id)
    kernel._init_handles()  # Resource/loading preflight, not kernel execution.
    return kernel


class ArgumentBinder:
    """Compile the immutable public ABI once; bind only values on replay."""
    def __init__(self, abi, names):
        groups = {}
        for argument in abi:
            matches = [name for name in dict.fromkeys(argument.get('source_names', ())) if name in names]
            if len(matches) != 1:
                raise ContractError('Missing/ambiguous compiler-exported argument binding')
            groups.setdefault(matches[0], []).append(argument['index'])
        if sorted(index for positions in groups.values() for index in positions) != list(range(len(abi))):
            raise ContractError('Exported ABI positions must be complete and unique')
        self.size = len(abi)
        self.groups = tuple((name, tuple(positions)) for name, positions in groups.items())
        self.structured_names = frozenset(name for name, positions in self.groups if len(positions) > 1)

    def positions(self, names):
        """Compile the public positional order for a flat ABI, omitting constexprs."""
        if self.structured_names:
            raise ContractError('Structured ABI needs an explicit frontend codec')
        return self.bind({name: index for index, name in enumerate(names)})

    def bind(self, values, *, expansions=None):
        result = [None] * self.size
        for name, positions in self.groups:
            if len(positions) == 1:
                result[positions[0]] = values[name]
            else:
                if expansions is None or name not in expansions:
                    raise ContractError('Structured ABI needs an explicit frontend codec: ' + name)
                flattened = tuple(expansions[name](values[name]))
                if len(flattened) != len(positions):
                    raise ContractError('Structured ABI expansion count mismatch')
                for position, value in zip(positions, flattened): result[position] = value
        return tuple(result)


def bind_exported_arguments(abi, values, *, expansions=None):
    return ArgumentBinder(abi, values).bind(values, expansions=expansions)


def exported_variant_abi(directory):
    """Return the verified kernel ABI; reading old artifacts does not rewrite them."""
    from .compiler import check_lds_capacity
    lowered = read_verified_variant(directory)
    check_lds_capacity(lowered.metadata)
    stored = lowered.directory / 'kernel-abi.json'
    manifest = json.loads((lowered.directory / 'manifest.json').read_text())
    if stored.is_file() and 'kernel-abi.json' in manifest['files']:
        return json.loads(stored.read_text())
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    context = ir.context(); ir.load_dialects(context)
    HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(context)
    module = ir.parse_mlir_module(str(lowered.directory / 'final.ttgir'), context)
    module.context = context
    return json.loads(hcu.layout.facts(module))['arguments']
