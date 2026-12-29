"""Address lowering for ordinary TTGIR and disposable sector projections."""


def address_options(options):
    from triton import knobs

    return dict(arch=options.arch, buffer_ops=knobs.hcu.use_buffer_ops,
                buffer_atomics=knobs.hcu.use_buffer_atomics,
                small_tensor_range=knobs.hcu.buffer_ops_analyze_small_tensor_range)


def add_address_passes(pm, options):
    from triton._C.libtriton import hcu

    hcu.passes.ttgpuir.add_layout_address_passes(pm, **address_options(options))


def tensor_reads_map_to_buffer(module, options):
    """Run the ordinary address passes on a disposable projected module."""
    from triton._C.libtriton import ir

    def counts():
        reads = {"tt.load": 0, "hcug.buffer_load": 0}

        def visit(op):
            name = op.get_name()
            if name in reads and str(op.get_result(0).get_type()).startswith("tensor<"):
                reads[name] += 1

        module.walk(visit)
        return reads

    before = sum(counts().values())
    if not before or not address_options(options)["buffer_ops"]:
        return False
    manager = ir.pass_manager(module.context)
    add_address_passes(manager, options)
    manager.run(module, "early-sector-buffer-eligibility")
    return module.verify() and counts() == {"tt.load": 0, "hcug.buffer_load": before}
