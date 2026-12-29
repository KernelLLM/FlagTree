"""Regression checks against the actual native HCU projection and structural beam."""

from hashlib import sha256
from pathlib import Path
import json
import pytest

pytest.importorskip("triton._C.libtriton.hcu")
from triton._C import libtriton
from triton._C.libtriton import hcu, ir
from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler import HIPBackend
from triton.backends.hcu.layout_unified_scoring import STAGE


ATTRS = ('"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, '
         'ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32')
STORE = 'tt.store %out, %one : !tt.ptr<i32>'


def for_loop(upper, work, induction='%i'):
    return f'scf.for {induction} = %zero to {upper} step %one : i32 {{\n  {work}\n}}'


def write_program(path, body):
    path.write_text(f'''module attributes {{{ATTRS}}} {{
  tt.func public @trial(%out: !tt.ptr<i32>, %n: i32, %guard: i1) {{
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %ten = arith.constant 10 : i32
    %long = arith.constant 24 : i32
    %tile = arith.constant 128 : i32
    %false = arith.constant false
    %raw = tt.load %out : !tt.ptr<i32>
    %unknown = arith.cmpi slt, %raw, %zero : i32
    {STORE}
    {body}
    tt.return
  }}
}}
''')


def binding(trips, guard):
    return json.dumps(dict(schema='hcu-layout-execution-context-v1',origin='jit.bound_args+grid',
                           launch_arity=3,grid=[1,1,1],
                           arguments=[dict(index=0,path=[0],kind='pointer',tensor=dict(element_bytes=4,shape=[1],strides=[1])),
                                      dict(index=1,path=[1],kind='integer',value=trips,bits=32,unsigned=False),
                                      dict(index=2,path=[2],kind='integer',value=guard,bits=1,unsigned=True)]))


def main(source, evidence, native_sha):
    path = Path(libtriton.__file__).resolve()
    assert sha256(path.read_bytes()).hexdigest() == native_sha
    profile = (source/'third_party/hcu/backend/layout_prices/PROFILE.json').read_text()
    assert json.loads(profile)['structural_service_demand']
    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget('hip','gfx936',64)).load_dialects(ctx)
    evidence.mkdir()
    cases = {
        'proven-zero': (for_loop('%zero',STORE), binding(24,0), 0),
        'proven-ten': (for_loop('%ten',STORE), binding(24,0), 10),
        'proven-twenty-four': (for_loop('%long',STORE), binding(24,0), 24),
        'bound-scalar-twenty-four': (for_loop('%n',STORE), binding(24,0), 24),
        'unresolved-for': (for_loop('%raw',STORE), binding(24,0), None),
        'proven-zero-times-unknown': (for_loop('%zero',for_loop('%raw',STORE,'%j')), binding(24,0), 0),
        'proven-ten-times-unknown': (for_loop('%ten',for_loop('%raw',STORE,'%j')), binding(24,0), None),
        'unknown-if': (f'scf.if %unknown {{ {STORE} }}', binding(24,0), None),
        'bound-false-branch': (f'scf.if %guard {{ {for_loop("%raw",STORE)} }}', binding(24,0), 0),
        'bounded-for': ('''%difference = arith.subi %raw, %n : i32
    %nn = arith.maxsi %difference, %zero : i32
    %bound = arith.divsi %nn, %tile : i32
    '''+for_loop('%bound',STORE), binding(24,0), None),
        'zero-while': (f'''scf.while : () -> () {{
      scf.condition(%false)
    }} do {{
      {STORE}
      scf.yield
    }}''', binding(24,0), 0),
    }
    expected = {}
    for name,(body,context,repetitions) in cases.items():
        program = evidence/(name+'.ttgir')
        write_program(program,body)
        mod = ir.parse_mlir_module(str(program),ctx)
        assert mod.verify()
        result = json.loads(hcu.projected_structural_service(mod,context,profile,[1,1,1]))
        assert result['available'] and 'unknown_loop_trips' not in result, (name,result)
        physical = result['physical_wave_work']
        assert bool(physical['per_control_region_invocation'])
        assert result['aggregate_execution_available'] == (repetitions is not None), (name,result)
        assert physical['aggregate_execution_available'] == (repetitions is not None)
        closure = json.loads(hcu.analyze_current_layout_transport_closure(mod,context))
        control = closure['scoped_work']['structured_control']
        if repetitions is not None:
            packet_count = result['per_cta']['vmem_wave_packets']
            assert packet_count == 2+repetitions, (name,packet_count)
            if name.startswith('proven-') or name.startswith('bound-scalar'):
                assert control[0]['exact_trips']==repetitions
            if name=='bound-false-branch':
                assert control[0]['exact_condition'] is False
            if name=='zero-while':
                assert result.get('wave_exposure') and result.get('structured_ready_window',{}).get('possible-active',{}).get('available',True)
        else:
            assert 'service_demand_ns' not in result and 'per_cta' not in result and 'per_cta' not in physical
            if name=='unresolved-for':
                assert 'exact_trips' not in control[0]
                assert any('scf.for' in key for key in physical['per_control_region_invocation'])
                beam = json.loads(hcu.run_early_layout_search(mod,context,profile,[1,1,1],'a'*64,trials=1,
                                  candidates=1,beam_width=1,allow_profile_assumptions=True,structural_beam_only=True))
                seed, = beam['trials']
                assert seed['ir_legal'] and seed['structural_score']['available']
                assert not seed['structural_score']['aggregate_execution_available']
                assert seed['structural_score']['input_sha256']==seed['structural_input_sha256']
            if name=='bounded-for':
                dynamic = result['dynamic_control']
                loop, = dynamic['loops']
                assert (loop['min_trips'],loop['max_trips']) == (0,2147483647//128)
                assert 'trips_by_scenario' not in loop and dynamic['scenarios']=={} and dynamic['unmodeled_control']
        expected[name] = dict(aggregate=result['aggregate_execution_available'], controls=control,
                              visit_regions=list(physical['per_control_region_invocation']),
                              vmem_wave_packets=result.get('per_cta',{}).get('vmem_wave_packets'),
                              loop_bounds=result.get('dynamic_control',{}).get('loops',[]))
    (evidence/'NATIVE-VISIT-TESTS.json').write_text(json.dumps(dict(native_path=str(path),native_sha256=native_sha,
        profile_sha256=sha256(profile.encode()).hexdigest(),checks=expected),indent=2,sort_keys=True)+'\n')
    print(f'{len(expected)} native controls verified on {native_sha}',flush=True)


def test_native_control_visits(tmp_path):
    root = Path(__file__).resolve().parents[4]
    native = Path(libtriton.__file__).resolve()
    main(root, tmp_path / "native-visits", sha256(native.read_bytes()).hexdigest())


def test_shared_singleton_masks_require_a_read_only_prefix(tmp_path):
    from triton.backends.hcu.layout_source_visits import map_normal_visits, observe_source_visits

    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(ctx)
    bound = json.dumps(dict(schema='hcu-layout-execution-context-v1', origin='jit.bound_args+grid',
                            launch_arity=3, grid=[2, 1, 1], arguments=[
                                dict(index=i, path=[i], kind='pointer', tensor=dict(element_bytes=4, shape=[2], strides=[1]))
                                for i in (0, 1)] + [dict(index=2, path=[2], kind='integer', value=1, bits=32, unsigned=False)]),
                       sort_keys=True, separators=(",", ":"))

    def module(name, *, prefix='', duplicate='', mask='slt', comparison='sgt', fallback=7, pointer='%input',
               attributes='', reducer='maxsi', length=1):
        path = tmp_path / (name + '.ttir')
        path.write_text(f'''module {{
  tt.func public @kernel(%input: !tt.ptr<i32>, %output: !tt.ptr<i32>, %limit: i32) {{
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %pid = tt.get_program_id x : i32
    %mask = arith.cmpi {mask}, %pid, %limit : i32
    %ptr = tt.addptr {pointer}, %pid : !tt.ptr<i32>, i32
    %ptrs = tt.splat %ptr : !tt.ptr<i32> -> tensor<{length}x!tt.ptr<i32>>
    %masks = tt.splat %mask : i1 -> tensor<{length}xi1>
    %other = arith.constant dense<{fallback}> : tensor<{length}xi32>
    {prefix}
    {duplicate}
    %values = tt.load %ptrs, %masks, %other {attributes} : tensor<{length}x!tt.ptr<i32>>
    %count = "tt.reduce"(%values) <{{axis = 0 : i32}}> ({{
      ^bb0(%a: i32, %b: i32):
        %r = arith.{reducer} %a, %b : i32
        tt.reduce.return %r : i32
      }}) : (tensor<{length}xi32>) -> i32
    %active = arith.cmpi {comparison}, %count, %zero : i32
    scf.if %active {{
      scf.for %i = %zero to %count step %one : i32 {{
        tt.store %output, %i : !tt.ptr<i32>
      }}
    }}
    tt.return
  }}
}}
''')
        parsed = ir.parse_mlir_module(str(path), ctx)
        parsed.context = ctx
        assert parsed.verify()
        return parsed

    source = module('source')
    sha = sha256(source.str_nodebug().encode()).hexdigest()
    visit = observe_source_visits(source, hcu, bound, source_sha256=sha)

    def matched(name, **kwargs):
        return map_normal_visits(visit, module(name, **kwargs), hcu, bound, source_sha256=sha, arm_id=name)

    duplicate = '%replica = tt.load %ptrs, %masks, %other : tensor<1x!tt.ptr<i32>>'
    positive = matched('duplicate', duplicate=duplicate)
    assert positive['proved'] and not positive['private_attachments']
    assert [control['kind'] for control in positive['shared_controls']] == ['branch', 'loop']
    cases = {
        'different-other': dict(fallback=8),
        'different-mask': dict(mask='sle'),
        'different-signedness': dict(comparison='ugt'),
        'different-pointer': dict(pointer='%output'),
        'previous-alias-write': dict(prefix='tt.store %input, %one : !tt.ptr<i32>'),
        'previous-conditional-write': dict(prefix='scf.if %mask { tt.store %input, %one : !tt.ptr<i32> }'),
        'volatile': dict(attributes='{isVolatile = true}'),
        'custom-combiner': dict(reducer='subi'),
        'two-elements': dict(length=2),
    }
    for case, kwargs in cases.items():
        negative = matched(case, **kwargs)
        assert negative['proved'] and not negative['shared_controls'] and negative['private_attachments'], case
