"""Opt-in typical stage price for a fully matched single-depth paged BF16 dot."""

from hashlib import sha256
import json
from math import prod
import re

from ..registry import MODELS


POLICY = "ordinary_paged_bf16_matrix_typical_time_v1"
ENV = MODELS["linked_matrix_price"].setting
VALUE = r"%[\w.]+"
VARIABLE = re.compile(VALUE)
ASSIGNMENT = re.compile(rf"^\s*({VALUE}) = ([^\n]+)$", re.M)
LAYOUT = re.compile(r"^(#\w+) = (#[^\n]+)$", re.M)
ALIAS = re.compile(r"#[A-Za-z_]\w*(?![\w.])")
VECTOR_READ = re.compile(rf"^hcug\.buffer_load ({VALUE})\[[^\n]+ : tensor<(16x128xbf16|128x32xbf16|32xi32), (.+)>$")
SCALAR_READ = re.compile(r"^tt\.load .* : !tt\.ptr<(i32|i64)>$")
STORE = re.compile(rf"^\s*hcug\.buffer_store ({VALUE}), ({VALUE})\[[^\n]+ : tensor<32xf32, (.+)>$", re.M)
UNSUPPORTED = re.compile(r"\b(?:scf\.(?:for|while|parallel)|cf\.(?:br|cond_br)|tt\.call|inline_asm)\b")


def data():
    from ..calibration.linked_matrix_price_data import INDEPENDENT_PRICE
    return INDEPENDENT_PRICE


def binding_document(value):
    return json.loads(value) if isinstance(value, str) else value


def arguments(current):
    return {f"%arg{r['index']}":r for r in current['arguments']}


def eligible_context(execution_context):
    """Quick binding check before reading the frozen ordinary candidate modules."""
    try:
        context = binding_document(execution_context)
        if context['schema'] != 'hcu-layout-execution-context-v1':
            return None
        rows, tiles, z = context['grid']
        if rows <= 0 or tiles <= 0 or z != 1:
            return None
        shapes = [row['tensor']['shape'] for row in context['arguments'] if row['kind'] == 'pointer']
        if [rows,4,128] not in shapes or [rows,32*tiles] not in shapes:
            return None
        if not any(len(shape)==4 and shape[1:] == [16,1,128] for shape in shapes):
            return None
        if not any(len(shape)==2 and shape[1] == 2*tiles for shape in shapes):
            return None
        return rows*tiles
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def graph_key(text, evidence, execution_context=None):
    """Read only the ordinary SSA and native matrix transport ownership proof."""
    if 'ttg.target = "hip:gfx936"' not in text or UNSUPPORTED.search(text):
        raise ValueError('unpriced architecture or control flow')
    if (not evidence['complete'] or not evidence['input_unchanged'] or evidence['backend_lowering_calls']
            or evidence['input_sha256'] != sha256(text.encode()).hexdigest()):
        raise ValueError('missing identity-matched native matrix transport')
    [dot] = evidence['dots']
    [path] = evidence['operand_paths']
    if path['loop_depth'] or text.count('"tt.reduce"')!=1 or text.count('ttg.local_alloc')!=2 or text.count('ttg.local_load')!=2:
        raise ValueError('requires a single matrix with two operand supplies and one output reduction')
    sources = dict(ASSIGNMENT.findall(text))
    reads = [(name,VECTOR_READ.match(body)) for name,body in sources.items() if body.startswith('hcug.buffer_load ')]
    scalar = [(name,SCALAR_READ.match(body)) for name,body in sources.items() if body.startswith('tt.load ')]
    if (len(reads)!=4 or not all(match for _,match in reads) or len(scalar)!=3 or not all(match for _,match in scalar)
            or sorted(match[1] for _,match in scalar)!=['i32','i64','i64']):
        raise ValueError('unpriced scalar or vector access topology')
    [q] = [(name,m) for name,m in reads if m[2]=='16x128xbf16']
    [k] = [(name,m) for name,m in reads if m[2]=='128x32xbf16']
    pages = [(name,m) for name,m in reads if m[2]=='32xi32']
    if len(pages)!=2 or len({m[1] for _,m in pages})!=1:
        raise ValueError('expected two views of one page table')
    [(store,output,output_layout)] = STORE.findall(text)

    def ancestors(value):
        visited=set()
        pending=[value]
        while pending:
            name=pending.pop()
            if name in visited:
                continue
            visited.add(name)
            body=sources.get(name)
            if body:
                pending.extend(VARIABLE.findall(body.split(' : ',1)[0]))
        return visited

    [matrix_page] = [(name,m) for name,m in pages if name in ancestors(k[0])]
    [result_page] = [(name,m) for name,m in pages if name!=matrix_page[0] and name in ancestors(store)]
    [mat] = [value for value,body in sources.items() if body.startswith('tt.dot ')]
    if not {q[0],k[0]}.issubset(ancestors(mat)):
        raise ValueError('unpriced matrix operand provenance')
    [relu] = [value for value,body in sources.items() if body.startswith(('arith.maximumf ','arith.maxnumf ')) and mat in VARIABLE.findall(body)]
    [reduce] = [value for value,body in sources.items() if body.startswith('"tt.reduce"(') and 'axis = 0' in body]
    if relu not in VARIABLE.findall(sources[reduce]) or reduce not in ancestors(store):
        raise ValueError('unpriced matrix result consumer')
    if not all({name for name,_ in scalar}.issubset(ancestors(read)) for read,_ in pages):
        raise ValueError('two page views lack a common request/length dependency')

    aliases = dict(LAYOUT.findall(text))
    def layout(name):
        return ALIAS.sub(lambda item: aliases.get(item[0],item[0]),name)

    if execution_context is not None:
        check_binding(execution_context, sources, q[1][1], k[1][1], matrix_page[1][1],output)
    physical = dict(dot={name:value for name,value in dot.items() if name!='operation'},
                    q_layout=layout(q[1][3]), k_layout=layout(k[1][3]), output_layout=layout(output_layout),
                    matrix_page_layout=layout(matrix_page[1][3]), result_page_layout=layout(result_page[1][3]))
    return sha256(json.dumps(physical,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def check_binding(execution_context,sources,q,k,pages,out):
    context=binding_document(execution_context)
    by_value=arguments(context)
    rows,tiles,_=context['grid']

    def tensor(pointer):
        while pointer in sources and sources[pointer].startswith('tt.addptr '):
            pointer=VARIABLE.search(sources[pointer])[0]
        return by_value[pointer]['tensor']

    expected=[([rows,4,128],[512,128,1],2),([2*rows*tiles,16,1,128],[2048,128,128,1],2),
              ([rows,2*tiles],[2*tiles,1],4),([rows,tiles*32],[tiles*32,1],4)]
    for pointer,(shape,stride,elem) in zip((q,k,pages,out),expected,strict=True):
        value=tensor(pointer)
        if (value['shape'],value['strides'],value['element_bytes'])!=(shape,stride,elem):
            raise ValueError('unpriced page, row, operand or output binding')
        if value['base_allocation_bytes'] < prod(shape)*elem:
            raise ValueError('incomplete bound backing allocation')


def price_at(calibration, key, grid):
    entries = calibration['prices'].get(key)
    if not entries:
        return None
    lower = max((row for row in entries if row['grid']<=grid),key=lambda row:row['grid'],default=None)
    upper = min((row for row in entries if row['grid']>=grid),key=lambda row:row['grid'],default=None)
    if not lower or not upper or any(row['typical_ns'] is None for row in (lower,upper)):
        return None
    if lower['grid']==upper['grid']:
        return lower['typical_ns']
    part=(grid-lower['grid'])/(upper['grid']-lower['grid'])
    return (1-part)*lower['typical_ns']+part*upper['typical_ns']


def quote_candidates(normal_by_candidate,current,execution_context,native):
    """Retain only calibrated physical matches; never extrapolate a grid."""
    calibration=data()
    grid=eligible_context(execution_context)
    report=dict(model={'policy':POLICY},current=current,selected=None,grid=grid,
                calibration=calibration['training_sha256'],missing=[],candidates=[])
    if grid is None:
        return dict(report,reason='unsupported launch context')
    for key,module in normal_by_candidate:
        if module is None:
            report['missing'].append(dict(identity=key,reason='missing frozen ordinary TTGIR'))
            continue
        try:
            text=module.str_nodebug()
            evidence=json.loads(native.projected_mmac_replica_facts(module,False))
            physical=graph_key(text,evidence,execution_context)
            quote=price_at(calibration,physical,grid)
        except (AttributeError,KeyError,RuntimeError,TypeError,ValueError) as error:
            report['missing'].append(dict(identity=key,reason=str(error)))
            continue
        if quote is None:
            reason='missing physical key' if physical not in calibration['prices'] else 'missing independently qualified neighbors'
            report['missing'].append(dict(identity=key,physical_key=physical,reason=reason))
            continue
        report['candidates'].append(dict(identity=key,physical_key=physical,predicted_ns=quote))
    return report


def choose_linked_matrix_price(normal_by_candidate,current,execution_context,native):
    """Price only matched candidates, using the caller's existing choice as baseline."""
    report = quote_candidates(normal_by_candidate,current,execution_context,native)
    if "reason" in report:
        return None,report
    [baseline]=[item['predicted_ns'] for item in report['candidates'] if item['identity']==current] or [None]
    if baseline is None:
        return None,dict(report,reason='unpriced current choice')
    def rank(item):
        identity=item['identity']
        return item['predicted_ns'],identity!=current,identity[1],item['physical_key']
    best=min(report['candidates'],key=rank)
    for item in report['candidates']:
        item['speedup_over_current']=baseline/item['predicted_ns']
    ratio=best['speedup_over_current']
    if ratio<=1.10:
        return None,dict(report,reason='below minimum benefit',best_speedup=ratio)
    report.update(selected=best['identity'],reason='independent linked matrix price',best_speedup=ratio)
    return best['identity'],report
