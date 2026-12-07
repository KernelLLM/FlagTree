"""Experimental comparison of explicit LDS versions in verified normal TTGIR.

Inputs use the standard MLIR printer and closed synchronous loop scope. The
normal TTGIR remains unchanged. No device timing, machine code, or pool rows
are needed. Existing kernel-wide admission remains the caller's responsibility.
"""
from argparse import Namespace
from collections import Counter, defaultdict
from hashlib import sha256
import json
import operator
import re

from .layout_transport_estimate import lds_phase, physical_profile

NAME=r'%[\w.$-]+(?:#\d+)?'
NAME_FIND=re.compile(NAME)
DEFINITION=re.compile(rf'^(?P<lhs>{NAME})(?::\d+)? = (?P<rhs>.*)$')
INT_CONST=re.compile(r'^arith.constant (-?\d+) : (?:i(\d+)|index)\b')
INDEX=re.compile(rf'^ttg.memdesc_index ({NAME})\[({NAME})\] : ')
MEMDESC=re.compile(r'!ttg\.memdesc<([0-9x]+)(?:f|i|bf)\w*')
OPS=('ttg.local_load','ttg.local_store','ttg.local_alloc','ttg.local_dealloc')
BINARY={'arith.addi':operator.add,'arith.subi':operator.sub,'arith.muli':operator.mul}
COMPARE={'slt':operator.lt,'sle':operator.le,'sgt':operator.gt,'sge':operator.ge,'eq':operator.eq,'ne':operator.ne}


def structural(text):
    lines=[(index,len(s)-len(s.lstrip()),s.strip()) for index,s in enumerate(text.splitlines())]
    if sum('tt.func public' in s for _,_,s in lines)!=1 or any(
          re.search(r'\b(?:tt\.call|cf\.(?:br|cond_br)|ttg\.async_\w+|hcug\.async_\w+|scf\.while|ttg\.local_atomic\w*)\b',s)
          for _,_,s in lines):
        raise ValueError('outside closed single-function synchronous LDS scope')
    loops=[(i,depth,DEFINITION.match(s)) for i,depth,s in lines if re.search(r'\bscf\.for ',s)]
    if len(loops)!=1 or loops[0][2] is None:
        raise ValueError('need one structured loop carrying its memdesc values')
    first,depth,header=loops[0]; header_body=header['rhs']
    bind=re.match(rf'^scf\.for ({NAME}) = ({NAME}) to ({NAME}) step ({NAME}) iter_args\(([^)]*)\)',header_body)
    if not bind:
        raise ValueError('loop SSA header did not match closed syntax')
    carried=[tuple(NAME_FIND.findall(part)) for part in bind[5].split(',')]
    if not carried or any(len(pair)!=2 for pair in carried):
        raise ValueError('unbound loop arguments')
    yields=[(i,s) for i,d,s in lines if i>first and d==depth+2 and s.startswith('scf.yield ')]
    end,tokens=next(iter(yields),(None,None))
    if end is None:
        raise ValueError('direct loop yield missing')
    exit_values=NAME_FIND.findall(tokens.split(' :',1)[0])
    if len(exit_values)!=len(carried):
        raise ValueError('loop carry arity changed')
    definitions={}; local=[]
    for idx,indent,line in lines:
        if line.startswith('#') or line.startswith('//'):continue
        assign=DEFINITION.match(line); op=(assign['rhs'] if assign else line).split(' ',1)[0]
        if assign:
            definitions[assign['lhs']]=(idx,assign['rhs'])
        if op not in OPS:
            continue
        segment='loop' if first<idx<end else ('prologue' if idx<first else 'tail')
        if indent!=(depth+2 if segment=='loop' else depth):
            raise ValueError('explicit LDS inside unresolved structured control')
        raw=assign['rhs'] if assign else line
        operands=NAME_FIND.findall(raw.split(' :',1)[0]); shape=MEMDESC.search(raw)
        if shape is None:
            raise ValueError('LDS descriptor lacks a static shape')
        if op=='ttg.local_alloc' and not operands:
            continue
        if op=='ttg.local_alloc':
            raise ValueError('initialized LDS allocation outside version proof')
        if op=='ttg.local_dealloc':
            continue
        stated='read' if op=='ttg.local_load' else 'write'
        if len(operands)!=(1 if stated=='read' else 2):
            raise ValueError('tokened or unrecognized explicit LDS access')
        local.append(dict(line=idx,op=op,descriptor=operands[-1],direction=stated,segment=segment,shape=shape[1]))
    if not all(any(x['segment']==name and x['direction']=='read' for x in local) for name in ('loop','tail')):
        raise ValueError('structured pipelined LDS reads not seen in both body and tail')
    return dict(definitions=definitions,local=local,carry=carried,exit_names=exit_values,loop_result=header['lhs'],
                iv=bind[1],lower=bind[2],upper=bind[3],step=bind[4])


def resolve(name,definitions,env,limit=64):
    if name in env:
        return env[name]
    if limit<=0 or name not in definitions:
        return None
    idx,expr=definitions[name]
    if match:=INT_CONST.match(expr):
        return int(match[1])
    if expr.startswith('ttg.local_alloc ') and (shape:=MEMDESC.search(expr)):
        dims=[int(v) for v in shape[1].strip('x').split('x')]
        return ('allocation',idx,dims[0],tuple(dims[1:])) if len(dims)>1 else None
    lookup=lambda ref:resolve(ref,definitions,env,limit-1)
    if match:=INDEX.match(expr):
        alloc,index=lookup(match[1]),lookup(match[2]); dims=MEMDESC.findall(expr)
        if alloc and alloc[0]=='allocation' and isinstance(index,int) and 0<=index<alloc[2] and len(dims)==2:
            shape=tuple(map(int,dims[-1].strip('x').split('x')))
            if shape==alloc[3]:return ('subview',alloc[1],index,shape)
        return None
    op=expr.split(' ',1)[0]
    if op not in BINARY and op not in ('arith.select','arith.cmpi'):
        return None
    operands=NAME_FIND.findall(expr.split(' :',1)[0]); values=[lookup(v) for v in operands]
    if not all(isinstance(v,int) for v in values):
        return None
    if op in BINARY and len(values)==2:
        result=BINARY[op](*values)
        bits=re.search(r' : i(\d+)\b',expr)
        if bits and -2**(int(bits[1])-1)<=result<2**(int(bits[1])-1):return result
        return None
    if op=='arith.select' and len(values)==3:
        return values[1] if values[0] else values[2]
    if op=='arith.cmpi' and len(values)==2:
        fn=COMPARE.get(expr.split(' ',2)[1].strip(','))
        return int(fn(*values)) if fn else None
    return None


def version_graph(parsed,trips,closure):
    native=sorted((op for op in closure['operations'] if op['transport_kind']=='explicit-local'),key=lambda op:op['operation'])
    for text,packet in zip(parsed['local'],native,strict=True):
        stack=packet['frequency']; loop=text['segment']=='loop'
        if (not packet.get('available') or packet['operation_name']!=text['op'] or packet['read']!=(text['direction']=='read')
                or ('/scf.for.' in stack['control_region'])!=loop
                or stack['known_loop_trips']!=([trips] if loop else []) or stack['unknown_loop_depth'] or stack['unknown_branch_depth']):
            raise ValueError('textual LDS accesses do not bijectively match native frequency and geometry')
        if MEMDESC.search(packet['descriptor_type'])[1]!=text['shape']:
            raise ValueError('shared descriptor shape differs across closure and TTGIR')
        text['packet']=packet
    definitions=parsed['definitions']; groups=defaultdict(list)
    for x in parsed['local']:groups[x['segment']].append(x)
    env={}; nodes=[]; latest={}; readers=defaultdict(list); edges=Counter()

    def visit(segment,iteration,values):
        for access in groups[segment]:
            view=resolve(access['descriptor'],definitions,values)
            if not isinstance(view,tuple) or view[0]!='subview':
                raise ValueError('descriptor does not resolve to a whole in-range allocation slice')
            identity=view[1:3]; count=len(nodes); packet=access['packet']
            if access['direction']=='write':
                links=([latest[identity]] if identity in latest else [])+readers[identity]
                latest[identity]=count; readers[identity]=[]
            else:
                if identity not in latest:
                    raise ValueError('read before a proved write to the allocation slice')
                witness=latest[identity]; links=[witness]; readers[identity].append(count)
                before=nodes[witness]
                before_iter=before['iteration']; edges[(before['segment'],segment,iteration-before_iter)] += 1
            nodes.append(dict(op_id=packet['operation'],segment=segment,iteration=iteration,bindings=list(identity),
                        predecessor=sorted(set(links)),kind=access['direction'],packet=packet))

    visit('prologue',-1,env)
    carry=parsed['carry']; env={arg:resolve(seed,definitions,{}) for arg,seed in carry}
    iv=parsed['iv']; lo=resolve(parsed['lower'],definitions,{}); step=resolve(parsed['step'],definitions,{})
    for i in range(trips):
        env[iv]=lo+step*i if isinstance(lo,int) and isinstance(step,int) else None
        visit('loop',i,env)
        values=[resolve(name,definitions,env) for name in parsed['exit_names']]
        env={arg:value for (arg,_),value in zip(carry,values,strict=True)}
    if trips==0:
        values=[resolve(seed,definitions,{}) for _,seed in carry]
    r=parsed['loop_result']; tail={f'{r}#{i}':value for i,value in enumerate(values)}
    if len(values)==1:tail[r]=values[0]
    visit('tail',trips,tail)
    return nodes,[dict(writer_stage=a,reader_stage=b,iteration_gap=g,count=n) for (a,b,g),n in sorted(edges.items())]


def price(nodes,profile,width,lds_phase):
    issue=[]; ready=[]; ready_with_sync=[]; serial=[]; partition=min(width,profile['partitions'])
    barrier=profile['parameters']['barrier_latency']
    phase_cache={}
    for node in nodes:
        packet=node['packet']; key=packet['operation']
        if key not in phase_cache:phase_cache[key]=lds_phase(packet,profile,partition)
        i,t,r=phase_cache[key]
        i*=r;t*=r
        pred=node['predecessor']; mask=node['kind']=='read' and bool(pred)
        issue.append(i); ready.append(t+max((ready[k] for k in pred),default=0))
        ready_with_sync.append(t+barrier*mask+max((ready_with_sync[k] for k in pred),default=0)); serial.append(t+barrier*mask)
    return [sum(issue),max(sum(issue),max(ready)),max(sum(issue),max(ready_with_sync)),sum(serial)]


def offsets(dim):
    if dim['size'] != 2**len(dim['bases']) or any(len(base)!=1 or base[0]<0 for base in dim['bases']):
        raise ValueError('not a one-dimensional finite XOR layout')
    result=[0]
    for basis, in dim['bases']:
        result+= [x^basis for x in result]
    return result


def physical_addresses(op):
    dimensions={item['dimension']:offsets(item) for item in op['relative_mapping']}
    if dimensions.keys()!={'register','lane','warp'}:
        raise ValueError('unexpected physical dimensions')
    reg,lane,waves=(dimensions[i] for i in ('register','lane','warp'))
    if len(waves)!=op['physical_waves'] or len(reg)*len(lane)*len(waves)>2**20:
        raise ValueError('closed offset enumeration budget exceeded')
    lane_offsets={r^l for r in reg for l in lane}
    result={}
    for w,b in enumerate(waves):
        for x in lane_offsets:
            at=x^b; result[at]=result.get(at,0)|(1<<w)
    return result


def dependence(write,read):
    out=Counter();remote=0
    for offset,readers in read.items():
        writer=write.get(offset,0)
        while readers:
            wave=readers&-readers;readers^=wave
            if writer==wave:out['proved_same_wave']+=1
            elif writer and not writer & wave:out['proved_other_wave']+=1;remote|=wave
            elif writer & wave:out['writer_replica_ambiguous']+=1
            else:out['uncovered']+=1
    return dict(out)|dict(reader_waves_with_proved_remote=remote.bit_count())



def score_local_versioned_lds(normal, execution_context, resource_profile, accepted_rows, native,
                              *, expected_normal_and_abi_sha256):
    """Return the explicit LDS version and timing evidence at a frozen boundary.

    The independently measured nominal/conservative additions are supplied by the
    caller. A closed loop and an exclusive local writer for every read are needed
    to qualify. Missing data returns an unqualified receipt.
    """
    content = normal.str_nodebug()
    abi = json.dumps(normal.get_tensordesc_metadata(), sort_keys=True, separators=(',', ':'))
    identity = sha256((abi + '\n' + content).encode()).hexdigest()
    result = dict(normal_and_abi_sha256=identity, qualified=False, backend_lowering_calls=0)
    if identity != expected_normal_and_abi_sha256 or not normal.verify():
        return dict(result, reason='normal TTGIR or descriptor ABI identity differs')
    try:
        width = normal.get_int_attr('ttg.num-warps')
        if type(width) is not int or width <= 0:
            raise ValueError('invalid frozen warp count')
        parsed = structural(content)
        closure = json.loads(native.analyze_current_layout_transport_closure(normal, execution_context))
        if normal.str_nodebug() != content or not closure['available']:
            raise ValueError('native explicit LDS geometry is incomplete or changed the input')
        controls = [op for op in closure['scoped_work']['structured_control'] if op['kind'] == 'scf.for']
        if len(controls) != 1 or not 0 <= controls[0].get('exact_trips', -1) <= 1024:
            raise ValueError('no bounded trip proof for memory SSA')
        trips = controls[0]['exact_trips']
        nodes, edges = version_graph(parsed, trips, closure)
        operations = {p['operation']: p for p in closure['operations'] if p['transport_kind'] == 'explicit-local'}
        occurrences = Counter()
        for node in nodes:
            if node['kind'] == 'read':
                writer_id, = node['predecessor']
                writer = nodes[writer_id]
                if writer['kind'] != 'write' or writer['bindings'] != node['bindings']:
                    raise ValueError('read has no uniquely bound previous write')
                occurrences[writer['op_id'], node['op_id']] += 1
        addresses = {key: physical_addresses(op) for key, op in operations.items()}
        counts = Counter()
        remote = 0
        for (write, read), instances in occurrences.items():
            relation = dependence(addresses[write], addresses[read])
            remote += instances * bool(relation.pop('reader_waves_with_proved_remote'))
            counts.update({name: instances * n for name, n in relation.items()})
        result.update(version_edges=edges, reads=sum(occurrences.values()), remote_reads=remote,
                      elements_per_read_wave=dict(counts), exact_loop_trips=trips)
        device = physical_profile(Namespace(layout_analytic_resource_fallback_profile=resource_profile))
        timings = []
        for scenario in ('nominal', 'conservative'):
            rows = accepted_rows[scenario]
            additions = {(row['direction'], row['lane_bytes'], row['bank_rounds']): row for row in rows}
            if len(additions) != len(rows) or device['lds'].keys() & additions.keys():
                raise ValueError('independent LDS prices duplicate or override deployed rows')
            configured = device | dict(lds=device['lds'] | additions)
            timings.extend(price(nodes, configured, width, lds_phase))
        result['lds_score_ns'] = timings
        result['qualified'] = bool(occurrences and counts.keys() == {'proved_same_wave'})
        result['reason'] = None if result['qualified'] else 'unproved exclusive own-wave explicit LDS supply'
        return result
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        return dict(result, reason=str(error))


def compare_local_versioned_lds(reference, alternative):
    """Provide the extra guard after the existing static pressure comparison."""
    if not reference['qualified'] or not alternative['qualified']:
        return 'explicit versioned LDS is not proved local to each wave'
    if reference['version_edges'] != alternative['version_edges']:
        return 'explicit LDS version dependency shapes differ'
    before, after = reference.get('lds_score_ns'), alternative.get('lds_score_ns')
    if not before or not after or len(before) != len(after) or any(
            not new <= old + 1e-9 for old, new in zip(before, after, strict=True)):
        return 'explicit LDS dose is incomplete or grows in a frozen endpoint'
    return None
