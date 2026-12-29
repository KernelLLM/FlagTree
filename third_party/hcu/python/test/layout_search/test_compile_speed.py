import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, FrozenInstanceError
from unittest.mock import Mock, patch
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
cache_mod = importlib.import_module(PACKAGE_NAME + '.stage_cache')
workers = importlib.import_module(PACKAGE_NAME + '.persistent_workers')
engine = importlib.import_module(PACKAGE_NAME + '.compiler')
propagation = importlib.import_module(PACKAGE_NAME + '.propagation')


FAKE_SERVER = r'''
import os,sys,json,time,subprocess
from pathlib import Path
fd=int(sys.argv[sys.argv.index('--control-fd')+1]);count=0
for line in sys.stdin:
    item=json.loads(line);request=json.loads(Path(item['request']).read_text());count+=1
    child=None
    if request.get('action')=='child-exit':child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
    if request.get('action')=='crash':os._exit(7)
    if request.get('action')=='sleep':time.sleep(30)
    ack={'request':item['request'],'returncode':1 if request.get('action')=='fail' else 0}
    Path(item['log']).write_text('native task '+str(count))
    if not ack['returncode']:Path(item['response']).write_text(json.dumps({'pid':os.getpid(),'count':count,'child_pid':child.pid if child else None}))
    os.write(fd,(json.dumps(ack)+'\n').encode())
    if child is not None:os._exit(0)
'''


class PersistentPoolTests(unittest.TestCase):
    def fixture(self, root, **kwargs):
        script = root / 'server.py'; script.write_text(FAKE_SERVER)
        return workers.NativeWorkerPool(root / 'pool', command=[sys.executable, '-B', str(script)], **kwargs)

    def task(self, pool, root, ordinal, action=None, timeout=10, preferred_pid=None):
        directory = root / str(ordinal); directory.mkdir()
        request = directory / 'request.json'; request.write_text(json.dumps({'action': action}))
        response = directory / 'response.json'
        ack = pool.execute(request, response, directory / 'worker.log', deadline=time.monotonic()+timeout, preferred_pid=preferred_pid)
        return ack, json.loads(response.read_text()) if response.exists() else None

    def test_two_servers_reused_without_protocol_or_log_collisions(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.fixture(root) as pool, ThreadPoolExecutor(max_workers=2) as executor:
                results=list(executor.map(lambda i:self.task(pool,root,i),range(40)))
                self.assertEqual(len({result[1]['pid'] for result in results}),2)
                self.assertEqual(sum(slot.generations for slot in pool.slots),2)
                self.assertEqual(len(list(root.glob('*/worker.log'))),40)
                self.assertTrue(all(ack['returncode']==0 for ack,_ in results))
                _, recent = self.task(pool, root, 40)
                other_pid, = {result['pid'] for _, result in results} - {recent['pid']}
                _, preferred = self.task(pool, root, 41, preferred_pid=other_pid)
                self.assertEqual(preferred['pid'], other_pid)
            self.assertTrue(pool.closed)

    def test_request_error_is_not_worker_death(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.fixture(root,size=1) as pool:
                ack,_=self.task(pool,root,0,'fail');self.assertEqual(ack['returncode'],1)
                _,result=self.task(pool,root,1)
                self.assertEqual(result['count'],2)
                self.assertEqual(pool.slots[0].generations,1)

    def test_closing_a_reaped_server_still_kills_its_compiler_child(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.fixture(root,size=1) as pool:
                _,result=self.task(pool,root,0,'child-exit')
                pool.slots[0].process.wait(timeout=2)
                pool.close()
                status=Path('/proc/%d/stat'%result['child_pid'])
                for _ in range(100):
                    try:state=status.read_text().rsplit(')',1)[1].split()[0]
                    except FileNotFoundError:break
                    if state=='Z':break
                    time.sleep(.01)
                else:self.fail('Compiler child survived its reaped server')

    def test_serial_discovery_and_affinity_keep_only_one_server_warm(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.fixture(root) as pool:
                _, first = self.task(pool, root, 0)
                _, second = self.task(pool, root, 1)
                self.assertEqual(first['pid'], second['pid'])
                _, repeated = self.task(pool, root, 2, preferred_pid=first['pid'])
                self.assertEqual(repeated['pid'], first['pid'])
                self.assertEqual(repeated['count'], 3)
                self.assertEqual(sum(slot.generations for slot in pool.slots), 1)

    def test_crash_restarts_only_failed_server(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.fixture(root,size=1) as pool:
                with self.assertRaises(workers.WorkerFailure):self.task(pool,root,0,'crash')
                _,result=self.task(pool,root,1)
                self.assertEqual(result['count'],1)
                self.assertEqual(pool.slots[0].generations,2)

    def test_timeout_reaps_server_and_next_request_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.fixture(root,size=1) as pool:
                start=time.monotonic()
                with self.assertRaises(TimeoutError):self.task(pool,root,0,'sleep',timeout=.15)
                self.assertLess(time.monotonic()-start,3)
                _,result=self.task(pool,root,1)
                self.assertEqual(result['count'],1)

    def test_recycling_is_bounded_and_close_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pool=self.fixture(root,size=1,max_requests=2)
            try:
                results=[self.task(pool,root,i)[1] for i in range(5)]
                self.assertEqual([r['count'] for r in results],[1,2,1,2,1])
                self.assertEqual(pool.slots[0].generations,3)
                process=pool.slots[0].process
            finally:pool.close();pool.close()
            self.assertIsNotNone(process.poll())
            with self.assertRaises(workers.WorkerFailure):self.task(pool,root,9)

    def test_discarded_collection_does_not_pin_idle_servers_until_exit(self):
        import gc,weakref
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pool=self.fixture(root,size=1)
            self.task(pool,root,0);process=pool.slots[0].process;reference=weakref.ref(pool)
            del pool;gc.collect()
            self.assertIsNone(reference())
            self.assertIsNotNone(process.poll())

    def test_native_buffered_stdout_is_preserved_in_its_task_log(self):
        import ctypes
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'native.log'
            with workers.task_output(path):
                ctypes.CDLL(None).printf(b'native-buffered-without-newline')
            self.assertEqual(path.read_text(),'native-buffered-without-newline')

    def test_invalid_concurrency(self):
        for value in (0, workers.MAX_NATIVE_JOBS + 1, True):
            with self.assertRaises(ValueError):workers.NativeWorkerPool('/unused',size=value)
        with workers.NativeWorkerPool('/unused', size=workers.MAX_NATIVE_JOBS) as pool:
            self.assertEqual(len(pool.slots), workers.MAX_NATIVE_JOBS)


class StrongStageCacheTests(unittest.TestCase):
    def test_hit_does_not_recompute_and_inputs_are_bound(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=cache_mod.StageCache(temp);build=Mock(return_value={'output':b'actual compiler result'})
            self.assertFalse(cache.resolve('llvm',{'compiler':'a','input':'x'},build)[1])
            self.assertTrue(cache.resolve('llvm',{'compiler':'a','input':'x'},build)[1])
            self.assertFalse(cache.resolve('llvm',{'compiler':'b','input':'x'},build)[1])
            self.assertEqual(build.call_count,2)

    def test_concurrent_same_key_is_single_writer(self):
        with tempfile.TemporaryDirectory() as temp:
            calls=[]
            def build():calls.append(1);time.sleep(.05);return {'output':b'bytes'}
            def run(_):return cache_mod.StageCache(temp).resolve('isa',{'id':'same'},build)
            with ThreadPoolExecutor(max_workers=2) as executor:results=list(executor.map(run,range(2)))
            self.assertEqual(len(calls),1)
            self.assertEqual(sorted(hit for _,hit in results),[False,True])

    def test_published_readers_rehash_simultaneously_without_flock(self):
        with tempfile.TemporaryDirectory() as temp:
            cache_mod.StageCache(temp).resolve('isa', {}, lambda: {'output': b'assembly'})
            both_reading = threading.Barrier(2, timeout=5)
            original = cache_mod.read_stable

            def read(path):
                if path.name == 'output':
                    both_reading.wait()
                return original(path)

            def run(_):
                cache = cache_mod.StageCache(temp)
                self.assertEqual(cache.resolve('isa', {}, lambda: self.fail('cache hit')), ({'output': b'assembly'}, True))
                self.assertEqual(cache.events[-1]['lock_wait_seconds'], 0)

            with patch.object(cache_mod, 'read_stable', side_effect=read), \
                    patch.object(cache_mod.fcntl, 'flock', side_effect=AssertionError('hot reader took lock')), \
                    ThreadPoolExecutor(max_workers=2) as executor:
                list(executor.map(run, range(2)))

    def test_incomplete_published_entry_is_not_a_miss(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = cache_mod.StageCache(temp)
            cache.resolve('isa', {}, lambda: {'output': b'assembly'})
            (cache._entry('isa', cache.key('isa', {})) / 'output').unlink()
            with self.assertRaises(FileNotFoundError):
                cache.resolve('isa', {}, lambda: self.fail('damaged entry must not be rebuilt'))

    def test_tampered_payload_is_rejected_not_rebuilt(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=cache_mod.StageCache(temp);cache.resolve('llvm',{},lambda:{'output':b'valid'})
            entry=cache._entry('llvm',cache.key('llvm',{}));(entry/'output').write_bytes(b'wrong')
            with self.assertRaises(c.ContractError):cache.resolve('llvm',{},lambda:self.fail('must not overwrite'))

    def test_foreign_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=cache_mod.StageCache(temp);cache.resolve('llvm',{},lambda:{'output':b'valid'})
            entry=cache._entry('llvm',cache.key('llvm',{}));p=entry/'manifest.json';record=json.loads(p.read_text());record['key']='foreign';p.write_text(json.dumps(record))
            with self.assertRaises(c.ContractError):cache.resolve('llvm',{},lambda:{'output':b'valid'})

    def test_symlink_payload_and_entry_rejected(self):
        for kind in ('payload','entry'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root=Path(temp);cache=cache_mod.StageCache(root/'cache');cache.resolve('llvm',{},lambda:{'output':b'valid'})
                entry=cache._entry('llvm',cache.key('llvm',{}))
                if kind=='payload':
                    outside=root/'outside';outside.write_bytes(b'valid');(entry/'output').unlink();(entry/'output').symlink_to(outside)
                else:
                    moved=root/'moved';entry.rename(moved);entry.symlink_to(moved,target_is_directory=True)
                with self.assertRaises(c.ContractError):cache.resolve('llvm',{},lambda:{'output':b'valid'})

    def test_failed_computation_is_retryable_and_unsafe_name_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=cache_mod.StageCache(temp)
            with self.assertRaises(RuntimeError):cache.resolve('llvm',{},Mock(side_effect=RuntimeError('failed')))
            with self.assertRaises(c.ContractError):cache.resolve('llvm',{},lambda:{'../escape':b'bad'})
            self.assertFalse(cache.resolve('llvm',{},lambda:{'output':b'retried'})[1])

    def test_explicit_off_is_a_true_cold_path(self):
        cache=cache_mod.StageCache('off');build=Mock(return_value={'output':b'bytes'})
        self.assertFalse(cache.resolve('llvm',{},build)[1]);self.assertFalse(cache.resolve('llvm',{},build)[1])
        self.assertEqual(build.call_count,2)

    def test_same_size_and_mtime_mutation_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=cache_mod.StageCache(temp)
            cache.resolve('llvm',{},lambda:{'output':b'one'})
            p=cache._entry('llvm',cache.key('llvm',{}))/'output'
            st=p.stat();p.write_bytes(b'two');os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
            with self.assertRaises(c.ContractError):
                cache.resolve('llvm',{},lambda:self.fail('must reject changed sealed bytes'))

    def test_stage_reuses_code_but_preserves_each_variant_trace(self):
        with tempfile.TemporaryDirectory() as temp:
            compiler=engine.KernelCompiler.__new__(engine.KernelCompiler)
            compiler.compilation_identity='strong-toolchain-and-options';compiler.stage_cache=cache_mod.StageCache(temp)
            compiler.codegen_identity=compiler.compilation_identity
            def build(meta):meta['shared']=1024;return 'actual LLVM'
            first={'hash':'recipe1','layout_plan_id':'recipe1','name':'entry'}
            second={'hash':'recipe2','layout_plan_id':'recipe2','name':'entry'}
            self.assertEqual(engine.cached_codegen_stage(compiler.stage_cache, compiler.codegen_identity, 'llvm','same TTGIR',first,lambda:build(first)),'actual LLVM')
            self.assertEqual(engine.cached_codegen_stage(compiler.stage_cache, compiler.codegen_identity, 'llvm','same TTGIR',second,lambda:self.fail('duplicate codegen')),'actual LLVM')
            self.assertEqual(second,{'hash':'recipe2','layout_plan_id':'recipe2','name':'entry','shared':1024})


class ImmutablePlanTests(unittest.TestCase):
    def test_memoized_ids_do_not_change_typed_identity_or_dataclass_fields(self):
        plan=c.KernelPlan('source','snapshot',c.Topology(4),(c.PortChoice('op0',('#a',),('#a',)),),('op0',))
        for value in (plan,c.OperatorPlan('graph',(('call0',plan.id),))):
            fields=asdict(value);expected=type(value).id.func(value)
            with patch.object(c,'identity',wraps=c.identity) as digest:
                self.assertEqual(value.id,expected);self.assertEqual(value.id,expected)
                self.assertLessEqual(digest.call_count,1)
            self.assertEqual(asdict(value),fields)
            with self.assertRaises(FrozenInstanceError):value.__setattr__('unexpected',True)

    def test_specification_copy_has_no_mutable_aliases(self):
        source={'schema':'s','operations':[{'id':'op0','operands':['#a'],'results':['#b']}], 'block_arguments':{'arg':'#a'}}
        result=propagation.clone_specification(source)
        result['operations'][0]['operands'][0]='#changed';result['block_arguments']['arg']='#changed'
        self.assertEqual(source['operations'][0]['operands'],['#a'])
        self.assertEqual(source['block_arguments']['arg'],'#a')


if __name__=='__main__':unittest.main()
