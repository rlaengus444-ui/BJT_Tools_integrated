"""Offline release checks. No compiler, installed runtime or display required."""
import ast
import graphlib
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
TOOLS = BASE.parent/'release_tools'
sys.path[:0] = [str(BASE), str(TOOLS)]
import suite_loader
import stage_studio


def imports(tree):
    if isinstance(tree, ast.If) and 'TYPE_CHECKING' in ast.unparse(tree.test):
        for stmt in tree.orelse:
            yield from imports(stmt)
        return
    if isinstance(tree, (ast.Import, ast.ImportFrom)):
        yield tree
    for child in ast.iter_child_nodes(tree):
        yield from imports(child)


def runtime_dependencies(manifest):
    """Include local imports within functions, not just imports at module load."""
    paths = [r.get('source') or r['path'] for r in manifest['tools'] + manifest['dependencies']]
    modules = {p.removeprefix('sources/').replace('/','.').rsplit('.',1)[0].removesuffix('.__init__'): p
               for p in paths if p.endswith(('.py','.pyw'))}
    graph = {}
    for name, src in modules.items():
        dependencies = set()
        for stmt in imports(ast.parse((BASE/src).read_bytes(), filename=src)):
            if isinstance(stmt, ast.Import):
                dependencies.update(item.name for item in stmt.names)
            else:
                prefix = name.split('.')[:-stmt.level] if stmt.level else []
                if stmt.level and src.endswith('/__init__.py'):
                    prefix = name.split('.')[:len(name.split('.'))+1-stmt.level]
                module = '.'.join(prefix + ([stmt.module] if stmt.module else []))
                for alias in stmt.names:
                    child = module + '.' + alias.name
                    dependencies.add(child if child in modules else module)
        graph[name] = (dependencies & modules.keys()) - {name}
    return graph


class StudioInventory(unittest.TestCase):
    def test_no_import_cycles(self):
        graph = runtime_dependencies(suite_loader.read_manifest())
        self.assertGreater(len(graph), 100)
        self.assertEqual(len(tuple(graphlib.TopologicalSorter(graph).static_order())), len(graph))

    def test_explicit_helpers_and_paths(self):
        manifest = suite_loader.read_manifest()
        inventory = json.loads((TOOLS/'studio_inventory.json').read_bytes())
        expected = [t.get('source') or t['path'] for t in
                    manifest['tools'] + manifest['dependencies'] + manifest['portable_helpers']]
        self.assertEqual(len(set(expected)), len(expected))
        self.assertTrue({'suite_runtime.py','portable_start.py','slice_compare_cli.py',
                         'frozen_validation/studio_sem_verify.py'} <= set(expected))
        self.assertEqual({t['path']: t['checkout'] for t in manifest['portable_helpers']}, inventory['helpers'])
        for path in inventory['ancillary']:
            self.assertNotIn(path, expected)
            self.assertTrue((BASE/path).is_file(), path)
        suite_loader.verify_startup()

    def test_missing_and_modified_helper(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite_loader, 'BASE_DIR', Path(tmp)):
            helper = Path(tmp)/'portable_start.py'
            item = dict(path=helper.name, checkout='src/helper.py', sha256=hashlib.sha256(b'ok').hexdigest())
            data = dict(dependencies=[], tools=[], portable_helpers=[item])
            with patch.object(suite_loader, 'read_manifest', return_value=data):
                for key in [None, 'arrange', 'compare']:
                    with self.assertRaisesRegex(RuntimeError, helper.name):
                        suite_loader.verify_startup(key)
                helper.write_bytes(b'ok')
                suite_loader.verify_startup('compare')
                helper.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError, helper.name):
                    suite_loader.verify_startup()

    def test_previous_application_is_never_an_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root/'runtime/python.exe'
            source.parent.mkdir()
            source.write_bytes(b'fixture')
            runtime = {'runtime/python.exe':stage_studio.sha(source)}
            digest = hashlib.sha256(json.dumps(runtime,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            inventory = dict(runtime_files=1, runtime_inventory_sha256=digest)
            for old in ({}, {'suite/obsolete.py':'unused'}):
                (root/'SHA256.json').write_text(json.dumps({**runtime, **old}), encoding='utf8')
                self.assertEqual(list(stage_studio.inventory_files(root, inventory)), [('runtime/python.exe',source,runtime['runtime/python.exe'])])
            source.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                list(stage_studio.inventory_files(root, inventory))

    def test_missing_extra_modified_and_exact_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'tool.py'
            expected = {target.name:hashlib.sha256(b'good').hexdigest()}
            for data in [None, b'wrong', b'good']:
                if data:
                    target.write_bytes(data)
                if data == b'good':
                    (root/'extra').touch()
                with self.assertRaises(ValueError):
                    stage_studio.record_output(root, expected)
                self.assertFalse((root/'SHA256.json').exists())
            (root/'extra').unlink()
            stage_studio.record_output(root, expected)
            self.assertEqual(json.loads((root/'SHA256.json').read_bytes()), expected)

    def test_layout_specific_helpers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite_loader, 'BASE_DIR', Path(tmp)):
            root = Path(tmp)
            items = [dict(path=path, checkout='배포_빌드/'+path, sha256=hashlib.sha256(b'ok').hexdigest())
                     for path in ['portable_start.py', 'frozen_check.py', 'frozen_validation/test.py']]
            data = dict(dependencies=[], tools=[], portable_helpers=items)
            with patch.object(suite_loader, 'read_manifest', return_value=data):
                for item in items:
                    path = root/item['path']
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'ok')
                self.assertEqual(suite_loader._source_layout(), 'portable')
                suite_loader.verify_startup()
                (root/'portable_start.py').unlink()
                with self.assertRaisesRegex(RuntimeError, 'portable_start'):
                    suite_loader.verify_startup('arrange')
                with patch.object(sys, 'frozen', True, create=True), patch.object(sys, '_MEIPASS', tmp, create=True):
                    self.assertEqual(suite_loader._source_layout(), 'frozen')
                    suite_loader.verify_startup('arrange')
                    suite_loader.verify_startup()
                    (root/'frozen_validation/test.py').unlink()
                    with self.assertRaisesRegex(RuntimeError, 'frozen_validation'):
                        suite_loader.verify_startup()
                for item in items:
                    path = root/item['checkout']
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'ok')
                self.assertEqual(suite_loader._source_layout(), 'checkout')
                suite_loader.verify_startup()
