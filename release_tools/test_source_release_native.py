"""Source archives retain registered tools and their runtime files."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from build_source_release import app_files, make_zip


class SourceReleaseNativeTests(unittest.TestCase):
    def test_excludes_only_cargo_target_and_keeps_product_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = ('native/bjt_mesh_native/Cargo.toml', 'native/bjt_mesh_native/src/lib.rs',
                     'native/bjt_mesh_native/target/release/cache.obj', 'native/bjt_mesh_native.dll',
                     'manuals/guide.pdf', 'other/target/keep.txt')
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            found = {name for _, name in app_files(root)}
            self.assertEqual(found, set(files) - {'native/bjt_mesh_native/target/release/cache.obj'})

    def test_vld4_source_package_and_manual_enter_the_capsule(self):
        suite = Path(__file__).resolve().parents[1] / 'suite'
        paths = dict((name, path) for path, name in app_files(suite))
        manifest = json.loads(paths['source_manifest.json'].read_text(encoding='utf-8'))
        source = next(tool for tool in manifest['tools'] if tool['id'] == 'vld4')
        hashes = {item['path']: item['sha256'] for item in manifest['dependencies']
                  if item.get('tools') == ['vld4']}
        hashes[source['source']] = source['sha256']
        self.assertIn('bjt_vld4/cylinder.py', hashes)
        self.assertEqual(len(hashes), 6)
        names = (*hashes, 'manuals/vld4.json', 'manuals/vld4.html', 'manuals/index.html')
        payload = make_zip((paths[name], name) for name in names)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name, digest in hashes.items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
            self.assertIn(b'href="vld4.html"', archive.read('manuals/index.html'))
            self.assertEqual(json.loads(archive.read('manuals/vld4.json'))['document_version'], '1.13.1')


if __name__ == '__main__':
    unittest.main()
