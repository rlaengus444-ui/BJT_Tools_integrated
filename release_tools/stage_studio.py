"""Assemble Studio from a verified portable runtime and the current checked sources."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from check_release import BASE, ROOT, MANIFEST


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inventory_files(previous, inventory):
    """Only accept the exact approved runtime set. No old application paths are used."""
    old = json.loads((previous / 'SHA256.json').read_bytes())
    runtime = {k: v for k, v in old.items() if k.startswith(
        ('runtime/', 'lib/', 'licenses/', 'suite/.sem-env/', 'suite/native/', 'suite/powdernest_native/'))}
    digest = hashlib.sha256(json.dumps(runtime, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if len(runtime) != inventory['runtime_files'] or digest != inventory['runtime_inventory_sha256']:
        raise ValueError('Different Studio runtime. Check the approved inventory.')
    for name, expected in runtime.items():
        source = previous / name
        if not source.resolve().is_relative_to(previous) or sha(source) != expected:
            raise ValueError('Runtime hash mismatch: ' + name)
        yield name, source, expected


def record_output(output, expected):
    paths = {p.relative_to(output).as_posix(): p for p in output.rglob('*') if p.is_file()}
    if paths.keys() != expected.keys():
        raise ValueError('Missing or extra files: ' + str(paths.keys() ^ expected.keys()))
    recorded = {}
    for name, path in sorted(paths.items()):
        recorded[name] = sha(path)
        if expected[name] is not None and recorded[name] != expected[name]:
            raise ValueError('Changed file: ' + name)
    with (output/'SHA256.json').open('x', encoding='utf8') as stream:
        json.dump(recorded, stream, indent=2, ensure_ascii=False)


def stage(previous, output):
    """Never copy an installed profile, working directory, cache or unlisted file."""
    subprocess.run([sys.executable, '-B', str(ROOT/'release_tools/check_release.py')], check=True)
    if output.exists():
        raise FileExistsError(output)
    build = BASE / '배포_빌드'
    portable = build / 'studio_portable'
    m = json.loads(MANIFEST.read_bytes())
    inventory = json.loads((ROOT/'release_tools/studio_inventory.json').read_bytes())
    expected = {}

    def add(name, source, digest=None):
        dst = output / name
        if name in expected or not dst.resolve().is_relative_to(output):
            raise ValueError(name)
        expected[name] = digest or sha(source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dst)

    output.mkdir(parents=True)
    for name, src, approved in inventory_files(previous, inventory):
        add(name, src, approved)
    for name in inventory['ancillary']:
        add('suite/'+name, BASE/name)
    for entry in m['tools'] + m['dependencies'] + m['portable_helpers']:
        name = entry.get('source') or entry['path']
        add('suite/'+name, BASE/entry.get('checkout', name), entry['sha256'])
    add('suite/source_manifest.json', MANIFEST)
    for src in (BASE/'manuals').rglob('*'):
        if src.is_file() and src.suffix != '.pyc' and '__pycache__' not in src.parts:
            add('suite/'+src.relative_to(BASE).as_posix(), src)
    add('먼저_읽어주세요.txt', portable/'START.txt')
    compiler = Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch)/'Studio.cs'
        source.write_text((portable/'Studio.cs').read_text('utf8'), encoding='utf-8-sig')
        for name, kind in [('BJT_통합프로그램', 'winexe'), ('BJT_명령줄', 'exe')]:
            exe = output/(name+'.exe')
            subprocess.run([str(compiler), '/nologo', '/target:'+kind, '/platform:x64', '/out:'+str(exe),
                            str(source)], check=True)
            expected[name+'.exe'] = None
    record_output(output, expected)
    print('Staged', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    stage(args.previous.resolve(), args.output.resolve())
