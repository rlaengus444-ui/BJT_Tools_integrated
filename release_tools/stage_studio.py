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


def stage(previous, output):
    """Never copy an installed profile, working directory, cache or unlisted file."""
    subprocess.run([sys.executable, '-B', str(ROOT/'release_tools/check_release.py')], check=True)
    if output.exists():
        raise FileExistsError(output)
    build = BASE / '배포_빌드'
    portable = build / 'studio_portable'
    m = json.loads(MANIFEST.read_bytes())
    old = json.loads((previous/'SHA256.json').read_bytes())
    target = output/'suite'
    output.mkdir(parents=True)
    # Only reuse verified libraries/resources. Python modules under suite/
    # always come from this checkout, including separate validation fixtures.
    for name, expected in old.items():
        src = previous / name
        if not src.resolve().is_relative_to(previous) or not (output/name).resolve().is_relative_to(output):
            raise ValueError(name)
        if name.startswith(('runtime/', 'lib/', 'licenses/', 'suite/.sem-env/', 'suite/native/',
                            'suite/powdernest_native/')):
            if sha(src) != expected:
                raise ValueError('Runtime hash mismatch: ' + name)
            dst = output / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(src, dst)
        elif name.startswith('suite/') and not name.startswith('suite/manuals/'):
            rel = name[6:]
            src = BASE / rel
            if rel.startswith('frozen_'):
                src = build / rel
            if rel.startswith('frozen_validation/'):
                src = BASE/'tests'/Path(rel).name
            if rel == 'portable_start.py':
                src = portable / rel
            dst = target / rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(src, dst)
    for entry in m['tools'] + m['dependencies']:
        name = entry.get('source') or entry['path']
        src = BASE/name
        if sha(src) != entry['sha256']:
            raise ValueError('Source changed during build: ' + name)
        (target/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(src, target/name)
    shutil.copy2(MANIFEST, target)
    shutil.copytree(BASE/'manuals', target/'manuals', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(portable/'START.txt', output/'먼저_읽어주세요.txt')
    compiler = Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch)/'Studio.cs'
        source.write_text((portable/'Studio.cs').read_text('utf8'), encoding='utf-8-sig')
        for name, kind in [('BJT_통합프로그램', 'winexe'), ('BJT_명령줄', 'exe')]:
            exe = output/(name+'.exe')
            subprocess.run([str(compiler), '/nologo', '/target:'+kind, '/platform:x64', '/out:'+str(exe),
                            str(source)], check=True)
    print('Staged', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    stage(args.previous.resolve(), args.output.resolve())
