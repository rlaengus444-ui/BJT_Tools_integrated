"""Fault injection against the normal slice replacement and packing export paths."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest
from PIL import Image
import trimesh

import packing_service
from powdernest.chitubox import read_chitubox
from powdernest.io import load_placements
from powdernest.types import Settings
import slice_file_safety as safety
import slice_stack_publish as publisher


SUITE = Path(__file__).resolve().parents[1]
PENDING_STACK = safety.PENDING_STACK
reserve_folders = safety.reserve_folders


@pytest.fixture(autouse=True)
def isolate_claims(tmp_path, monkeypatch):
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))


def images(folder, value):
    folder.mkdir()
    for number in range(1, 4):
        Image.new('L', (8, 6), value).save(folder / f'{number}.bmp')
    return {path.name: path.read_bytes() for path in folder.glob('*.bmp')}


def contents(folder, names):
    return {name: (folder / name).read_bytes() for name in names}


_INTERRUPTED_EXCHANGE = """
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

suite, original, replacement = map(Path, sys.argv[1:4])
sys.path.insert(0, str(suite))
from slice_stack_publish import StagedFiles
from slice_replace_validation import install

spec = spec_from_file_location('exchanger_fixture', suite / 'sources' / 'slice exchanger.py')
module = module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
install(module)
when, name = sys.argv[4:]
promote = StagedFiles._promote


def interrupted(self, source, target):
    if target.name == name and when == 'before':
        os._exit(73)
    promote(self, source, target)
    if target.name == name and when == 'after':
        os._exit(73)


StagedFiles._promote = interrupted
if when == 'final':
    module.check_folder_format_consistency = lambda *_: os._exit(73)
module.safe_replace_images(original, replacement, 1, 3, 1, 3, lambda *_: None)
"""


@pytest.mark.parametrize('when, number', [
    ('before', 1), ('after', 1), ('before', 2), ('after', 2),
    ('before', 3), ('after', 3), ('final', 3),
])
def test_killed_exchange_blocks_readers_and_recovers_all_originals(tmp_path, when, number):
    destination, source = tmp_path / 'target', tmp_path / 'source'
    previous = images(destination, 25)
    replacements = images(source, 220)
    note = destination / 'keep.txt'
    note.write_text('user file', encoding='utf-8')

    child = subprocess.run([sys.executable, '-B', '-c', _INTERRUPTED_EXCHANGE, str(SUITE),
                            str(destination), str(source), when, f'{number}.bmp'],
                           capture_output=True, timeout=40)
    assert child.returncode == 73, child.stderr.decode(errors='replace')
    journal = json.loads((destination / PENDING_STACK).read_text(encoding='utf-8'))
    assert len(journal['entries']) == 3
    assert {entry['before_digest'] for entry in journal['entries']} == {
        hashlib.sha256(previous['1.bmp']).hexdigest(),
    }
    included = number - 1 if when == 'before' else number
    for index in range(1, included + 1):
        assert (destination / f'{index}.bmp').read_bytes() == replacements[f'{index}.bmp']
    for kwargs in ({'read': [destination]}, {'read_trees': [tmp_path]}):
        with pytest.raises(RuntimeError, match='복구 기록'):
            with reserve_folders('reader', **kwargs):
                pytest.fail('An interrupted replacement must block the read.')

    with reserve_folders('recover', write=[destination], recover_stacks=True):
        publisher.recover_output(destination)
        publisher.recover_output(destination)
    assert contents(destination, previous) == previous
    backup, = destination.glob('_backup_before_replace_*')
    assert contents(backup, previous) == previous
    assert note.read_text(encoding='utf-8') == 'user file'
    assert not list(destination.glob('.bjt-*'))


@pytest.mark.parametrize('suffix', ['.bmp', '.jpg', '.tiff', '.png'])
@pytest.mark.parametrize('part', ['header', 'middle', 'end'])
def test_incomplete_encoded_stack_cannot_replace_previous_output(tmp_path, suffix, part):
    name = '1' + suffix
    path = tmp_path / name
    Image.new('L', (8, 8), 25).save(path)
    previous = path.read_bytes()

    def write_short(temp):
        Image.new('L', (8, 8), 220).save(temp)
        full = temp.read_bytes()
        end = {'header': 1, 'middle': len(full) // 2, 'end': len(full) - 1}[part]
        temp.write_bytes(full[:end])

    with pytest.raises((OSError, SyntaxError, ValueError)):
        with reserve_folders('encode test', write=[tmp_path], recover_stacks=True) as refresh:
            with publisher.staged_stack(tmp_path, [], [name], {suffix}, refresh=refresh) as stage:
                stage.write_layer(name, write_short)
                stage.publish(refresh=refresh, validate_inputs=lambda: None, check_cancelled=lambda: None)
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob('.bjt-*'))


@pytest.mark.parametrize('size, mode', [((5, 4), 'L'), ((4, 4), 'RGB')])
def test_valid_but_unexpected_raster_is_rejected(tmp_path, size, mode):
    with pytest.raises(RuntimeError, match='크기 또는 픽셀 모드'):
        with reserve_folders('size test', write=[tmp_path], recover_stacks=True) as refresh:
            with publisher.staged_stack(tmp_path, [], ['1.png'], {'.png'}, refresh=refresh,
                                        expected_size=(4, 4), expected_mode='L') as stage:
                stage.write_layer('1.png', lambda path: Image.new(mode, size).save(path))
    assert not (tmp_path / '1.png').exists()


def test_committed_cleanup_retries_owned_files_and_preserves_foreign_files(tmp_path, monkeypatch, caplog):
    destination = tmp_path / 'out'
    destination.mkdir()
    Image.new('L', (4, 4), 25).save(destination / '1.png')
    backup = destination / '_backup_before_replace_keep'
    backup.mkdir()
    Image.new('L', (4, 4), 25).save(backup / '1.png')
    lookalike = destination / '.bjt-stack-work-aabbccdd'
    lookalike.mkdir()
    (lookalike / '0.old').write_bytes(b'untouched')

    def run(value):
        with reserve_folders('publish', write=[destination], recover_stacks=True) as refresh:
            with publisher.staged_stack(destination, [], ['1.png'], {'.png'}, refresh=refresh) as stage:
                stage.write_layer('1.png', lambda path: Image.new('L', (4, 4), value).save(path))
                stage.publish(refresh=refresh, validate_inputs=lambda: None, check_cancelled=lambda: None)

    def busy(*_):
        raise PermissionError('temporary sharing violation')

    with monkeypatch.context() as patch:
        patch.setattr(publisher, '_discard_work', busy)
        run(180)
    assert 'temporary sharing violation' in caplog.text
    assert not (destination / PENDING_STACK).exists()
    cleanup, = destination.glob('.bjt-stack-cleanup-*.json')
    record = json.loads(cleanup.read_text(encoding='utf-8'))
    saved = destination / record['work'] / '0.old'
    assert saved.read_bytes() == (backup / '1.png').read_bytes()
    with reserve_folders('read after commit', read=[destination]):
        with Image.open(destination / '1.png') as layer:
            assert layer.getpixel((0, 0)) == 180

    unrelated = saved.parent / 'externally-created.txt'
    unrelated.write_bytes(b'untouched')
    with reserve_folders('retry blocked cleanup', write=[destination], recover_stacks=True):
        publisher.recover_output(destination)
    assert unrelated.read_bytes() == b'untouched'
    assert saved.exists() and cleanup.exists()
    unrelated.unlink()

    run(210)
    assert not saved.exists() and not cleanup.exists()
    assert backup.is_dir() and (lookalike / '0.old').read_bytes() == b'untouched'


def test_reservation_registry_keeps_unowned_records(tmp_path, monkeypatch):
    directory = tmp_path / 'claims'
    directory.mkdir(mode=0o700)
    monkeypatch.setattr(safety, '_claims_directory', lambda: directory)
    lookalike = directory / ('00000000000000000001-' + 'a' * 32 + '.claim')
    lookalike.write_bytes(b'\0{"message": "unrelated"}')
    link = directory / ('00000000000000000002-' + 'b' * 32 + '.claim')
    outside = tmp_path / 'foreign.txt'
    outside.write_text('keep', encoding='utf-8')
    link.hardlink_to(outside)
    with reserve_folders('claim', write=[tmp_path / 'out']):
        assert lookalike.is_file() and link.samefile(outside)
    assert {path.name for path in directory.glob('*.claim')} == {lookalike.name, link.name}
    assert outside.read_text(encoding='utf-8') == 'keep'


@pytest.fixture(scope='module')
def packed(tmp_path_factory):
    path = tmp_path_factory.mktemp('packing-source') / 'part.stl'
    trimesh.creation.box((4, 3, 2)).export(path)
    records = [dict(id='part', path=str(path), unit='mm', quantity=1, rotations=list(range(24)))]
    event = threading.Event()
    models, failures, cancelled = packing_service.load_inputs(records, event)
    assert not failures and not cancelled
    settings = Settings(size=(12, 12, 15), gap=.5, wall_gap=1, learning=False,
                        iterations=1, time_limit=2, early_stop=False)
    return packing_service.calculate(models, records, settings, event)


_STANDARD = ('layout.stl', 'placements.json', 'report.json', 'report.txt')
_CHITUBOX = ('objects.chitubox', 'objects.chitubox.json')


@pytest.mark.parametrize('kind, names, fault', [
    ('standard', _STANDARD, name) for name in _STANDARD
] + [
    ('chitubox', _CHITUBOX, name) for name in _CHITUBOX
])
@pytest.mark.parametrize('phase', ['write', 'commit'])
def test_packing_write_or_commit_error_preserves_the_whole_previous_set(
        packed, tmp_path, monkeypatch, kind, names, fault, phase):
    destination = tmp_path if kind == 'standard' else tmp_path / _CHITUBOX[0]
    previous = {name: f'old {name}'.encode() for name in names}
    for name, data in previous.items():
        (tmp_path / name).write_bytes(data)
    unrelated = tmp_path / 'keep.txt'
    unrelated.write_bytes(b'keep')

    if phase == 'write':
        original_write = publisher.StagedFiles.write_file

        def write(stage, name, writer):
            if name == fault:
                def interrupted(path):
                    path.write_bytes(b'partial')
                    raise PermissionError('simulated packing failure')

                writer = interrupted
            return original_write(stage, name, writer)

        monkeypatch.setattr(publisher.StagedFiles, 'write_file', write)
    else:
        replace = publisher._move_to_empty

        def commit(source, target):
            if Path(target) == tmp_path / fault and source.name.endswith('.new'):
                raise PermissionError('simulated packing failure')
            return replace(source, target)

        monkeypatch.setattr(publisher, '_move_to_empty', commit)

    with pytest.raises(PermissionError, match='simulated packing failure'):
        packing_service.save_snapshot(packed, destination, kind)
    assert contents(tmp_path, previous) == previous
    assert unrelated.read_bytes() == b'keep'
    assert not list(tmp_path.glob('.bjt-*'))


def test_packing_artifacts_share_a_run_and_readers_respect_recovery(packed, tmp_path):
    packing_service.save_snapshot(packed, tmp_path)
    layout = tmp_path / 'layout.stl'
    placements_path = tmp_path / 'placements.json'
    placements = json.loads(placements_path.read_text(encoding='utf-8'))
    report = json.loads((tmp_path / 'report.json').read_text(encoding='utf-8'))
    assert placements['run_id'] == report['run_id']
    assert report['run_id'] in (tmp_path / 'report.txt').read_text(encoding='utf-8')
    assert placements['layout_sha256'] == report['layout_sha256'] == publisher.file_digest(layout)
    assert len(load_placements(placements_path, packed.models)) == len(packed.result.placements)

    project = tmp_path / _CHITUBOX[0]
    packing_service.save_snapshot(packed, project, 'chitubox')
    manifest = json.loads((tmp_path / _CHITUBOX[1]).read_text(encoding='utf-8'))
    assert manifest['project_sha256'] == publisher.file_digest(project)
    assert len(read_chitubox(project)) == len(packed.result.placements)

    (tmp_path / PENDING_STACK).touch()
    with pytest.raises(RuntimeError, match='복구 기록'):
        load_placements(placements_path, packed.models)
    with pytest.raises(RuntimeError, match='복구 기록'):
        read_chitubox(project)


def test_foreign_writer_wins_race_without_losing_either_file(tmp_path, monkeypatch):
    destination = tmp_path/'layout.stl'
    destination.write_bytes(b'previous')
    real = publisher._move_to_empty
    def contend(src, dst):
        if dst == destination and src.suffix == '.new':
            dst.write_bytes(b'foreign')
        real(src, dst)
    with reserve_folders('writer', write=[tmp_path], recover_stacks=True) as refresh:
        with monkeypatch.context() as m:
            m.setattr(publisher, '_move_to_empty', contend)
            with pytest.raises(RuntimeError, match='복구'):
                with publisher.staged_files(tmp_path, [destination.name], refresh=refresh) as stage:
                    stage.write_file(destination.name, lambda tmp: tmp.write_bytes(b'calculated'))
                    stage.publish(refresh=refresh)
        assert destination.read_bytes() == b'foreign'
        assert (tmp_path / PENDING_STACK).is_file()
        destination.rename(tmp_path/'keep.stl')
        publisher.recover_output(tmp_path)
        assert destination.read_bytes() == b'previous'
        assert (tmp_path/'keep.stl').read_bytes() == b'foreign'


@pytest.mark.parametrize('fails', [False, True])
def test_exchange_retires_owned_mapping_together_with_layers(tmp_path, monkeypatch, fails):
    from suite_loader import ToolLoader
    loader = ToolLoader()
    target, source = tmp_path/'target', tmp_path/'source'
    before = images(target, 24)
    after = images(source, 240)
    path = target/publisher.MAPPING_NAME
    path.write_bytes((json.dumps(dict(schema=publisher.MAPPING_SCHEMA, layers=[]), indent=2)+'\n').encode())
    original = path.read_bytes()
    try:
        exchange = loader.load('exchanger')
        def run():
            exchange.safe_replace_images(target, source, 1, 3, 1, 3, lambda *_: None)
        if fails:
            def reject(*_):
                raise RuntimeError('test rollback')
            monkeypatch.setattr(exchange, 'check_folder_format_consistency', reject)
            with pytest.raises(RuntimeError, match='test rollback'):
                run()
            assert contents(target, before) == before and path.read_bytes() == original
        else:
            run()
            assert contents(target, after) == after and not path.exists()
        backup, = target.glob('_backup_before_replace_*')
        assert (backup/path.name).read_bytes() == original
    finally:
        loader.release()


def test_change_just_before_backup_stops_commit_and_preserves_conflict(monkeypatch, tmp_path):
    dst = tmp_path/'a.stl'
    dst.write_bytes(b'original')
    move = publisher._move_to_empty
    def edit(src, target):
        if src == dst:
            src.write_bytes(b'external')
        move(src, target)
    monkeypatch.setattr(publisher, '_move_to_empty', edit)
    with reserve_folders('writer', write=[tmp_path], recover_stacks=True) as refresh:
        with pytest.raises(RuntimeError, match='복구'):
            with publisher.staged_files(tmp_path, [dst.name], refresh=refresh) as stage:
                stage.write_file(dst.name, lambda p: p.write_bytes(b'new result'))
                stage.publish(refresh=refresh)
        assert (tmp_path/PENDING_STACK).exists()
        assert (stage.work/'0.old').read_bytes() == b'external'
        assert not dst.exists()
