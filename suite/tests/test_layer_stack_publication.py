"""Layer matching, publication, and cross-process checks with synthetic files."""
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import pytest
from PIL import Image

from test_slice_file_safety import SUITE, load
from slice_file_safety import PENDING_STACK, reserve_folders
import slice_stack_publish


@pytest.fixture(scope="module")
def engines():
    return {key: load(name) for key, name in [
        ("overlay", "slice_folder_overlay"),
        ("arrange", "slicing arrange"),
    ]}


@pytest.fixture(autouse=True)
def isolate_windows_claims(tmp_path, monkeypatch):
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))


def make_images(folder, names, value):
    folder.mkdir(exist_ok=True)
    for name in names:
        Image.new("L", (8, 8), value).save(folder / name)


def snapshot(folder):
    return {item.relative_to(folder).as_posix(): item.read_bytes()
            for item in folder.rglob("*") if item.is_file()}


@pytest.fixture
def stack_folders(tmp_path):
    a, b, out = (tmp_path / name for name in ("a", "b", "out"))
    names = tuple(f"{i}.png" for i in range(1, 6))
    make_images(a, names, 28)
    make_images(b, names, 215)
    make_images(out, names, 11)
    (out / "notes.txt").write_bytes(b"keep the process notes")
    (out / "notes").mkdir()
    (out / "notes" / "old.pdf").write_bytes(b"unrelated")
    return a, b, out


def overlay_params(engine, folders, out, *, match="정렬 순서 기준", name="첫 번째 폴더 파일명"):
    return engine.Params(list(folders), out, match, "grayscale max", "오류", 128, True, 0, 255, name, True)


def run_editor(engines, tool, folders, event):
    a, b, out = folders
    engine = engines[tool]
    if tool == "overlay":
        params = overlay_params(engine, (a, b), out)
        engine.run_overlay(params, Mock(), event)
        return "finished", None
    sources = {}
    placements = []
    for folder in a, b:
        key = folder.name
        sources[key] = engine.SourceSet(key, folder, engine.list_images(folder), original_path=folder)
        placements.append(engine.Placement(key, key, key))
    app = engine.SliceLayoutApp.__new__(engine.SliceLayoutApp)
    app.export_cancel, app.export_queue = event, queue.Queue()
    app._export_worker((8, 8), (400, 400), sources, placements, out, "max", "max")
    return app.export_queue.queue[-1]


@pytest.mark.parametrize("origin", [0, 1])
def test_exact_contiguous_match_keeps_original_pixels_without_confirmation(engines, tmp_path, origin):
    engine = engines["overlay"]
    a, b, out = (tmp_path / name for name in ("a", "b", "out"))
    names = tuple(f"{i:04d}.png" for i in range(origin, origin + 3))
    make_images(a, names, 23)
    make_images(b, names, 47)
    confirm = Mock(return_value=False)
    result = engine.run_overlay(overlay_params(engine, (a, b), out), Mock(), threading.Event(),
                                confirm_mapping=confirm)
    confirm.assert_not_called()
    assert set(result.files) == set(names)
    assert set(snapshot(out)) == set(names)
    with Image.open(out / names[0]) as image:
        assert image.getextrema() == (47, 47)


def test_equal_counts_require_confirmation_and_show_exact_order(engines, tmp_path):
    engine = engines["overlay"]
    a, b, out = (tmp_path / name for name in ("a", "b", "out"))
    make_images(a, ("1.png", "2.png", "3.png"), 0)
    make_images(b, ("1.png", "3.png", "4.png"), 40)
    Image.new("L", (8, 8), 120).save(b / "3.png")
    make_images(out, ("1.png", "2.png", "3.png"), 11)
    previous = snapshot(out)
    params = overlay_params(engine, (a, b), out)

    with pytest.raises(ValueError, match="대응표 확인"):
        engine.run_overlay(params, Mock(), threading.Event())
    assert snapshot(out) == previous

    def decline(mapping):
        assert mapping.jobs[1] == ((a / "2.png", b / "3.png"), "2.png")
        assert any("누락 번호" in warning for warning in mapping.warnings)
        assert any("서로 다른 번호" in warning for warning in mapping.warnings)
        assert any("다른 원본 파일명" in warning for warning in mapping.warnings)
        assert "[1] 2.png  |  [2] 3.png" in mapping.review_text()
        return False

    with pytest.raises(engine.CancelledError):
        engine.run_overlay(params, Mock(), threading.Event(), confirm_mapping=decline)
    assert snapshot(out) == previous
    engine.run_overlay(params, Mock(), threading.Event(), confirm_mapping=lambda _: True)
    with Image.open(out / "2.png") as image:
        assert image.getpixel((0, 0)) == 120


def test_number_ambiguity_gaps_and_duplicates_are_reported(engines, tmp_path):
    engine = engines["overlay"]
    a, b = tmp_path / "a", tmp_path / "b"
    names = ("0000.png", "0001.png", "1.png", "4.png", "0123_M1.png", "unnumbered.png")
    for folder in a, b:
        make_images(folder, names, 0)
    mapping = engine.analyze_mapping((a, b), [engine.find_images(p) for p in (a, b)],
                                     "정렬 순서 기준", "첫 번째 폴더 파일명")
    assert mapping.origins == (0, 0)
    details = mapping.review_text()
    assert "중복 번호 1개 · 예 1" in details
    assert "누락 번호 2개 · 예 2~3" in details
    assert "번호가 여러 개 있는 레이어 1장 · 0123_M1.png" in details
    assert "번호 없음 1장 · unnumbered.png" in details


def test_filename_intersection_renumbering_saves_source_mapping(engines, tmp_path):
    engine = engines["overlay"]
    a, b, out = (tmp_path / name for name in ("가", "나", "출력"))
    make_images(a, ("1.png", "2.png", "3.png"), 40)
    make_images(b, ("1.png", "3.png", "4.png"), 120)
    requests = []
    params = overlay_params(engine, (a, b), out, match="파일명 기준", name="순번 파일명")
    stack = engine.run_overlay(params, Mock(), threading.Event(),
                               confirm_mapping=lambda mapping: requests.append(mapping) or True)
    mapping = requests[0]
    assert mapping.excluded == ((a / "2.png",), (b / "4.png",))
    assert "제외 1장" in mapping.review_text()
    path = out / slice_stack_publish.MAPPING_NAME
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["schema"] == slice_stack_publish.MAPPING_SCHEMA
    assert record["layers"][1] == {"output": "2.png", "inputs": ["3.png", "3.png"]}
    assert [entry["excluded"] for entry in record["folders"]] == [["2.png"], ["4.png"]]
    assert set(stack.files) == {"1.png", "2.png"}


def test_mapping_updates_are_part_of_the_set_and_unowned_files_are_preserved(engines, stack_folders):
    engine = engines["overlay"]
    a, b, out = stack_folders
    artifact = out / slice_stack_publish.MAPPING_NAME
    sequence = overlay_params(engine, (a, b), out, name="순번 파일명")
    engine.run_overlay(sequence, Mock(), threading.Event())
    previous = snapshot(out)
    with pytest.MonkeyPatch.context() as patch:
        move = slice_stack_publish._move_to_empty

        def fail_last(source, target):
            if source.suffix == ".new" and target == artifact:
                raise PermissionError("mapping promotion")
            move(source, target)

        patch.setattr(slice_stack_publish, "_move_to_empty", fail_last)
        with pytest.raises(PermissionError, match="mapping promotion"):
            engine.run_overlay(sequence, Mock(), threading.Event())
    assert snapshot(out) == previous

    assert run_editor(engines, "arrange", stack_folders, threading.Event())[0] == "finished"
    assert not artifact.exists()
    artifact.write_bytes(b'{"user": "unrelated file"}')
    assert run_editor(engines, "overlay", stack_folders, threading.Event())[0] == "finished"
    assert artifact.read_bytes() == b'{"user": "unrelated file"}'
    with pytest.raises(FileExistsError, match="대응표"):
        engine.run_overlay(sequence, Mock(), threading.Event())


@pytest.mark.parametrize("change", ["file_bytes", "membership"])
def test_input_change_during_confirmation_requires_a_new_mapping(engines, tmp_path, change):
    engine = engines["overlay"]
    a, b, out = (tmp_path / name for name in ("a", "b", "out"))
    make_images(a, ("1.png", "2.png", "3.png"), 20)
    make_images(b, ("1.png", "3.png", "4.png"), 85)
    make_images(out, ("1.png", "2.png", "3.png"), 11)
    backup = snapshot(out)

    def confirm(_mapping):
        if change == "file_bytes":
            Image.new("L", (8, 8), 27).save(a / "2.png")
        else:
            Image.new("L", (8, 8), 27).save(b / "2.png")
        return True

    with pytest.raises(RuntimeError, match="입력 레이어가 바뀌었습니다"):
        engine.run_overlay(overlay_params(engine, (a, b), out), Mock(), threading.Event(),
                           confirm_mapping=confirm)
    assert snapshot(out) == backup


@pytest.mark.parametrize("tool", ["overlay", "arrange"])
@pytest.mark.parametrize("stop_after", [1, 3, 5])
@pytest.mark.parametrize("outcome", ["cancel", "disk-full"])
def test_cancellation_and_encoder_errors_keep_all_existing_bytes(
        engines, stack_folders, tool, stop_after, outcome, monkeypatch):
    _, _, out = stack_folders
    before = snapshot(out)
    event = threading.Event()
    gate = threading.Lock()
    done = 0
    stage_write = slice_stack_publish.StagedStack.write_layer
    monkeypatch.setattr(engines["arrange"], "recommended_export_workers", lambda _: 3)

    def controlled_write(stage, name, writer, **checks):
        def encode(path):
            nonlocal done
            writer(path)
            with gate:
                done += 1
                if done == stop_after:
                    if outcome == "cancel":
                        event.set()
                    else:
                        raise OSError(errno.ENOSPC, "synthetic disk full")

        stage_write(stage, name, encode, **checks)

    monkeypatch.setattr(slice_stack_publish.StagedStack, "write_layer", controlled_write)
    if tool == "overlay":
        expected = engines["overlay"].CancelledError if outcome == "cancel" else OSError
        with pytest.raises(expected):
            run_editor(engines, tool, stack_folders, event)
    else:
        status, info = run_editor(engines, tool, stack_folders, event)
        assert status == ("cancelled" if outcome == "cancel" else "error")
        if outcome == "disk-full":
            assert "synthetic disk full" in info
    assert done >= stop_after
    assert snapshot(out) == before
    assert not list(out.glob(".bjt-*"))


@pytest.mark.parametrize("tool", ["overlay", "arrange"])
def test_external_change_while_staging_cannot_be_published(engines, stack_folders, tool, monkeypatch):
    a, _, out = stack_folders
    previous = snapshot(out)
    write = slice_stack_publish.StagedStack.write_layer

    def changed(stage, name, writer, **checks):
        write(stage, name, writer, **checks)
        if name == "5.png":
            Image.new("L", (8, 8), 179).save(a / "1.png")

    monkeypatch.setattr(slice_stack_publish.StagedStack, "write_layer", changed)
    if tool == "overlay":
        with pytest.raises(RuntimeError, match="입력 레이어가 바뀌었습니다"):
            run_editor(engines, tool, stack_folders, threading.Event())
    else:
        status, detail = run_editor(engines, tool, stack_folders, threading.Event())
        assert status == "error" and "입력 레이어 파일이 바뀌었습니다" in detail
    assert snapshot(out) == previous


@pytest.mark.parametrize("tool", ["overlay", "arrange"])
@pytest.mark.parametrize("failure", ["rename", "cancel"])
def test_reverse_rollback_after_a_live_target_has_changed(engines, stack_folders, tool, failure, monkeypatch):
    _, _, out = stack_folders
    previous = snapshot(out)
    event = threading.Event()
    move = slice_stack_publish._move_to_empty
    promoted = []

    def injected(source, target):
        if source.suffix == ".new" and target.parent == out and target.suffix == ".png":
            if failure == "rename" and target.name == "3.png":
                raise PermissionError("synthetic sharing failure")
            promoted.append(target.name)
        move(source, target)
        if failure == "cancel" and target == out / "5.png" and source.suffix == ".new":
            event.set()

    monkeypatch.setattr(slice_stack_publish, "_move_to_empty", injected)
    if tool == "overlay":
        with pytest.raises(PermissionError if failure == "rename" else engines["overlay"].CancelledError):
            run_editor(engines, tool, stack_folders, event)
    else:
        status, _ = run_editor(engines, tool, stack_folders, event)
        assert status == ("error" if failure == "rename" else "cancelled")
    assert promoted == (["1.png", "2.png"] if failure == "rename"
                        else [f"{i}.png" for i in range(1, 6)])
    assert snapshot(out) == previous
    assert not list(out.glob(".bjt-*"))


def test_unsuccessful_rollback_blocks_readers_and_next_export_can_recover(engines, stack_folders, monkeypatch):
    _, _, out = stack_folders
    previous = snapshot(out)
    original_move = slice_stack_publish._move_to_empty

    def fail(source, target):
        if target == out / "2.png" and source.suffix in {".new", ".old"}:
            raise PermissionError("synthetic sharing failure")
        original_move(source, target)

    monkeypatch.setattr(slice_stack_publish, "_move_to_empty", fail)
    with pytest.raises(RuntimeError, match="자동 복구하지 못했습니다") as error:
        run_editor(engines, "overlay", stack_folders, threading.Event())
    assert PENDING_STACK in str(error.value) and "2.png" in str(error.value)
    marker = out / PENDING_STACK
    work = out / json.loads(marker.read_text(encoding="utf-8"))["work"]
    assert (work / "1.old").read_bytes() == previous["2.png"]
    for modes in ({"read": [out]}, {"read_trees": [out.parent]}, {"write": [out]}):
        with pytest.raises(RuntimeError, match="복구 기록"):
            with reserve_folders("검사", **modes):
                pytest.fail("an unfinished output must be blocked")

    monkeypatch.setattr(slice_stack_publish, "_move_to_empty", original_move)
    with reserve_folders("복구", write=[out], recover_stacks=True) as refresh:
        with slice_stack_publish.staged_stack(out, [], (f"{i}.png" for i in range(1, 6)),
                                               {".png"}, refresh=refresh):
            pass
    assert snapshot(out) == previous


def test_cancelled_first_export_does_not_leave_a_publishable_output(engines, stack_folders, tmp_path, monkeypatch):
    a, b, _ = stack_folders
    out = tmp_path / "new-output"
    event = threading.Event()
    write = slice_stack_publish.StagedStack.write_layer

    def cancel(stage, name, writer, **checks):
        write(stage, name, writer, **checks)
        event.set()

    monkeypatch.setattr(slice_stack_publish.StagedStack, "write_layer", cancel)
    with pytest.raises(engines["overlay"].CancelledError):
        run_editor(engines, "overlay", (a, b, out), event)
    assert not out.exists()


@contextmanager
def held_process(program, ready, *arguments):
    # The isolated Windows runtime does not import from cwd by default.
    program = f"import sys; sys.path.insert(0, {str(SUITE)!r})\n" + program
    with subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-c", program, str(ready), *map(str, arguments)],
                          cwd=SUITE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            deadline = time.monotonic() + 12
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.025)
            if not ready.exists():
                proc.kill()
                pytest.fail(f"helper did not acquire the reservation: {proc.communicate(timeout=5)[1]!r}")
            yield proc
        finally:
            if proc.poll() is None:
                proc.communicate(input=b"\n", timeout=5)


_CLAIM_PROGRAM = """
from pathlib import Path
import sys
from slice_file_safety import reserve_folders
ready, mode, folder = sys.argv[1:]
with reserve_folders("별도 창", **{mode: [folder]}):
    Path(ready).touch()
    sys.stdin.readline()
"""


def test_native_process_reservations_conflict_by_alias_and_release_after_kill(tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    alias = tmp_path / "alias"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(folder), str(alias))
    else:
        alias.symlink_to(folder, target_is_directory=True)
    unrelated = tmp_path / "other"
    with held_process(_CLAIM_PROGRAM, tmp_path / "writer-ready", "write", folder) as proc:
        for mode in ("read", "write"):
            with pytest.raises(RuntimeError, match="별도 창"):
                with reserve_folders("충돌", **{mode: [alias]}):
                    pytest.fail("folder aliases must contend")
        with reserve_folders("독립 출력", write=[unrelated]):
            pass
        proc.kill()
        proc.wait(timeout=5)
        with reserve_folders("비정상 종료 후 재시도", write=[alias]):
            pass


def test_native_process_shared_reads_and_recursive_write_conflicts(tmp_path):
    folder = tmp_path / "input"
    nested = folder / "new" / "child"
    folder.mkdir()
    with held_process(_CLAIM_PROGRAM, tmp_path / "reader-ready", "read_trees", folder):
        with reserve_folders("다른 검사", read=[folder], read_trees=[folder]):
            pass
        with pytest.raises(RuntimeError, match="범위가 겹칩니다"):
            with reserve_folders("부분 쓰기", write=[nested]):
                pytest.fail("the recursive reader must protect future children")
    with held_process(_CLAIM_PROGRAM, tmp_path / "writer-ready", "write", nested):
        with reserve_folders("폴더 단위 읽기", read=[folder]):
            pass
        with pytest.raises(RuntimeError, match="범위가 겹칩니다"):
            with reserve_folders("재귀 읽기", read_trees=[folder]):
                pytest.fail("the nested writer must block recursive readers")


_INTERRUPTED_PUBLISH = """
from pathlib import Path
import sys
from PIL import Image
from slice_file_safety import reserve_folders
import slice_stack_publish as publisher
ready, out = map(Path, sys.argv[1:])
names = [f"{i}.png" for i in range(1, 6)]
move = publisher._move_to_empty
def hold_after_first_layer(source, target):
    move(source, target)
    if source.suffix == ".new" and target.name == "1.png":
        ready.touch()
        sys.stdin.readline()
publisher._move_to_empty = hold_after_first_layer
with reserve_folders("중단할 합성", write=[out], recover_stacks=True) as refresh:
    with publisher.staged_stack(out, [], names, {".png"}, refresh=refresh) as stage:
        for name in names:
            stage.write_layer(name, lambda path: Image.new("L", (8, 8), 222).save(path))
        stage.publish(refresh=refresh, validate_inputs=lambda: None, check_cancelled=lambda: None)
"""


def test_killed_publisher_leaves_a_recoverable_record_and_no_visible_partial_set(stack_folders, tmp_path):
    _, _, out = stack_folders
    previous = snapshot(out)
    with held_process(_INTERRUPTED_PUBLISH, tmp_path / "commit-ready", out) as proc:
        proc.kill()
        proc.wait(timeout=5)
    assert (out / "1.png").read_bytes() != previous["1.png"]
    assert (out / PENDING_STACK).is_file()
    with pytest.raises(RuntimeError, match="복구 기록"):
        with reserve_folders("변경 검사", read=[out]):
            pytest.fail("the interrupted publisher must not expose partial layers")
    with reserve_folders("다음 합성", write=[out], recover_stacks=True) as refresh:
        with slice_stack_publish.staged_stack(out, [], (f"{i}.png" for i in range(1, 6)),
                                               {".png"}, refresh=refresh):
            pass
    assert snapshot(out) == previous
