"""Verify the Studio release against suite/source_manifest.json. --sync is for maintainers."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "suite"
MANIFEST = BASE / "source_manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", action="store_true", help="regenerate labels and reviewed local source hashes")
    parser.add_argument("--sem", type=Path, help="verify against a clean git checkout of standalone SEM")
    args = parser.parse_args()
    m = json.loads(MANIFEST.read_text("utf8"))
    version, channel = m["suite_version"], m["channel"]
    rev, label = m["sem_revision"], m["sem_label"]
    ids = [x["id"] for x in m["tools"]]
    if len(set(ids)) != 16 or len(ids) != 16 or "sem" not in ids:
        raise SystemExit("Unexpected tool registry")
    if (ROOT / "BJT_통합프로그램.py").read_bytes() != (ROOT / "BJT_통합프로그램.pyw").read_bytes():
        raise SystemExit("Source launchers differ")
    if args.sem:
        def git(*flags):
            return subprocess.check_output(["git", "-C", str(args.sem), *flags])
        if git("rev-parse", "HEAD").decode().strip() != rev:
            raise SystemExit("SEM revision differs")
        tracked = {s.decode() for s in git("ls-files", "-z", "sources").split(b"\0") if s}
        local = {str(f.relative_to(BASE).as_posix()) for f in (BASE/"sources/semkit").glob("*.py")}
        if not local.issubset(tracked):
            raise SystemExit("Unexpected local SEM modules")
        for name in sorted(tracked):
            if (BASE / name).read_bytes() != git("show", f"{rev}:{name}"):
                raise SystemExit(f"Different SEM file: {name}")
        print(f"SEM {rev[:7]}: {len(tracked)} source files match")
    pending = []

    def update(path, data):
        if path.read_bytes() != data:
            if args.sync:
                path.write_bytes(data)
            else:
                pending.append(path.name)

    def edit(path, rules):
        p = BASE / path
        text = p.read_bytes().decode("utf8")
        for pattern, target in rules:
            text, count = re.subn(pattern, lambda _: target, text)
            if not count:
                raise SystemExit(f"Missing version marker: {p.name} {pattern}")
        update(p, text.encode("utf8"))

    ver = r"\b1\.\d+\.\d+\b"
    tag = (r"미리보기 \d+", channel)
    old_label = (r"수정 \d+(?: \d+차본)?", label)
    portable = "배포_빌드/studio_portable/"
    edit(portable+"Studio.cs", [(ver+r"\.0", version+".0")])
    edit(portable+"START.txt", [(ver, version), tag])
    edit("배포_빌드/version_info.txt", [(ver, version), (r"\(1, \d+, \d+, 0\)", str((*map(int, version.split(".")), 0)))])
    edit("사용_안내.txt", [(r"(?<=BJT Studio )"+ver, version), tag, (r"(?<=sem-analysis )[a-f0-9]{7}", rev[:7]), old_label])
    readme = ROOT / "README.md"
    head, sep, history = readme.read_bytes().decode("utf8").partition("## 이전 버전 안내")
    if not sep:
        raise SystemExit("Missing historical section")
    current = r"(?:(?<=BJT Studio )|(?<=/download/v)|(?<=/tag/v)|(?<=/BJT_))1\.\d+\.\d+(?!\.py\.in)"
    for pattern, target in [(current, version), tag, old_label, (r"(?<=sem-analysis/tree/)[0-9a-f]{40}", rev)]:
        head = re.sub(pattern, target, head)
    if "release_tools/BJT_1.12.0.py.in" not in head or not (ROOT / "release_tools/BJT_1.12.0.py.in").is_file():
        raise SystemExit("Missing historical template")
    update(readme, (head + sep + history).encode("utf8"))
    for p in (BASE/"manuals").glob("*"):
        if p.suffix not in (".html", ".json"):
            continue
        text = p.read_bytes().decode("utf8")
        text = re.sub(r"\b1\.15\.\d+\b", version, text)
        if p.stem in ("sem", "index"):
            text = re.sub(*old_label, text)
        update(p, text.encode("utf8"))
    sem_tool = next(t for t in m["tools"] if t["id"] == "sem")
    sem_tool["description"] = label + " · 단일·일괄 분석, C 후보 대조와 Excel 내보내기"
    deps = {d["path"]: d for d in m["dependencies"]}
    def add(path, keys, description):
        deps.setdefault(path, dict(path=path, tools=keys, purpose=description))
    for folder, keys in (("sources/semkit", ["sem"]), ("bjt_model", ["bjt"])):
        for f in sorted((BASE/folder).rglob("*.py")):
            add(f.relative_to(BASE).as_posix(), keys, "분리 모듈")
    for path in ("sources/SEM.ico", "sources/SEM_분석기_정밀최적_고속.pyw"):
        add(path, ["sem"], "SEM 전용 실행 파일과 아이콘")
    if (BASE / "slice_stack_publish.py").is_file():
        add("slice_stack_publish.py", ["arrange", "overlay"], "출력 세트 보존과 복구")
    for path in ("studio_activity.py", "suite_input_schema.py", "suite_settings_merge.py", "suite_settings_store.py", "run_suite.py"):
        if (BASE/path).is_file():
            add(path, ids, "통합 실행·작업 상태·공통 설정")
    for path, owners in (
        ("layer_pixels.py", ["nesting", "exchanger", "bjt", "arrange", "overlay", "ir_feedback", "inspection"]),
        ("layer_numbers.py", ["bjt", "arrange", "overlay", "exchanger", "inspection", "ir_feedback", "number_tools"]),
        ("layer_mapping.py", ["arrange", "overlay", "inspection"]),
        ("powdernest/search.py", ["nesting"]), ("powdernest/signatures.py", ["nesting"]),
        ("chitu_overlap/mesh.py", ["chitu_checker"]),
        ("chitu_overlap/mesh_validation.py", ["chitu_checker"]),
        ("ir_feedback/observation_policy.py", ["ir_feedback"]),
        ("suite_runtime.py", ids), ("slice_compare_cli.py", ["compare"]),
        ("sources/sem_analysis.py", ["sem"]), ("BJT_Tools_통합.pyw", ids), ("BJT_통합도구.pyw", ids),
    ):
        add(path, owners, "공통 처리 및 실행 모듈")
    for path, extra in (("layer_mapping.py", ["inspection"]),
                        ("layer_pixels.py", ["nesting", "exchanger"]),
                        ("slice_file_safety.py", ["nesting", "ir_feedback", "chitu_checker"]),
                        ("slice_stack_publish.py", ["compare", "chitu_checker", "exchanger", "bjt", "nesting", "inspection"])):
        deps[path]['tools'] = list(dict.fromkeys(deps[path]['tools'] + extra))
    inventory = json.loads((ROOT/'release_tools/studio_inventory.json').read_bytes())
    m["portable_helpers"] = [
        dict(path=path, checkout=source, sha256=hashlib.sha256((BASE/source).read_bytes()).hexdigest())
        for path, source in inventory["helpers"].items()
    ]
    m["dependencies"] = list(deps.values())
    for d in m["tools"] + m["dependencies"]:
        f = BASE / (d.get("source") or d["path"])
        data = f.read_bytes()
        d.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    update(MANIFEST, (json.dumps(m, indent=2, ensure_ascii=False)+"\n").encode())
    if pending:
        raise SystemExit("Stale release metadata: " + ", ".join(pending))
    print(f"BJT {version} / {len(ids)} tools / {len(deps)} dependencies")


if __name__ == "__main__":
    main()
