"""Stage checked Windows CI outputs for an evaluation prerelease."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


REPOSITORY = 'rlaengus444-ui/BJT_Tools_integrated'
M2_RELEASE_REF = 'refs/heads/deliver/ir-m2-1.12.1'
M2_PATCH_REF = 'refs/heads/deliver/ir-m2-1.12.2'
IR_LOG_SAVE_REF = 'refs/heads/deliver/ir-log-save-1.13.2'
IR_CONTINUITY_REF = 'refs/heads/deliver/ir-continuity-1.13.3'
IR_RUST_REF = 'refs/heads/deliver/ir-rust-1.13.4'
SHELL_PRINTING_REF = 'refs/heads/deliver/shell-printing-1.13.5'
SEM_REF = 'refs/heads/deliver/sem-1.14.0'
M2_RELEASE_REFS = {
    M2_RELEASE_REF: '1.12.1',
    M2_PATCH_REF: '1.12.2',
    IR_LOG_SAVE_REF: '1.13.2',
    IR_CONTINUITY_REF: '1.13.3',
    IR_RUST_REF: '1.13.4',
    SHELL_PRINTING_REF: '1.13.5',
    SEM_REF: '1.14.0',
    'refs/heads/deliver/ir-slices-1.14.1': '1.14.1',
    'refs/heads/deliver/ir-schema-1.14.2': '1.14.2',
}
RELEASE_REFS = {
    'refs/heads/feature/recoater-simulator-1.11.0': '1.11.0',
    'refs/heads/feature/recoater-aor-1.12.0': '1.12.0',
    **M2_RELEASE_REFS,
}


def api(endpoint, *args):
    return json.loads(subprocess.check_output(['gh', 'api', endpoint, *args], encoding='utf-8'))


def m2_release_id(tag_name, commit, run_id):
    repo_api = f'repos/{REPOSITORY}'
    releases = api(f'{repo_api}/releases?per_page=100', '--paginate', '--slurp')
    candidates = [row for page in releases for row in page if row['tag_name'] == tag_name]
    if (len(candidates) > 1 or candidates and
            (candidates[0]['target_commitish'] != commit or candidates[0]['prerelease'] is not True)):
        raise RuntimeError('An existing release differs from the requested prerelease')

    tag_ref = f'refs/tags/{tag_name}'
    tag_refs = [row for row in api(f'{repo_api}/git/matching-refs/tags/{tag_name}') if row['ref'] == tag_ref]
    if not tag_refs:
        if candidates:
            raise RuntimeError('The existing release has no matching tag')
        api(f'{repo_api}/git/refs', '--method', 'POST', '-f', f'ref={tag_ref}', '-f', f'sha={commit}')
    else:
        ref_object = tag_refs[0]['object']
        if len(tag_refs) != 1 or ref_object['type'] != 'commit' or ref_object['sha'] != commit:
            raise RuntimeError('An existing tag points to another revision')
    if candidates:
        return candidates[0]['id']

    version = tag_name.removeprefix('v')
    evaluation = 'IR 피드백 평가판' if version in ('1.12.2', '1.13.2', '1.13.3', '1.13.4') else 'M2 IR 피드백 평가판'
    if version == '1.13.5':
        evaluation = 'Shell Printing 평가판'
    if version == '1.14.0':
        evaluation = 'SEM 이미지 분석과 쉘 두께 개선 평가판'
    if version == "1.14.1":
        evaluation = "IR 슬라이싱 이미지 분석 개선 평가판"
    title = f'BJT 통합프로그램 {version} · {evaluation}'
    update = (
        'M1·M2·S3 입력란에 포커스가 있어도 Sequences 화면으로 전환하고 IR 설정을 저장합니다. '
        'UI와 Excel 응답이 지연되면 완료를 기다리고, 저장은 한 번만 요청합니다. '
        '설정 파일에서 저장값을 확인하면 다음 층에서 자동 제어를 재개합니다.\n\n'
        'Sequences는 화면 전체 설정을 저장하므로 마지막 확인 이후 수정한 값도 함께 저장될 수 있습니다.\n\n'
        if version == '1.12.2' else ''
    )
    if version == '1.13.2':
        update = (
            'M1·M2·S3의 작업 로그를 IR 값 입력 전에 확인합니다. 입력이 끝난 뒤 로그가 추가되거나 '
            '층 기록이 갱신돼도 Save를 진행합니다. 1.13.1에 포함된 시편 측정기를 사용할 수 있습니다.\n\n'
        )
    intro = (
        'IR 피드백 제어에서 M2를 선택하면 바탕화면 `Monitoring`의 현재 런 CSV에서 '
        '새 완료 층의 `T_recoating`을 읽어 `Sequences → Heating output`에 다음 층 출력을 저장합니다. '
        'M2에서 계산값이 0.3% 미만이면 기존 출력 설정을 유지합니다.\n\n'
    )
    verification = (
        '기존 평가판의 실제 M2에서는 창 식별과 설정 조회까지 확인했습니다. '
        '이번 버전의 출력 저장은 모의 Windows 컨트롤러로 검증했습니다. '
        'IR의 실제 장비 적용과 최종 제어 승인은 보류 상태입니다.\n\n'
    )
    if version == '1.13.3':
        intro = 'M1·M2·S3의 IR 피드백 제어에서 장시간 출력 중 재연결과 자동 저장을 개선했습니다.\n\n'
        update = (
            '- IR 입력 후 Save 직전에 `Monitoring` CSV에 다음 행이 추가되거나 수정 시각만 바뀌어도 '
            '같은 파일과 작업이 확인되고 계산에 사용한 내용이 그대로면 저장을 한 번 진행합니다. '
            '저장 결과가 불확실한 요청은 반복하지 않습니다.\n'
            '- 장시간 출력 도중 다시 연결할 때 최근 로그에 없는 작업 시작 기록을 앞쪽에서 찾습니다.\n'
            '- 내장 이미지 회복제어 Excel은 기존 계산 이력을 유지하며 3,001번째 계산부터 작업용 사본에 '
            '수식 행을 추가합니다. 사용자 지정 시트의 수식 범위는 유지됩니다.\n'
            '- M2에서 계산값이 0.3% 미만이면 기존 출력 설정을 유지합니다.\n\n'
        )
        verification = (
            '모의 Windows 컨트롤러에서 세 장비의 CSV 추가 시 저장과 완료 기록을 확인했습니다. '
            'Microsoft Excel에서 계산 횟수를 경계 직전으로 설정해 2,997~3,002회 결과와 초기화 후 결과를 비교했습니다. '
            'M2 PC에 프로그램을 설치하는 것과 실제 운전 중 IR 제어를 검증하는 것은 별개입니다. '
            '실제 장비의 출력 저장과 히터 동작은 검증하지 않았으며 최종 제어 승인은 보류 상태입니다.\n\n'
        )
    if version == '1.13.4':
        intro = 'M1·M2·S3의 IR 피드백 제어에서 로그·CSV 판독과 슬라이싱 이미지 처리를 개선했습니다.\n\n'
        update = (
            '- Rust로 자동 출력 로그를 찾고 CSV 행 경계와 날짜를 판독합니다. '
            '지원하지 않는 형식이나 라이브러리를 사용할 수 없는 환경에서는 기존 Python 처리를 사용합니다.\n'
            '- 일반 이미지와 CSV를 작은 단위로 읽습니다. CSV는 두 번 읽어 비교하고, '
            '로그와 CSV의 같은 구간을 중복 계산하는 작업을 줄였습니다.\n'
            '- Excel 파일 준비 중 셀과 수식의 시트 참조를 확인하는 작업을 줄였습니다. '
            '기존 파일 및 수식 검증 조건은 유지합니다.\n'
            '- 저장 결과가 불확실한 요청은 반복하지 않습니다. M2에서 계산값이 0.3% 미만이면 기존 출력 설정을 유지합니다.\n\n'
        )
        verification = (
            '합성 입력으로 판독 결과를 비교하고 내장 Excel 파일의 해시와 계산 영역을 확인했습니다. '
            '실제 장비 운전 중의 출력 저장과 히터 동작은 시험하지 않았습니다.\n\n'
        )
    if version == '1.13.5':
        intro = 'Shell Printing에서 원본 파일을 보호하고 이미지 합성과 STL 검사를 가속했습니다.\n\n'
        update = (
            '- STL을 작업마다 만든 임시 폴더에서 검증한 뒤 최종 파일로 저장합니다. '
            '실행 기록과 출력이 입력을 덮는 경우도 확인합니다.\n'
            '- 슬라이싱 배치와 폴더 겹치기에서 입력과 출력이 충돌하는지 먼저 확인합니다. '
            '교체는 전체 백업을 확인한 뒤 진행하며 복구한 파일을 원본과 대조합니다.\n'
            '- Rust로 폴더 겹치기와 STL 모서리 검사를 가속하고, '
            '사용하지 않는 보간 방식 두 가지의 시작 검사를 분리했습니다.\n'
            '- IR 피드백과 쉘 두께, 격자 및 층수 계산 방식은 그대로 유지했습니다.\n\n'
        )
        verification = (
            '원본은 별도로 보관하세요. 교체는 작업용 복사본에서 진행하고, '
            '배치와 겹치기 결과는 입력과 다른 폴더에 저장하세요. 실제 장비 출력은 시험하지 않았습니다.\n\n'
        )
    if version == '1.14.0':
        intro = 'SEM 이미지 분석을 추가하고 모서리와 단차의 쉘 두께 계산을 개선했습니다.\n\n'
        update = (
            '- **SEM 이미지 분석**에서 8·16비트 이미지를 열고 명암 경계와 분석 영역을 지정합니다. '
            '세 구간의 면적비를 계산하고 현재·누적 결과와 분석 이미지를 XLSX로 저장합니다.\n'
            '- **모델·격자·STL**은 복셀 경계 간 최단거리로 쉘을 계산합니다. '
            '오목한 모서리와 층간 단차에 필요한 복셀을 통째로 남겨 벽 두께를 확보합니다. '
            '해상도에 따라 벽이 조금 두꺼워지거나 좁은 내부 공간이 채워질 수 있습니다.\n\n'
        )
        verification = '합성 이미지와 모델로 검증했습니다. 출력물의 실제 벽 두께는 별도 측정이 필요합니다.\n\n'
    if version == '1.14.1':
        intro = 'IR 피드백제어에서 슬라이싱 이미지 분석 속도를 개선했습니다.\n\n'
        update = ('- 일반 PNG와 비압축 BMP의 픽셀 복원과 중앙·전체 도포율 집계에 Rust를 사용합니다.\n'
                  '- 이미지 크기와 CPU에 따라 최대 6개 층을 동시에 분석합니다. 결과 순서와 Excel 계산은 유지합니다.\n'
                  '- 지원 범위 밖의 이미지는 기존 Pillow 경로로 처리합니다. ZIP 압축 해제는 기존 방식을 유지합니다.\n\n')
        verification = '합성 이미지로 기존 계산과 대조했습니다. 실제 장비 제어는 변경하거나 시험하지 않았습니다.\n\n'
    if version == '1.14.2':
        intro = 'M2에서 사전 공급 시간 항목이 추가된 설정을 읽을 때 IR 피드백이 설정 확인 단계에서 대기하던 문제를 수정했습니다.\n\n'
        update = ('기존 설정 구성과 Printing/PreFeedDurationMs 정수 항목이 추가된 구성을 지원합니다. '
                  '다른 미확인 구성과 저장되지 않은 화면 편집값은 계속 검사합니다.\n\n')
        verification = '설정 호환성과 오류 차단을 오프라인으로 검증했습니다. 실제 장비의 가열 출력 적용은 별도 확인이 필요합니다.\n\n'
    notes = (
        f'{intro}{update}'
        f'Windows 10·11 64비트에서는 `BJT_{version}_Windows_x64.zip`을 새 폴더에 모두 풀고 '
        '`BJT_통합프로그램.exe`를 실행하세요. `_internal` 폴더를 함께 유지합니다. '
        '내장 이미지 회복제어 모드에는 Microsoft Excel 데스크톱이 필요합니다.\n\n'
        f'{verification}'
        f'[Windows 빌드·검증](https://github.com/{REPOSITORY}/actions/runs/{run_id}) · '
        f'빌드 커밋 `{commit}`. `SHA256SUMS.txt`에서 다운로드 파일을 확인할 수 있습니다.'
    )
    release = api(f'{repo_api}/releases', '--method', 'POST', '-f', f'tag_name={tag_name}',
                  '-f', f'target_commitish={commit}', '-f', f'name={title}', '-f', f'body={notes}',
                  '-F', 'draft=true', '-F', 'prerelease=true', '-f', 'make_latest=false')
    return release['id']


def stage(output, release_id):
    ref = os.environ.get('GITHUB_REF')
    event = os.environ.get('GITHUB_EVENT_NAME')
    run_id = os.environ.get('GITHUB_RUN_ID', '')
    version = RELEASE_REFS.get(ref)
    publish_m2 = release_id is None and ref in M2_RELEASE_REFS and event == 'push' and run_id.isdecimal()
    named_draft = release_id is not None and release_id > 0 and ref not in M2_RELEASE_REFS and event == 'workflow_dispatch'
    if (os.environ.get('GITHUB_REPOSITORY') != REPOSITORY or version is None
            or not (publish_m2 or named_draft) or not os.environ.get('GH_TOKEN')):
        raise RuntimeError('An approved release branch, matching event and job token are required')
    tag_name = f'v{version}'
    assets = {f'BJT_{version}_{name}' for name in
              ('Windows_x64.zip', 'source.zip', 'manual.zip', 'standalone.pyw')} | {'SHA256SUMS.txt'}
    summary = json.loads((output / 'reports/native-summary.json').read_text(encoding='utf-8'))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if (summary.get('passed') is not True or summary['version'] != version
            or commit != summary['commit'] or commit != os.environ.get('GITHUB_SHA')
            or summary['checks']['features-exe']['passed'] is not True):
        raise RuntimeError('A successful Windows build of this exact revision is required')
    folder = output / 'release-assets'
    expected = summary['assets']
    if set(expected) != assets or {path.name for path in folder.iterdir()} != assets:
        raise RuntimeError('Expected the five verified release assets')
    for name, proof in expected.items():
        path = folder / name
        with path.open('rb') as stream:
            sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.stat().st_size != proof['bytes'] or sha256 != proof['sha256']:
            raise RuntimeError('Build asset changed: ' + name)

    if publish_m2:
        release_id = m2_release_id(tag_name, commit, run_id)
    release_api = f'repos/{REPOSITORY}/releases/{release_id}'

    def require_tag():
        tag = api(f'repos/{REPOSITORY}/git/ref/tags/{tag_name}')
        if tag['object']['type'] != 'commit' or tag['object']['sha'] != commit:
            raise RuntimeError('The release tag must point to the exact build revision')

    def read_release(draft):
        release = api(release_api)
        if (release['id'] != release_id or (draft is not None and release['draft'] is not draft)
                or release['prerelease'] is not True or release['tag_name'] != tag_name
                or release['target_commitish'] != commit):
            raise RuntimeError('The prerelease status or revision differs from the requested publication')
        present = {}
        for asset in release['assets']:
            name = asset['name']
            proof = expected.get(name)
            if (proof is None or name in present or asset['state'] != 'uploaded'
                    or asset['size'] != proof['bytes'] or asset['digest'] != 'sha256:' + proof['sha256']):
                raise RuntimeError('Unexpected asset in the prepared draft: ' + name)
            present[name] = asset['id']
        return release['draft'], present

    require_tag()
    draft, uploaded = read_release(None if publish_m2 else True)
    if draft is True:
        for name in sorted(expected):
            if name not in read_release(True)[1]:
                endpoint = f'https://uploads.github.com/{release_api}/assets?name={name}'
                api(endpoint, '--method', 'POST', '--header', 'Content-Type: application/octet-stream',
                    '--input', str(folder / name))
                if name not in read_release(True)[1]:
                    raise RuntimeError('Draft upload was not confirmed: ' + name)
        draft, uploaded = read_release(True)
    if set(uploaded) != assets:
        raise RuntimeError('The release asset set is incomplete')
    if publish_m2 and draft is True:
        require_tag()
        api(release_api, '--method', 'PATCH', '-F', 'draft=false', '-f', 'make_latest=false')
        draft, uploaded = read_release(False)
        if set(uploaded) != assets:
            raise RuntimeError('The published release asset set changed')
    require_tag()
    print(json.dumps({'release_id': release_id, 'tag': tag_name, 'commit': commit,
                      'draft': draft, 'asset_ids': uploaded, 'assets': expected}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--release-id', type=int)
    args = parser.parse_args()
    stage(args.output, args.release_id)
