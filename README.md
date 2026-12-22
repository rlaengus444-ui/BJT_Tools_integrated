# BJT 통합도구

## BJT Studio 1.15.2 미리보기 3

[Windows x64 ZIP 다운로드](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/download/v1.15.2/BJT_1.15.2_Windows_x64.zip) · [릴리스와 SHA-256](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.15.2) · [사용 안내](suite/사용_안내.txt)

ZIP 전체를 새 폴더에 풀고 `BJT_통합프로그램.exe`를 실행하세요. BJT와 SEM에 필요한 두 Python 실행 환경이 들어 있습니다. IR의 Excel 모드에는 Microsoft Excel 데스크톱이 필요합니다. M2 변환기는 제거했고 슬라이싱 검사에서는 TIFF를 제외합니다. SEM에서는 TIFF를 계속 지원합니다.

슬라이싱 편집기에서 배치·합성, 빠른 합성, 교체·복구를 사용할 수 있습니다. 통합검사에는 번호·형식·위치·교체 경계·A/B 대조를 모았습니다. SEM은 [수정 10](https://github.com/rlaengus444-ui/sem-analysis/tree/7d40155927118453b3dd56f383fa18f92730d283)을 포함합니다. 분석 창은 검증된 별도 Python 환경에서 동작합니다.

현재 소스는 루트의 두 실행 파일과 `suite/run_suite.py`에서 같은 도구 16개를 엽니다. 구형 단일 파일 원본은 `release_tools/BJT_1.12.0.py.in`에 보존했습니다. 배포 전에 `python release_tools/check_release.py`로 소스와 버전을 확인하세요.

## 이전 버전 안내

Windows 10·11 64비트용 프로그램입니다. [1.14.1 평가판](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.14.1)은 SEM 이미지 분석과 시편 측정기를 포함해 16개 도구를 한 창에서 실행합니다. 안정판 다운로드는 [1.9.2](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.9.2)에서 제공합니다.

## 실행

[Windows EXE ZIP · 1.14.1 평가판 다운로드](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/download/v1.14.1/BJT_1.14.1_Windows_x64.zip)를 새 폴더에 모두 압축 해제한 뒤 `BJT_통합프로그램.exe`를 실행하세요. Python은 따로 설치하지 않아도 됩니다. 같은 위치의 파일과 `_internal` 폴더를 모두 유지합니다. 이미지 회복제어 내장 Excel 모드에는 **Microsoft Excel 데스크톱**이 필요합니다.

[SHA256SUMS.txt](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/download/v1.14.1/SHA256SUMS.txt)로 다운로드 파일을 확인할 수 있습니다.

1.14.1 통합 소스판은 [단일 소스 실행기](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/download/v1.14.1/BJT_1.14.1_standalone.pyw)에서 실행할 수 있습니다. Python 3.12 x64를 선택하며 첫 실행에 고정 패키지를 설치합니다. [전체 소스 ZIP](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/download/v1.14.1/BJT_1.14.1_source.zip)과 [설명서 ZIP](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/download/v1.14.1/BJT_1.14.1_manual.zip)도 제공합니다. 단독 배치 참고본은 [standalone](standalone/)에 별도로 보관합니다.

리코터 시뮬레이터에서 피딩 방향을 고릅니다. 뒤 → 앞 피딩을 마치면 앞 → 뒤 복귀 중에 스프래딩롤러가 먼저 분말을 펴고 컴팩팅롤러가 뒤따라 누릅니다. 앞 → 뒤 피딩은 한 번의 주행에서 토출·스프래딩·컴팩팅을 순서대로 진행합니다. AOR 시험·운전 속도 220 mm/s, 토출 두께 2 mm, 분말 안식각 45°, 두 롤러 지름 20 mm, 축 간격 46 mm가 기본값입니다. 세 그래프에서 커서 좌표와 곡선값을 확인할 수 있습니다. 프로그램을 다시 열면 마지막 입력과 그래프 설정이 복원됩니다. 화면 예시는 파형을 보기 쉽게 피딩롤러를 2 RPM으로 설정했습니다. [화면 예시](verification/recoater-1.12.0/recoater-preview.png) · [Windows 검증 기록](https://github.com/rlaengus444-ui/BJT_Tools_integrated/actions/runs/45609232396)

[팀 드라이브의 버전별 배포 폴더](https://drive.google.com/drive/folders/1Z2A9HwJGgo-sfBGZjvKi5u-AkzhNYCKq)

소스 실행: `python suite/run_suite.py`. 필요한 Python 환경과 패키지는 [suite/suite_runtime.py](suite/suite_runtime.py)와 [빌드 안내](suite/배포_빌드/재빌드_안내.txt)를 참고하세요.

## 1.14.1의 IR 슬라이싱 이미지 분석

- 일반 PNG와 비압축 BMP의 픽셀을 Rust로 복원하고 한 번의 순회로 중앙 도포율·중앙 평균 인쇄강도·전체 도포율을 구합니다. PNG 압축은 zlib로 풉니다. 지원하지 않는 형식이나 네이티브 라이브러리가 없는 환경에서는 Pillow를 사용합니다.
- 이미지 크기와 CPU에 따라 최대 6개 층을 함께 분석합니다. 층 순서, 무분사 연속층 수, 분석 결과 CSV와 Excel 제어식은 유지합니다.
- [Windows 비교 시험](https://github.com/rlaengus444-ui/BJT_Tools_integrated/actions/runs/49252912974)에서 합성 ZIP 184층을 1.14.0과 비교했습니다. 실제 장비를 작동하거나 가열 출력을 변경하지 않았습니다.

## 1.14.0의 SEM 이미지 분석과 쉘 두께

- **SEM 이미지 분석**에서 이미지를 열거나 끌어 놓고 명암 경계와 분석 영역을 지정합니다. 세 구간의 면적비를 확인하고 여러 이미지의 결과, 평균, 표준편차와 미리보기를 XLSX로 저장합니다. [SEM 사용설명서](suite/manuals/sem.html)
- **모델·격자·STL**은 외부 빈 공간에서 내부 빈 공간까지의 최단거리를 복셀 경계 기준으로 계산합니다. 오목한 모서리와 단차에서 설정 두께에 필요한 복셀을 통째로 보존합니다. 설정과 해상도에 따라 벽이 조금 더 두꺼워지거나 좁은 공간이 채워질 수 있습니다.

## 1.13.5의 Shell Printing 개선

- STL은 작업마다 별도의 임시 폴더에서 검증한 후 저장합니다. 임시 파일이나 실행 기록의 이름이 입력과 겹쳐도 원본을 덮지 않습니다.
- 배치·겹치기는 파일을 쓰기 전에 입력과 출력의 충돌을 확인합니다. 입력과 다른 출력 폴더를 선택하세요.
- 슬라이스 교체는 모든 백업을 검증한 후 시작합니다. 도중에 실패하면 변경된 파일만 복구해 내용을 대조합니다. 원본은 별도로 보관하고 작업용 복사본을 사용하세요.
- Rust로 이미지 합성과 STL 모서리 검사를 가속합니다. 사용하지 않는 보간 방식 두 가지의 초기화를 줄였습니다. IR 피드백, 쉘 두께, 격자와 층수의 계산 방식은 유지합니다.

## 1.13.4의 IR 피드백 개선

M1·M2·S3에서 바탕화면 `Monitoring`의 현재 작업 CSV에 기록된 완료 층의 `T_recoating`으로 다음 층의 `Heating output`을 계산합니다. M2에서 계산값이 0.3% 미만이면 기존 출력 설정을 유지합니다.

- Rust로 작업 로그에서 자동 출력 기록을 찾고 CSV의 행 경계와 날짜를 판독합니다. 지원하지 않는 형식이나 라이브러리를 사용할 수 없는 환경에서는 기존 Python 처리를 사용합니다.
- 일반 슬라이싱 이미지와 CSV를 작은 단위로 읽어 메모리 사용을 줄입니다. CSV는 매번 두 번 읽어 비교하고, 같은 판독 안에서 동일한 구간의 해시만 재사용합니다.
- Excel 파일 준비 중 수식의 시트 참조와 셀을 검사할 때 중복 처리를 줄였습니다. 내장 파일의 원본 해시와 사용자 지정 시트의 수식 검사는 유지합니다.
- IR 입력 후 Save 직전에 CSV에 다음 행이 추가되거나 수정 시각만 바뀌어도 같은 파일·작업과 기존 계산 내용이 확인되면 저장을 한 번 진행합니다. 저장 결과가 불확실한 요청은 반복하지 않습니다.
- 장시간 출력 도중 다시 연결할 때 최근 로그에 없는 작업 시작 기록을 앞쪽에서 찾습니다.
- 내장 이미지 회복제어 Excel은 3,001번째 계산부터 작업용 사본에 수식 행을 추가하며 기존 이력을 유지합니다. 사용자 지정 시트에는 기존 수식 범위가 적용됩니다.

이전 1.13.3 평가판에서는 모의 Windows 컨트롤러로 세 장비의 CSV 추가 뒤 저장과 완료 기록을 확인했습니다. 1.13.4에서는 합성 입력으로 판독 결과를 비교하고, 내장 Excel 파일의 해시와 계산 영역이 유지되는지 확인했습니다.

실제 장비 운전 중의 출력 저장과 히터 동작은 시험하지 않았습니다.

## 포함 기능

| 도구 | 기능 |
| --- | --- |
| 모델·격자·STL | 모델·슬라이싱 이미지에서 쉘·격자 STL 생성 |
| 슬라이싱 배치·합성 | 이미지·STL 이동·회전·복제, 레이어 합성 |
| 폴더 겹치기 | 여러 슬라이싱 폴더를 레이어별로 합성 |
| 슬라이싱 교체 | 번호 범위 교체·백업·복구·검사 |
| 슬라이싱 위치 검사 | 교체 경계·인접층의 위치 이동 확인 |
| 오븐 열확산 시뮬레이터 | 3D 열전달·산소 확산·열전대 보정, 시간별 3D 재생·일시정지·정지, 한국어·영어 선택 |
| 슬라이싱 일치성 검사 | 픽셀·위치·해상도·비트 수·형식 비교 |
| 번호 복제·누락 검사 | 번호 범위 복제, 누락·중복 확인 |
| 시퀀스별 Z값 | M1 레이어별 Z값 조회·CSV 저장 |
| 슬라이싱 통합검사 | 번호·형식·위치·교체 경계 및 A/B 비교 |
| 모델 자동 배치 | STEP/STL 수량·24개 자세·내장 정책으로 3D 배치, 검증·CHITUBOX 저장 |
| 치투 오브젝트 검사 | 파일 끌어놓기, 겹침·접촉·최소 간격 검사, 문제 쌍 3D 확인 |
| 리코터 시뮬레이터 | 피딩 방향 선택, 파형에 따른 분말 공급, 토출·더미·연속피딩 비교 그래프와 커서 좌표 |
| IR 피드백 제어 | 이미지 회복제어 Excel 내장, 수동 이미지 분석, 층별 IR 제어·그래프·CSV/PNG 저장 |
| 시편 측정기 | VLD4·STEP(.step/.stp)·STL 열기, 사각 시편 중앙 치수와 원기둥 평균 지름·높이 측정 및 CSV 내보내기, VLD4를 STL로 저장 |

입력값과 입력 목록은 종료할 때 사용자별로 저장되고 다음 실행에서 복원됩니다. 도구별 조작법은 프로그램의 사용설명서 또는 [오프라인 설명서](suite/manuals/index.html)를 확인하세요.

## 이전 버전

- [1.13.2 평가판 · IR 저장 전 작업 로그 확인](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.13.2).
- [1.12.1 평가판 · M2 IR 피드백 제어](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.12.1).
- [1.12.0 평가판 · AOR 리코터 시뮬레이터](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.12.0) · [배포 검증 기록](verification/recoater-1.12.0/).
- [안정판 1.9.2](https://github.com/rlaengus444-ui/BJT_Tools_integrated/releases/tag/v1.9.2): [Windows 검증·배포 기록](verification/step-material-1.9.2/).
- [통합프로그램 1.6.2](versions/suite-v1.6.2/): 팀드라이브 원본 소스와 출처·무결성 기록.
- 저장소 루트의 [모델·격자 단일 도구 v5.6](BJT_model_to_lattice_STL_all_in_one.py)은 기존 원본으로 보존했습니다. 통합프로그램 버전과 별도로 관리합니다.
- 이전 모델·격자 소스와 검증 범위: [HISTORY.md](HISTORY.md).

## 모델 자동 배치 통합 · 1.9.0

1.8.0의 기존 도구와 Rust 코드를 보존하고, 제공된 608회 학습 정책을 사용하는 모델 자동 배치를 같은 Tk/ttk 창에 추가했습니다. 신규 학습은 제공하지 않습니다. 통합 단일 실행 파일은 `BJT_통합프로그램.py`이며 단독 배치 참고본은 [standalone](standalone/)에 별도로 보관합니다. 검증 결과는 [verification/packing-policy](verification/packing-policy/)에 기록합니다.

## 모델 자동 배치 표시 개선 · 1.9.1

배치 수량·비율과 경과 시간, 정밀 탐색 추가 시간을 포함한 남은 탐색 한도를 표시합니다. 준비·XY 정렬·최종 검증은 별도 단계로 표시하며 전체 완료 시각을 예측하지 않습니다.

3D 화면은 VTK 깊이 버퍼로 원본 표면 전체를 표시해 얇은 벽의 앞뒤 면이 뒤섞이는 현상을 해결했습니다. 면을 생략하지 않고 복사본끼리 메시 데이터를 공유합니다. 빌드박스·원점·XYZ축만 남기고 숫자 눈금·격자를 없앴습니다. 화면 표시 오류가 나도 검증된 결과는 저장할 수 있습니다.

검증과 Sol 검토 기록은 [verification/preview-progress](verification/preview-progress/)에 있습니다. 추가 Windows EXE 검증과 게시 결과는 [Windows 배포 기록](verification/preview-progress/windows-release-1.9.1/)에 있습니다.

## IR 피드백 통합 · 1.10.0

1.9.2 최신 소스에 IR 모듈 `2026.11.12-layer-validity.1`과 원본 이미지 회복제어 계산시트를 통합했습니다. IR 도구의 기본 선택은 **이미지 회복제어 (내장 Excel)**이며 계산시트 파일을 따로 지정하지 않아도 됩니다. Microsoft Excel 데스크톱이 필요합니다. 기존 기본 알고리즘과 사용자 Excel 선택도 유지합니다.

슬라이싱 ZIP 또는 이미지 전체 선택 후 반경·DPI를 확인해 분석하고 연결하세요. 입력은 복원하지만 연결·장비 PID·이미지 분석 결과는 복원하지 않습니다. [조작 방법](suite/manuals/ir_feedback.json)과 [통합 검증](verification/ir-integration/README.md)을 확인하세요. 최종 제어 승인과 실제 장비 적용은 보류 중입니다.
