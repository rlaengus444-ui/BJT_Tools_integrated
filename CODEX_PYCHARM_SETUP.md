# Codex와 PyCharm에서 GPT-6.3 Astra Max 사용하기

코딩, 설계, 테스트, 하위 에이전트 작업과 독립 검토에 모두 GPT-6.3 Astra Max(`gpt-6.3-astra`, `max`)를 사용합니다.
기본 설정은 `.codex/config.toml`, 읽기 전용 검토자 설정은 `.codex/agents/astra_reviewer.toml`, 검토를 요청할 조건은 `AGENTS.md`에서 확인합니다.

## Windows / PyCharm
1. Node.js와 Git을 설치합니다. PyCharm에서 이 GitHub 저장소를 Clone하거나 기존 클론에서 `git pull --ff-only`을 수행합니다.
2. PyCharm 하단 **Terminal**에서 프로젝트 루트인지 확인합니다.
3. Codex CLI를 업데이트합니다.
   ```powershell
   npm install -g @openai/codex@latest
   codex --version
   codex login
   codex
   ```
4. Codex에서 `/status` 및 `/model`로 모델이 `gpt-6.3-astra`이고 추론 강도가 `max`인지 확인합니다.
5. 다음 프롬프트로 일반 작업과 독립 검토를 각각 테스트합니다.
   - `suite/run_suite.py 실행 경로를 코드 변경 없이 설명해줘.`
   - `오븐 열/산소 확산 모델의 수치 안정성을 검토해줘. astra_reviewer 하위 에이전트를 호출하고 결과를 합쳐서 보고해줘. 소스 수정은 하지 마.`
6. 활성화된 하위 에이전트는 `/subagents`에서 확인합니다.

## 동작 및 주의
- PyCharm 터미널에서 Codex CLI를 실행합니다. IDE 플러그인을 사용한다면 같은 모델과 추론 강도를 지원하는지 확인합니다.
- Codex는 *신뢰한 프로젝트*의 `.codex/config.toml`을 읽습니다. 다른 작업 폴더나 명시적인 `-m` CLI 옵션은 설정을 덮어쓸 수 있습니다.
- `AGENTS.md`의 조건에 따라 독립 검토가 필요하면 `/subagents`로 `astra_reviewer` 호출 여부를 확인합니다.
- 모델 사용 가능 여부는 계정과 로그인 방식에 따라 다릅니다. Astra Max를 사용할 수 없으면 그 사실을 알리고 필요한 검토를 미완료로 기록합니다. 모델이나 추론 강도를 임의로 바꾸지 않습니다.
- 검토 지침 변경은 앱 실행코드나 EXE 변경을 포함하지 않습니다.

## 검토 원칙
변경 전 `git status`로 작업 상태를 확인하고, 변경 후 필요한 테스트를 수행합니다.
독립 검토자 `astra_reviewer`는 파일을 수정하지 않고 검토 결과만 보냅니다. 구현 담당자가 지적 사항을 반영합니다.

## 실제 검토 완료 확인과 인증 실패

[공통 검토 절차](CODEX_REVIEW_PROTOCOL.md)를 따릅니다. /subagents의 호출 표시뿐 아니라 실제 코드·시험을 읽은 검토자의 최종 응답과 지적 사항 처리 결과를 확인합니다. 401/451·토큰 갱신 실패·모델/Max 미지원·응답 누락은 검토 미완료입니다. 로그인 상태 표시만으로 성공으로 처리하지 않습니다.

같은 Astra Max를 제공하는 정식 협업 도구로 실제 검토가 성공하면 해당 경로를 기록하고 CLI 인증 복구와 구분합니다. 검토가 완료되지 않으면 일반 코딩과 오프라인 모의 검증만 진행하고, 필수 검토 대상의 최종 승인·장비 적용·배포는 보류합니다. 사용자의 별도 보류 지시는 검토가 성공해도 유지합니다.
