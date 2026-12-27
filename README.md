# Max-Relay v1.1.0 OpenCode 플러그인 설치 안내

OpenCode에서 Max-Relay 채팅 모델과 이미지 생성 기능을 사용하기 위한 플러그인 설치 안내입니다.

## 확인 환경 및 사전 준비

- **확인 환경**: macOS, OpenCode 2.6.7 (두 개 프로젝트에서 실제 이미지 생성 확인)
- **필수 인증 정보**: 운영자가 별도 발급한 **채팅 API 키**와 **이미지용 전용 토큰**이 필요합니다.
- **발급 안내**: 공개 서비스 신청이나 키·토큰 제공은 지원하지 않습니다.
- **빌드 불필요**: 배포된 소스를 그대로 사용합니다.

## 설치 방법

아래 경로는 배포 ZIP 압축 해제 루트 기준입니다.

1. **플러그인 복사**
   - `opencode/plugins/max-relay-chat` 폴더를 `~/.config/opencode/plugins` 아래로 복사합니다.

2. **OpenCode 설정 병합**
   - `opencode/opencode.example.json`에서 `providers.maxrelay`와 `plugins` 항목만 기존 `~/.config/opencode/opencode.json`에 병합합니다.
   - 기존 설정은 덮어쓰지 않고 그대로 보존합니다.

3. **채팅 API 키 연결**
   - OpenCode에서 `maxrelay` 프로바이더에 발급받은 채팅 API 키를 연결합니다.

4. **이미지용 전용 토큰 설정**
   - `max-relay/opencode-client.example.json`을 `~/.config/max-relay/opencode-client.json`으로 복사합니다.
   - 파일 권한을 `chmod 600 ~/.config/max-relay/opencode-client.json`으로 설정한 뒤 `token` 항목에 발급받은 전용 토큰을 입력합니다.

5. **적용 및 모델 선택**
   - OpenCode 앱을 재시작한 뒤 모델로 `릴레이 맥스 Qwen4`를 선택합니다.

## 동작 및 주의 사항

- **자동 이미지 요청 판단**: 모든 프로젝트 대화에서 별도 명령어 없이 문맥상 이미지 요청을 자동 판단합니다. 문맥에 따라 오판할 수 있습니다.
- **저장 경로**: 생성된 그림 파일은 `~/Pictures/Max-Relay`에 저장됩니다.
- **데이터 전송 및 보안**: 대화 내용과 이미지 요청은 릴레이 서버로 전송됩니다. 비밀번호, 키, 개인정보 등 민감정보를 입력하지 마세요.
- **미연결 조기 감지**: 로컬 TS Ollama가 연결되지 않은 상태를 조기에 감지합니다.
