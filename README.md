# 한양여대 규정 검색

한양여자대학교의 교육과정 규정 6종을 검색하는 Streamlit 앱입니다. 제공된 JSONL에는 조문과 부칙을 포함해 161개 항목이 있습니다. 질문별로 관련 원문을 검색하고 FactChat이 인용한 문서 번호를 규정명과 조문에 연결합니다.

## 로컬 실행

Python 3.12 환경에서 프로젝트 루트를 작업 폴더로 사용합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run chromaDB_rag_streamlit.py
```

앱은 첫 실행 시 Hugging Face에서 한국어 임베딩 모델을 받고 `data/`의 원문으로 `mychroma/`를 구축합니다. 같은 데이터와 모델로 구축을 완료한 색인은 재사용합니다. 수동 구축에도 같은 코드를 사용합니다.

```powershell
.\.venv\Scripts\python.exe chromaDB_build.py --folder ./data --db ./mychroma
```

사이드바에 현재 검색 방식과 등록 항목 수가 표시됩니다. ChromaDB나 모델을 준비할 수 없으면 SQLite FTS5로 규정명·조문 제목·본문에서 키워드를 검색합니다. 예를 들어 ‘전문기술석사과정의 수업연한은 얼마인가요?’의 해당 근거는 전문기술석사과정학사운영규정 제7조입니다.

## FactChat

로컬에서 `.streamlit/secrets.toml.example`을 `.streamlit/secrets.toml`로 복사한 뒤 `OPENAI_API_KEY`에 학교 발급 키를 입력합니다. 파일이 이미 있으면 기존 파일을 편집합니다. `FACTCHAT_MODEL`에는 학교 계정에서 사용할 수 있는 채팅 모델 ID를 지정합니다. 키가 없거나 API 호출에 실패해도 검색 근거를 열 수 있습니다. [FactChat 모델 확인](https://docs.mindlogic.ai/docs/general/api-gateway/getting-started/models)

## Streamlit Community Cloud

저장소는 `Baegopayolo/rag-demo`, 브랜치는 `main`, 실행 파일은 `chromaDB_rag_streamlit.py`입니다. Advanced settings에서 Python 3.12를 선택하고 Secrets에 FactChat 설정을 입력합니다. Git에는 소스, JSONL, 비어 있는 키 설정 예시를 저장합니다. 가상환경, 생성된 색인과 실제 비밀 설정은 로컬 또는 Cloud에서 관리합니다. [Community Cloud 배포 문서](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

`basic_RAG.py`는 폴더에서 참고 파일을 직접 선택하는 별도의 로컬 실습 예제입니다.
