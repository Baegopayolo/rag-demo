"""
JSONL 폴더 -> 라인 단위 chunking -> ChromaDB 신규 생성

  - 폴더 안의 *.jsonl 을 모두 읽고, '한 줄(line) = 한 chunk' 로 저장합니다.
  - 임베딩: jhgan/ko-sroberta-multitask (기존 RAG 코드와 동일한 모델·max_length=512·mean pooling)
  - 컬렉션 이름: HYWU-RuleDocuments  (기존 RAG 코드의 COLLECTION_NAME 과 동일)
  - 기본 DB 경로: ./mychroma

사용:
  python chromaDB_build.py --folder ./data
  python chromaDB_build.py --folder ./data --text-key 조문내용
  python chromaDB_build.py --folder ./data --append

설치:
  pip install -r requirements.txt
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

# =========================
# 설정
# =========================
DEFAULT_DB = "./mychroma"
COLLECTION_NAME = "HYWU-RuleDocuments"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
MODEL_REVISION = "8fca7c9c98c26599be0e14b9916b11a756a26f19"
ONNX_MODEL = "onnx/model_qint8_avx512_vnni.onnx"
EMBED_BATCH = 8
# --text-key 를 주지 않을 때, 아래 키를 순서대로 찾아 본문으로 사용 (없으면 JSON 전체 문자열)
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")


# =========================
# 1) 임베딩 (기존 코드와 동일한 모델/방식)
# =========================
class Embedder:
    """CPU ONNX inference with attention-mask mean pooling for documents and queries."""

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def model_file(name):
            return hf_hub_download(EMBED_MODEL_NAME, name, revision=MODEL_REVISION)

        self.tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(model_file(ONNX_MODEL), sess_options=options,
                                          providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        tokens = self.tokenizer.encode_batch(texts)
        arrays = {
            "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
            "token_type_ids": np.array([t.type_ids for t in tokens], dtype=np.int64),
        }
        inputs = {item.name: arrays[item.name] for item in self.model.get_inputs()}
        hidden = self.model.run(["last_hidden_state"], inputs)[0]
        mask = arrays["attention_mask"][:, :, None].astype(np.float32)
        return ((hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)).tolist()


@lru_cache(maxsize=1)
def load_embedder():
    return Embedder()


# =========================
# 2) JSONL 읽기 -> 라인 단위 chunk
# =========================
def read_lines(path: Path):
    """파일을 줄 단위로 읽는다 (utf-8-sig -> cp949 순으로 디코딩 시도)"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"지원하지 않는 파일 인코딩: {path.name}")


def to_metadata(record: dict, skip_key: str | None) -> dict:
    """ChromaDB metadata 는 str/int/float/bool 만 허용 -> 나머지는 변환 또는 제외"""
    meta = {}
    for k, v in record.items():
        if k == skip_key or v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            meta[k] = v
        else:                                   # list / dict -> JSON 문자열
            meta[k] = json.dumps(v, ensure_ascii=False)
    return meta


def extract_text(record, text_key: str | None) -> tuple[str, str | None]:
    """(본문, 본문으로 쓴 키) 반환"""
    if isinstance(record, dict):
        keys = (text_key,) if text_key else TEXT_KEYS
        for k in keys:
            v = record.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip(), k
        return json.dumps(record, ensure_ascii=False), None
    if isinstance(record, str):
        return record.strip(), None
    return json.dumps(record, ensure_ascii=False), None


def load_chunks(folder: Path, recursive: bool, text_key: str | None):
    """폴더의 모든 jsonl -> [(id, text, metadata), ...]"""
    pattern = "**/*.jsonl" if recursive else "*.jsonl"
    files = sorted(folder.glob(pattern))
    chunks, bad_lines, empty_lines = [], 0, 0
    used_keys = set()

    for fp in files:
        rel = str(fp.relative_to(folder)).replace("\\", "/")
        n_before = len(chunks)
        for lineno, line in enumerate(read_lines(fp), start=1):
            line = line.strip()
            if not line:
                empty_lines += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"  [경고] JSON 오류 건너뜀: {rel}:{lineno}")
                continue

            text, used = extract_text(record, text_key)
            if not text:
                empty_lines += 1
                continue
            used_keys.add(used)

            meta = to_metadata(record, used) if isinstance(record, dict) else {}
            if isinstance(record, dict) and isinstance(record.get("metadata"), dict):
                meta.pop("metadata", None)
                fields = to_metadata(record["metadata"], None)
                if "source_file" in fields:
                    fields["source_pdf"] = fields.pop("source_file")
                meta.update(fields)
            # 원본 레코드의 id 는 record_id 로 보존, Chroma id 는 '파일:줄번호' 로 전역 유일하게 부여
            if isinstance(record, dict) and "id" in record:
                meta["record_id"] = str(record["id"])
                meta.pop("id", None)
            meta["source_file"] = rel
            meta["line_no"] = lineno

            chunks.append((f"{rel}:{lineno:06d}", text, meta))
        print(f"  {rel}: {len(chunks) - n_before:,} chunks")

    return files, chunks, bad_lines, empty_lines, used_keys


# =========================
# 3) ChromaDB 생성
# =========================
def build(folder: str, db_path: str, collection_name: str, text_key: str | None,
          recursive: bool, append: bool, embedder=None):
    import chromadb
    from filelock import FileLock

    files, chunks, bad, _, _ = load_chunks(Path(folder), recursive, text_key)
    if not files or not chunks or bad:
        raise ValueError(f"색인할 데이터를 확인하세요 (파일 {len(files)}개, 항목 {len(chunks)}개, JSON 오류 {bad}줄).")

    # Include citation metadata, text and the encoder version when deciding whether to reuse an index.
    signature = json.dumps([MODEL_REVISION, ONNX_MODEL, MAX_LENGTH, chunks], ensure_ascii=False,
                           sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(signature).hexdigest()
    directory = Path(db_path).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(collection_name.encode()).hexdigest()[:16]
    marker = directory / f".index-{tag}.sha256"
    with FileLock(str(directory / f".index-{tag}.lock")):
        client = chromadb.PersistentClient(path=str(directory))
        collection = client.get_or_create_collection(
            name=collection_name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        if (not append and marker.exists() and marker.read_text() == digest
                and collection.count() == len(chunks)):
            return collection

        encoder = embedder or load_embedder()
        marker.unlink(missing_ok=True)
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i:i + EMBED_BATCH]
            ids, documents, metadata = zip(*batch)
            searchable = [f"{m.get('규정명', '')} {m.get('조제목', '')} {doc}".strip()
                          for doc, m in zip(documents, metadata)]
            collection.upsert(ids=list(ids), documents=list(documents), metadatas=list(metadata),
                              embeddings=encoder.embed(searchable))

        if not append:
            expected_ids = {chunk[0] for chunk in chunks}
            stored_ids = set(collection.get(include=[])["ids"])
            if expected_ids - stored_ids:
                raise RuntimeError("일부 조문이 ChromaDB에 저장되지 않았습니다.")
            obsolete = sorted(stored_ids - expected_ids)
            if obsolete:
                collection.delete(ids=obsolete)
            if collection.count() != len(expected_ids):
                raise RuntimeError("원본과 색인의 항목 수가 일치하지 않습니다.")
            pending = marker.with_suffix(".tmp")
            pending.write_text(digest, encoding="ascii")
            pending.replace(marker)
        print(f"{collection_name}: {collection.count()}개 항목 ({directory})")
        return collection


def main():
    ap = argparse.ArgumentParser(description="JSONL(라인 단위) -> ChromaDB 생성")
    ap.add_argument("--folder", required=True, help="JSONL 파일이 있는 폴더")
    ap.add_argument("--db", default=DEFAULT_DB, help=f"ChromaDB 경로 (기본: {DEFAULT_DB})")
    ap.add_argument("--collection", default=COLLECTION_NAME, help=f"컬렉션 이름 (기본: {COLLECTION_NAME})")
    ap.add_argument("--text-key", default=None, help="본문으로 사용할 JSON 키 (미지정 시 자동 탐색)")
    ap.add_argument("--no-recursive", action="store_true", help="하위 폴더는 읽지 않음")
    ap.add_argument("--append", action="store_true", help="기존 컬렉션을 지우지 않고 upsert")
    a = ap.parse_args()
    build(a.folder, a.db, a.collection, a.text_key, not a.no_recursive, a.append)


if __name__ == "__main__":
    main()
