from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Paths(BaseModel):
    data: Path = ROOT / "data"
    queries: Path = ROOT / "data/queries.jsonl"
    pools: Path = ROOT / "data/pools.jsonl"
    judgments: Path = ROOT / "data/judgments.jsonl"
    model_labels: Path = ROOT / "data/model_labels.jsonl"
    judging_log: Path = ROOT / "data/judging_log.jsonl"
    qrels: Path = ROOT / "data/qrels.txt"
    corpus_dir: Path = ROOT / "data/corpus"
    raw: Path = ROOT / "data/raw"
    runs: Path = ROOT / "runs"
    outputs: Path = ROOT / "outputs"


class CorpusConfig(BaseModel):
    target_size: int = 300_000
    pmids_per_term: int = 1_000
    baseline_release: str = "pubmed26"
    baseline_files: list[int] = list(range(400, 1335, 60))


class BM25Config(BaseModel):
    k1: float = 1.5
    b: float = 0.75
    depth: int = 100


class DenseConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    max_length: int = 256
    batch_size: int = 64
    depth: int = 100


class PoolConfig(BaseModel):
    depth: int = 15
    runs: list[str] = ["bm25_orig", "bm25_neg", "counterclaim", "dense"]


class LLMConfig(BaseModel):
    provider: Literal["cloudflare", "openrouter"] = "cloudflare"
    model: str = "@cf/openai/gpt-oss-120b"
    temperature: float | None = None
    reasoning_effort: str | None = "low"
    max_workers: int = 4


class ClefConfig(BaseModel):
    model: str = "@cf/cloudflare/clef-flash"
    max_workers: int = 2


class ClassifierConfig(BaseModel):
    base_model: str = "cross-encoder/nli-deberta-v3-base"
    max_length: int = 384
    batch_size: int = 32


class Config(BaseModel):
    paths: Paths = Paths()
    corpus: CorpusConfig = CorpusConfig()
    bm25: BM25Config = BM25Config()
    dense: DenseConfig = DenseConfig()
    pool: PoolConfig = PoolConfig()
    llm: LLMConfig = LLMConfig()
    clef: ClefConfig = ClefConfig()
    classifier: ClassifierConfig = ClassifierConfig()
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    seed: int = 0


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    openrouter_api_key: str | None = None
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    cloudflare_gateway_id: str = "default"
    ncbi_api_key: str | None = None


CFG = Config()
SECRETS = Secrets()


def resolve_device(device: str | None = None) -> str:
    device = device or CFG.device
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
