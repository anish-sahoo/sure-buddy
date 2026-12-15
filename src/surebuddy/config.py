"""Project settings.

Edit the defaults below to change behaviour. Secrets (API keys) come from `.env`
and live in `SECRETS`, kept apart from `CFG` so they never end up in output folders.
"""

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
    model_labels: Path = ROOT / "data/model_labels.jsonl"  # Clef / LLM labels, never used as qrels
    review_suggestions: Path = ROOT / "data/review_suggestions.jsonl"  # model proposals awaiting a human
    review_log: Path = ROOT / "data/review_log.jsonl"  # accept/edit/skip decisions and human seconds
    judging_log: Path = ROOT / "data/judging_log.jsonl"  # human seconds per label from scripts/judge.py
    qrels: Path = ROOT / "data/qrels.txt"
    corpus_dir: Path = ROOT / "data/corpus"
    raw: Path = ROOT / "data/raw"
    runs: Path = ROOT / "runs"
    outputs: Path = ROOT / "outputs"

    @property
    def corpus(self) -> Path:
        return self.corpus_dir / "corpus.parquet"

    @property
    def bm25_index(self) -> Path:
        return self.corpus_dir / "bm25"


class CorpusConfig(BaseModel):
    target_size: int = 300_000
    pmids_per_term: int = 1_000  # top PubMed hits kept per search term
    baseline_release: str = "pubmed26"
    # Baseline files used for random distractors, read in order until target_size is hit.
    baseline_files: list[int] = list(range(400, 1335, 60))


class BM25Config(BaseModel):
    k1: float = 1.5
    b: float = 0.75
    depth: int = 100  # docs kept per query in each first-stage run


class DenseConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    # bge v1.5 models expect this instruction on queries (not on documents).
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    max_length: int = 256  # tokens per title + abstract; longer abstracts are truncated
    batch_size: int = 64
    depth: int = 100  # docs kept per query, same as BM25


class PoolConfig(BaseModel):
    depth: int = 15  # top-k taken from each run
    runs: list[str] = ["bm25_orig", "bm25_neg", "counterclaim", "dense"]


class LLMConfig(BaseModel):
    provider: Literal["cloudflare", "openrouter"] = "cloudflare"
    model: str = "@cf/openai/gpt-oss-120b"  # Cloudflare ids look like "@cf/..."; OpenRouter ids don't
    temperature: float | None = None  # set None for reasoning models, which reject it
    reasoning_effort: str | None = "low"  # "low" / "medium" / "high" for reasoning models
    max_workers: int = 4  # more than this hits Workers AI rate limits


class ClefConfig(BaseModel):
    model: str = "@cf/cloudflare/clef-flash"
    max_workers: int = 2  # more than this hits Workers AI rate limits


class ClassifierConfig(BaseModel):
    base_model: str = "cross-encoder/nli-deberta-v3-base"
    max_length: int = 384  # tokens per (abstract, thesis) pair; only the abstract is truncated
    batch_size: int = 32  # inference batch size when reranking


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
    """Turn "auto" into cuda, mps or cpu. Needs torch, so it's imported lazily."""
    device = device or CFG.device
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
