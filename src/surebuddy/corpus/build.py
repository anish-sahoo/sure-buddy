"""Build the PubMed corpus: per-query topic pulls plus random baseline distractors."""

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ..config import CorpusConfig
from ..schema import Doc, Query, dump_json
from .pubmed import EUtils, download_baseline, iter_baseline, keep

# Words that carry no topic signal in a PubMed search. Negators are dropped too:
# PubMed ignores lowercase "not", so they'd only add noise to an OR query.
_SEARCH_STOP = set(
    """a an the and or but of in on at to for from by with as is are was were be been being
    it its this that these those you your we our they their he she his her who whom which what
    do does did doing make makes made making get gets got gives give just lot lots really very
    more most less can could would should will may might than then there here into about up out
    no not nor never without none people person someone like good bad relevant documents papers
    paper find finds found show shows such other others only also either both same has have had""".split()
)


def search_term(text: str) -> str:
    """OR together the content words, so Best Match ranks docs that hit more of them."""
    words = re.findall(r"[a-z][a-z-]+", text.lower().replace("'s", ""))
    content = dict.fromkeys(w for w in words if w not in _SEARCH_STOP and len(w) > 2)
    return " OR ".join(content)


def query_terms(q: Query) -> list[str]:
    """PubMed searches for one query: the hand-written string, plus OR (broad) and AND (precise)
    forms of the thesis and its negation. Each catches papers the others miss."""
    terms = [q.search]
    for text in (q.thesis, q.negated):
        broad = search_term(text)
        terms += [broad, broad.replace(" OR ", " AND ")]
    return list(dict.fromkeys(t for t in terms if t))


def build_corpus(
    queries: list[Query],
    cfg: CorpusConfig,
    out_dir: Path,
    raw_dir: Path,
    eutils: EUtils,
) -> pd.DataFrame:
    docs: dict[str, Doc] = {}

    # 1. Topic pulls: top hits for each query's thesis, negation and narrative.
    terms = [t for q in queries for t in query_terms(q)]
    pmids: dict[str, None] = {}
    for term in tqdm(terms, desc="esearch"):
        pmids.update(dict.fromkeys(eutils.esearch(term, cfg.pmids_per_term)))
    for rec in tqdm(eutils.efetch(list(pmids)), total=len(pmids), desc="efetch"):
        if keep(rec):
            docs[rec["doc_id"]] = Doc(**rec, source="topic")
    n_topic = len(docs)

    # 2. Distractors: stream baseline files until the corpus reaches target_size.
    used: list[int] = []
    bar = tqdm(total=max(cfg.target_size - n_topic, 0), desc="distractors")
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(download_baseline, num, cfg.baseline_release, raw_dir / "baseline")
            for num in cfg.baseline_files
        ]
        for num, fut in zip(cfg.baseline_files, futures, strict=True):
            if len(docs) >= cfg.target_size:
                fut.cancel()
                continue
            used.append(num)
            for rec in iter_baseline(fut.result()):
                if len(docs) >= cfg.target_size:
                    break
                if keep(rec) and rec["doc_id"] not in docs:
                    docs[rec["doc_id"]] = Doc(**rec, source="distractor")
                    bar.update()
    bar.close()

    df = pd.DataFrame([d.model_dump() for d in docs.values()])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "corpus.parquet", compression="zstd", index=False)
    dump_json(
        out_dir / "build_meta.json",
        {
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "queries_sha256": hashlib.sha256(
                "".join(q.model_dump_json() for q in queries).encode()
            ).hexdigest(),
            "qids": [q.qid for q in queries],
            "search_terms": terms,
            "config": cfg.model_dump(),
            "baseline_files_used": used,
            "n_topic": n_topic,
            "n_distractor": len(docs) - n_topic,
            "n_total": len(docs),
        },
    )
    return df


def load_corpus(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns).set_index("doc_id")
