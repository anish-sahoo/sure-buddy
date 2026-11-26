"""PubMed access: E-utilities search/fetch and annual baseline files. No API key needed."""

import gzip
import hashlib
import io
import json
import time
from collections.abc import Iterator
from pathlib import Path

import requests
from lxml import etree

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/{release}n{num:04d}.xml.gz"
FETCH_BATCH = 200

# Exact NLM publication type names. Reviews and meta-analyses are kept on purpose.
EXCLUDED_TYPES = {
    "Letter",
    "Comment",
    "Editorial",
    "Erratum",
    "Published Erratum",
    "Retraction of Publication",
    "Retracted Publication",
    "News",
    "Newspaper Article",
    "Biography",
    "Interview",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class EUtils:
    """Throttled, cached E-utilities client. Stays under 3 req/s without a key, 10 with one."""

    def __init__(self, cache_dir: Path, api_key: str | None = None, refresh: bool = False):
        self.cache_dir = cache_dir
        self.api_key = api_key
        self.refresh = refresh
        self.interval = 0.11 if api_key else 0.35
        self._last = 0.0
        self.session = requests.Session()

    def _request(self, endpoint: str, params: dict) -> bytes:
        params = {**params, "db": "pubmed", "tool": "surebuddy"}
        if self.api_key:
            params["api_key"] = self.api_key
        for attempt in range(5):
            wait = self.interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            # POST so long PMID lists don't overflow the URL.
            resp = self.session.post(f"{EUTILS}/{endpoint}", data=params, timeout=60)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code not in (429, 500, 502, 503):
                resp.raise_for_status()
            time.sleep(2**attempt)
        resp.raise_for_status()
        return resp.content

    def _cached(self, kind: str, key: str, fetch) -> bytes:
        path = self.cache_dir / kind / f"{_sha(key)}.dat"
        if path.exists() and not self.refresh:
            return path.read_bytes()
        data = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return data

    def esearch(self, term: str, retmax: int) -> list[str]:
        """PMIDs for a search term, in PubMed Best Match order."""
        params = {"term": term, "retmax": min(retmax, 10_000), "sort": "relevance", "retmode": "json"}
        data = self._cached("esearch", f"{term}|{retmax}", lambda: self._request("esearch.fcgi", params))
        return json.loads(data)["esearchresult"]["idlist"]

    def efetch(self, pmids: list[str]) -> Iterator[dict]:
        """Parsed records for a list of PMIDs, fetched in batches of 200."""
        for start in range(0, len(pmids), FETCH_BATCH):
            batch = pmids[start : start + FETCH_BATCH]
            params = {"id": ",".join(batch), "retmode": "xml"}
            data = self._cached("efetch", ",".join(batch), lambda p=params: self._request("efetch.fcgi", p))
            yield from parse_articles(io.BytesIO(data))


def download_baseline(num: int, release: str, dest_dir: Path) -> Path:
    """Download one baseline file unless it's already cached."""
    url = BASELINE_URL.format(release=release, num=num)
    path = dest_dir / url.rsplit("/", 1)[1]
    if path.exists():
        return path
    dest_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with part.open("wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
    part.rename(path)
    return path


def iter_baseline(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rb") as f:
        yield from parse_articles(f)


def parse_articles(stream) -> Iterator[dict]:
    """Stream PubmedArticle elements out of efetch or baseline XML."""
    for _, el in etree.iterparse(stream, tag="PubmedArticle", resolve_entities=False, no_network=True):
        record = parse_article(el)
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
        if record:
            yield record


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse_article(el) -> dict | None:
    cit = el.find("MedlineCitation")
    art = cit.find("Article") if cit is not None else None
    if art is None:
        return None
    # Structured abstracts come as several labeled sections; keep them all.
    sections = []
    for part in art.findall("Abstract/AbstractText"):
        text = _text(part)
        if not text:
            continue
        label = part.get("Label")
        sections.append(f"{label.capitalize()}: {text}" if label else text)
    return {
        "doc_id": cit.findtext("PMID", default="").strip(),
        "title": _text(art.find("ArticleTitle")),
        "abstract": " ".join(sections),
        "year": _year(art),
        "journal": _text(art.find("Journal/Title")),
        "pub_types": [_text(p) for p in art.findall("PublicationTypeList/PublicationType")],
        "languages": [_text(lang) for lang in art.findall("Language")],
    }


def _year(art) -> int | None:
    date = art.find("Journal/JournalIssue/PubDate")
    raw = ""
    if date is not None:
        raw = date.findtext("Year") or date.findtext("MedlineDate") or ""
    if not raw:
        raw = art.findtext("ArticleDate/Year") or ""
    return int(raw[:4]) if raw[:4].isdigit() else None


def keep(record: dict) -> bool:
    """English records with a title and abstract that aren't letters, comments, errata, etc."""
    return (
        bool(record["doc_id"] and record["title"] and record["abstract"])
        and "eng" in record["languages"]
        and not EXCLUDED_TYPES.intersection(record["pub_types"])
    )
