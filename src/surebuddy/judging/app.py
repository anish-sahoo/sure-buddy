"""A local web page for judging the pool, one document at a time.

Every save goes straight to data/judgments.jsonl and regenerates data/qrels.txt, the same
files `annotation.py import` writes. Documents are shuffled per query and shown without the
run or rank that found them, as in the exported sheets.
"""

import json
import os
import random
import threading
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import ValidationError

from ..schema import Judgment, PoolEntry, Query, read_jsonl, write_jsonl, write_qrels
from .annotation import merge, select_qrels
from .rubric import GRADES, STANCES

PAGE = Path(__file__).with_name("judge.html")


def consistent(grade: int, stance: str) -> bool:
    """The rubric rule: supporting and neutral papers are grade 0, contradicting ones 1-3."""
    return (stance == "C") == (grade > 0)


class JudgingStore:
    """Judgments on disk, shared by the request threads."""

    def __init__(
        self,
        annotator: str,
        queries: list[Query],
        pools: dict[str, list[PoolEntry]],
        judgments_path: Path,
        qrels_path: Path,
        seed: int,
    ):
        self.annotator = annotator
        self.queries = queries
        self.pools = pools
        self.judgments_path = judgments_path
        self.qrels_path = qrels_path
        self.seed = seed
        self.lock = threading.Lock()

    def state(self) -> dict:
        """Everything the page needs: rubric, queries with shuffled docs, and this annotator's labels."""
        mine = {
            (j.qid, j.doc_id): {"grade": j.grade, "stance": j.stance, "rationale": j.rationale}
            for j in read_jsonl(self.judgments_path, Judgment)
            if j.annotator == self.annotator
        }
        queries = []
        for q in self.queries:
            docs = list(self.pools.get(q.qid, []))
            random.Random(self.seed + zlib.crc32(q.qid.encode())).shuffle(docs)
            queries.append(
                {
                    "qid": q.qid,
                    "thesis": q.thesis,
                    "narrative": q.narrative,
                    "split": q.split,
                    "owner": q.owner,
                    "docs": [
                        {
                            "doc_id": d.doc_id,
                            "title": d.title,
                            "abstract": d.abstract,
                            "judgment": mine.get((q.qid, d.doc_id)),
                        }
                        for d in docs
                    ],
                }
            )
        return {
            "annotator": self.annotator,
            "grades": {g: {"name": name, "desc": desc} for g, (name, desc) in GRADES.items()},
            "stances": STANCES,
            "queries": queries,
        }

    def save(self, qid: str, doc_id: str, judgment: dict | None) -> None:
        """Set (or, with judgment=None, remove) this annotator's label for one pooled doc."""
        if doc_id not in {d.doc_id for d in self.pools.get(qid, [])}:
            raise ValueError(f"{doc_id} is not in the pool for {qid}")
        with self.lock:
            judgments = read_jsonl(self.judgments_path, Judgment)
            if judgment is None:
                judgments = [
                    j for j in judgments if (j.qid, j.doc_id, j.annotator) != (qid, doc_id, self.annotator)
                ]
            else:
                new = Judgment(qid=qid, doc_id=doc_id, annotator=self.annotator, **judgment)
                if not consistent(new.grade, new.stance):
                    raise ValueError("grade 1-3 needs stance C, and stance S or N needs grade 0")
                judgments = merge(judgments, [new])
            _replace(self.judgments_path, lambda p: write_jsonl(p, judgments))
            qrels, _ = select_qrels(self.queries, judgments)
            _replace(self.qrels_path, lambda p: write_qrels(p, qrels))


def _replace(path: Path, write) -> None:
    """Write to a temp file and rename it over `path`, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def make_handler(store: JudgingStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._json(HTTPStatus.OK, store.state())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/judgment":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                store.save(body["qid"], body["doc_id"], body.get("judgment"))
            except (KeyError, TypeError, ValueError, ValidationError) as e:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            self._json(HTTPStatus.OK, {"ok": True})

        def _json(self, status: HTTPStatus, obj: object) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

    return Handler


def serve(store: JudgingStore, port: int) -> None:
    """Serve on localhost only until Ctrl-C."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store))
    print(f"judging as {store.annotator}: open http://127.0.0.1:{port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
