from ..clients.clef import ClefClient
from ..schema import Judgment, PoolEntry, Query
from .model import ModelJudge, ModelLabel
from .rubric import clef_questions, clef_state


class ClefJudge(ModelJudge):
    annotator = "clef"

    def __init__(self, client: ClefClient | None = None):
        self.client = client or ClefClient()
        self.run_config = {"clef": self.client.cfg.model_dump()}
        self.questions = clef_questions()

    def label(self, query: Query, doc: PoolEntry) -> ModelLabel:
        result = self.client.ask(clef_state(query.thesis, doc.title, doc.abstract), self.questions)
        grade, stance = result.data["answers"]["grade"], result.data["answers"]["stance"]
        top_grade = int(max(grade["probabilities"], key=grade["probabilities"].get))
        judgment = Judgment(
            qid=query.qid,
            doc_id=doc.doc_id,
            grade=top_grade if stance["choice"] == "C" else 0,
            stance=stance["choice"],
            annotator=self.annotator,
        )
        score = float(grade["score"])
        details = {"expected_grade": score, "latency_ms": result.latency_ms, "tokens_in": result.tokens_in}
        details.update({f"p_grade_{g}": p for g, p in grade["probabilities"].items()})
        details.update({f"p_stance_{s}": p for s, p in stance["probabilities"].items()})
        return ModelLabel(judgment, score, details)
