"""Label agreement between any two label sources (two humans, human vs LLM, human vs Clef)."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from ..schema import Judgment

GRADE_LABELS = [0, 1, 2, 3]
STANCE_LABELS = ["C", "N", "S"]


def agreement(a: list[Judgment], b: list[Judgment]) -> dict:
    """Compare two label sets on the (qid, doc_id) pairs they share.

    Grade is ordinal, so it uses quadratic-weighted kappa. Stance is nominal, so plain kappa.
    """
    b_by_pair = {(j.qid, j.doc_id): j for j in b}
    pairs = [(j, b_by_pair[(j.qid, j.doc_id)]) for j in a if (j.qid, j.doc_id) in b_by_pair]
    if not pairs:
        return {"n": 0}
    ga, gb = [x.grade for x, _ in pairs], [y.grade for _, y in pairs]
    sa, sb = [x.stance for x, _ in pairs], [y.stance for _, y in pairs]
    return {
        "n": len(pairs),
        "grade_qwk": float(cohen_kappa_score(ga, gb, labels=GRADE_LABELS, weights="quadratic")),
        "grade_exact": float(np.mean(np.array(ga) == np.array(gb))),
        "stance_kappa": float(cohen_kappa_score(sa, sb, labels=STANCE_LABELS)),
        "stance_exact": float(np.mean(np.array(sa) == np.array(sb))),
        "grade_confusion": confusion_matrix(ga, gb, labels=GRADE_LABELS).tolist(),
        "stance_confusion": confusion_matrix(sa, sb, labels=STANCE_LABELS).tolist(),
    }


def by_annotator(judgments: list[Judgment]) -> dict[str, list[Judgment]]:
    groups: dict[str, list[Judgment]] = defaultdict(list)
    for j in judgments:
        groups[j.annotator].append(j)
    return dict(groups)


def pairwise(judgments: list[Judgment]) -> dict[tuple[str, str], dict]:
    """Agreement for every pair of annotators that share at least one judged pair."""
    groups = by_annotator(judgments)
    names = sorted(groups)
    report = {}
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            result = agreement(groups[x], groups[y])
            if result["n"]:
                report[(x, y)] = result
    return report
