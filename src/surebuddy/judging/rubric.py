GRADES: dict[int, tuple[str, str]] = {
    3: (
        "Direct contradiction",
        "The paper's central finding or argument directly refutes the thesis.",
    ),
    2: (
        "Substantial contradiction",
        "The paper contradicts a major part of the thesis or most of its argument.",
    ),
    1: (
        "Partial or mixed",
        "The paper reports mixed results or contradicts only a minor part of the thesis.",
    ),
    0: (
        "Not contradictory",
        "The paper supports the thesis, is neutral, or is about something else.",
    ),
}

STANCES: dict[str, str] = {
    "C": "Contradicts the thesis",
    "N": "Neutral, or same topic without taking a side",
    "S": "Supports the thesis",
}

REL_THRESHOLD = 2


def guide_text() -> str:
    lines = ["Grade each paper by how strongly it contradicts the thesis:"]
    lines += [f"  {g} - {name}: {desc}" for g, (name, desc) in GRADES.items()]
    lines.append("Stance tag:")
    lines += [f"  {tag} - {desc}" for tag, desc in STANCES.items()]
    lines.append("A supporting (S) or neutral (N) paper is always grade 0.")
    return "\n".join(lines)


def clef_questions() -> dict:
    return {
        "grade": {
            "type": "score",
            "instructions": "How strongly does the paper contradict the thesis?",
            "criteria": [f"{name}: {desc}" for _, (name, desc) in sorted(GRADES.items())],
        },
        "stance": {
            "type": "choice",
            "instructions": "What stance does the paper take toward the thesis?",
            "criteria": dict(STANCES),
        },
    }


def clef_state(thesis: str, title: str, abstract: str) -> str:
    return f"THESIS: {thesis}\n\nPAPER TITLE: {title}\n\nPAPER ABSTRACT: {abstract}"
