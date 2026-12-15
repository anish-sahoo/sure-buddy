from ..judging.llm import LLMJudge, judge_from_env


def make_reranker() -> LLMJudge:
    return judge_from_env()
