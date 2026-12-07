"""No-op reward for OPSDM memory training (no MCQ supervision on chunks)."""


def compute_score(solution_str: str, ground_truth=None, **kwargs) -> dict:
    del solution_str, ground_truth, kwargs
    return {"score": 0.0, "acc": 0.0, "pred": ""}
