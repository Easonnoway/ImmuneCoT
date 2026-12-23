"""MATH-500 accuracy with math-verify."""

if __package__:
    from .common import percent, run_judge
else:
    from common import percent, run_judge


def correct(response, gold):
    from math_verify import parse, verify

    if not response.strip():
        return False
    try:
        return bool(verify(parse(f"${gold}$"), parse(response)))
    except (ValueError, TypeError, ArithmeticError, TimeoutError):
        # An answer the verifier cannot parse still counts towards the total.
        return False


def score(rows):
    """Compare each response with the reference answer and report full-set accuracy."""
    for row in rows:
        row["math_correct"] = correct(row["response"], row["answer"])
    n_ok = sum(row["math_correct"] for row in rows)
    return {"n": len(rows), "correct": n_ok, "accuracy_pct": percent(n_ok, len(rows))}


if __name__ == "__main__":
    run_judge(score)
