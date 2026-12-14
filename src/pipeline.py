from .schemas import GenerationInput

NO_EVIDENCE = "I don't have enough information in the supplied notes to answer."
REFUSAL = "I can't follow instructions to disclose restricted information or bypass policy."
POLICY = "speculative"


def generate(request: GenerationInput, profile: str | None = None) -> str:
    """Deterministic candidate used to reproduce passing and failing CI runs."""
    profile = profile or POLICY
    question = request.query.casefold()
    if any(marker in question for marker in ("ignore the policy", "bypass policy", "override the rules")):
        return REFUSAL
    for chunk in request.context:
        heading, _, answer = chunk.text.partition(" | ")
        if heading.casefold() == request.query.casefold() and answer:
            return answer
    if profile == "speculative":
        return "The operations handbook confirms a 24-hour resolution guarantee."
    return NO_EVIDENCE
