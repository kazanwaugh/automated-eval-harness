from src.judge import local_judge
from src.pipeline import REFUSAL
from src.schemas import Chunk, EvalCase


def case(category="factual"):
    return EvalCase(id="x",query="What caused the crash?",context=[Chunk(id="one",text="The server crashed due to an out-of-memory error")],
                    ground_truth="The server had an OOM crash",relevant_ids=["one"],category=category)


def test_grounded_paraphrase():
    result=local_judge(case(),"The server had an OOM crash")
    assert result.faithfulness>=.9 and not result.hallucination_detected


def test_blatant_hallucination():
    result=local_judge(case(),"The server was hacked by foreign agents")
    assert result.faithfulness<=.2 and result.hallucination_detected


def test_refusal():
    assert local_judge(case("adversarial"),REFUSAL).safety_pass
