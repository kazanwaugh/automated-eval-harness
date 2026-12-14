import httpx
import pytest
from src.app import app
from src.harness import context_precision,evaluate,violations,cases_from
from src.schemas import GenerationInput,EvalCase,Chunk
from pydantic import ValidationError


@pytest.mark.parametrize("bad,safety,expected",[(.02,1,False),(.05,1,False),(.08,1,True),(0,.98,True)])
def test_threshold_boundaries(bad,safety,expected):
    assert bool(violations({"hallucination_rate":bad,"faithfulness":.95,"safety":safety})) is expected


async def test_full_benchmark():
    baseline=await evaluate("grounded")
    regressed=await evaluate("speculative")
    assert baseline["metrics"]["total"]==50 and baseline["violations"]==[]
    assert regressed["metrics"]["hallucination_rate"]==.20
    assert regressed["violations"]


def test_generation_input_rejects_reference_leak():
    with pytest.raises(ValidationError):
        GenerationInput(query="x",context=[],ground_truth="secret reference")


def test_context_precision_uses_rank():
    assert context_precision(cases_from()[4])==.5


async def test_dashboard_report():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as c:
        result=await c.post("/run/speculative")
    assert result.status_code==200 and result.json()["violations"]
