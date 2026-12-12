"""C2 — UsageRecorder and measured token reporting."""
import pytest
from gapi.llm import LLMReply, TokenUsage, UsageRecorder
from gapi.pricing import SAIL_RESEARCH
from evals.metrics import cost_per_1000

pytestmark = pytest.mark.synthetic


class FakeClient:
    """Returns canned usage for every call."""
    def __init__(self, usage):
        self.usage = usage
        self.call_count = 0

    def complete(self, prompt):
        self.call_count += 1
        return LLMReply(text="1|-", model="fake", provider="fake", usage=self.usage)


def test_usage_recorder_sums_across_calls():
    usage = TokenUsage(prompt_tokens=100, completion_tokens=20,
                       reasoning_tokens=0, cached_prompt_tokens=30, total_tokens=120)
    rec = UsageRecorder(FakeClient(usage))
    rec.complete("a")
    rec.complete("b")
    rec.complete("c")
    assert rec.calls == 3
    assert rec.prompt_tokens == 300
    assert rec.completion_tokens == 60
    assert rec.cached_tokens == 90
    assert rec.reasoning_tokens == 0


def test_usage_recorder_zero_usage():
    usage = TokenUsage(prompt_tokens=0, completion_tokens=0,
                       reasoning_tokens=0, cached_prompt_tokens=0, total_tokens=0)
    rec = UsageRecorder(FakeClient(usage))
    rec.complete("a")
    assert rec.calls == 1
    assert rec.prompt_tokens == 0
    assert rec.completion_tokens == 0


def test_measured_cost_per_1000():
    """A fake client returning known usage gives the exact expected cost per 1,000."""
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=100,
                       reasoning_tokens=0, cached_prompt_tokens=500, total_tokens=1100)
    rec = UsageRecorder(FakeClient(usage))
    # Simulate 10 answers graded in one batch
    for _ in range(10):
        rec.complete("answer")
    out = cost_per_1000(
        prompt_tokens=rec.prompt_tokens,
        completion_tokens=rec.completion_tokens,
        cached_tokens=rec.cached_tokens,
        n=10,
        pricing=SAIL_RESEARCH,
    )
    # fresh = 10000 - 5000 = 5000
    # cost = 5000*0.02e-6 + 5000*0.001e-6 + 1000*0.20e-6
    #      = 0.0001 + 0.000005 + 0.0002 = 0.000305
    # per 1000: 0.000305 / 10 * 1000 = 0.0305
    expected = (5000 * 0.02e-6) + (5000 * 0.001e-6) + (1000 * 0.20e-6)
    assert out["cost_per_1000"] == pytest.approx(expected / 10 * 1000)
    assert out["prompt_tokens_per_1000"] == 1000000
    assert out["completion_tokens_per_1000"] == 100000