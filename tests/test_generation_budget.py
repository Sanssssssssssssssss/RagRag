from types import SimpleNamespace

import pytest
from openai import LengthFinishReasonError

from ragrag.generation import run_chat_budgeted


class FakeChat:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        error = self.errors.pop(0)
        if error:
            raise error
        return {"replies": ["complete"]}


def exhausted():
    return LengthFinishReasonError(completion=SimpleNamespace(usage=None))


def test_exhausted_output_retries_same_evidence_once(monkeypatch):
    ledger = []
    monkeypatch.setattr("ragrag.generation.record_usage", ledger.append)
    generator = FakeChat([exhausted(), None])
    messages = ["unchanged evidence"]
    result, attempts = run_chat_budgeted(generator, messages, model="test", max_tokens=4096)
    assert result["replies"] == ["complete"]
    assert [call["generation_kwargs"]["max_tokens"] for call in generator.calls] == [4096, 8192]
    assert all(call["messages"] is messages for call in generator.calls)
    assert len(attempts) == 2 and len(ledger) == 1


def test_retries_are_bounded_and_unrelated_errors_are_not_retried(monkeypatch):
    monkeypatch.setattr("ragrag.generation.record_usage", lambda row: None)
    generator = FakeChat([exhausted(), exhausted(), None])
    with pytest.raises(LengthFinishReasonError):
        run_chat_budgeted(generator, [], model="test", max_tokens=10000)
    assert [call["generation_kwargs"]["max_tokens"] for call in generator.calls] == [10000, 16384]
    forbidden = FakeChat([PermissionError("invalid credentials"), None])
    with pytest.raises(PermissionError):
        run_chat_budgeted(forbidden, [], model="test", max_tokens=4096)
    assert len(forbidden.calls) == 1
