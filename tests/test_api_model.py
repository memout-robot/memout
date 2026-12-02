"""The secret must come from the environment and never from config.

Run:  .venv/bin/python tests/test_api_model.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.core.model import APIModel, build_model  # noqa: E402

ENV = "ROBOMEM_TEST_KEY"


def make(**kw):
    return build_model("api", base_url="https://example.invalid/v1",
                       model="gpt-6", key_env=ENV, **kw)


def test_missing_key_names_the_variable_and_where_to_put_it():
    os.environ.pop(ENV, None)
    try:
        make().generate([{"role": "user", "content": "hi"}])
    except RuntimeError as e:
        assert ENV in str(e) and "~/.config/robomem/env" in str(e)
        return
    raise AssertionError("expected a RuntimeError naming the variable")


def test_config_holds_the_variable_name_not_the_secret():
    """Whatever a run snapshots must not contain the key."""
    os.environ[ENV] = "sk-should-never-be-serialised"
    try:
        model = make()
        snapshot = json.dumps({"backend": "api", "base_url": model.base_url,
                               "model": model.name, "key_env": model.key_env})
        assert ENV in snapshot
        assert "sk-should-never-be-serialised" not in snapshot
    finally:
        os.environ.pop(ENV, None)


def test_key_is_not_held_on_the_instance_before_a_call():
    os.environ[ENV] = "sk-secret"
    try:
        model = make()
        assert "sk-secret" not in repr(vars(model))
    finally:
        os.environ.pop(ENV, None)


def test_api_model_reuses_the_openai_compatible_wire_format():
    """Only credentials differ from the vLLM path, so the request shape is shared."""
    from robomem.core.model import VLLMModel
    assert issubclass(APIModel, VLLMModel)


def test_reasoning_models_get_max_completion_tokens():
    """gpt-6-astra answers HTTP 400 to a request carrying max_tokens."""
    assert make()._tokens_field() == "max_completion_tokens"
    chat = build_model("api", base_url="x", model="gpt-4o", key_env=ENV)
    assert chat._tokens_field() == "max_tokens"


def test_tokens_field_can_be_pinned_by_config():
    m = build_model("api", base_url="x", model="gpt-6-astra", key_env=ENV,
                    max_tokens_param="max_tokens")
    assert m._tokens_field() == "max_tokens"


def test_reasoning_request_is_opt_in_and_preserved_verbatim():
    messages = [{"role": "user", "content": "think"}]
    plain = make()._request_body(messages)
    assert "reasoning" not in plain

    reasoning = {"enabled": True}
    enabled = make(reasoning=reasoning)._request_body(messages)
    assert enabled["reasoning"] == reasoning


def test_openrouter_reasoning_details_are_preserved_in_model_response():
    details = [{"type": "reasoning.text", "text": "private chain"}]
    payload = {
        "choices": [{"message": {
            "content": "answer",
            "reasoning": "short explanation",
            "reasoning_details": details,
            "tool_calls": [],
        }}],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "cost": 0.0123,
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    }
    response = make()._response_from_payload(payload, latency_s=1.25)
    assert response.reasoning == "short explanation"
    assert response.reasoning_details == details
    assert response.reasoning_tokens == 3


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"api_model: {len(fns)} tests passed")
