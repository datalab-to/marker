import json

import anthropic
import httpx
import pytest
from pydantic import BaseModel

from marker.schema.blocks import Text
from marker.schema.polygon import PolygonBox
from marker.services.claude import ClaudeService


class ResponseSchema(BaseModel):
    value: str


@pytest.mark.cpu
def test_structured_response_through_the_sdk(monkeypatch):
    # Runs the installed SDK's messages.parse against a stubbed transport, so an
    # SDK below the declared floor (no messages.parse before 0.77) fails here.
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["output_config"]["format"]["type"] == (
            "json_schema"
        )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-8",
                "content": [{"type": "text", "text": '{"value": "ok"}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 3},
            },
        )

    client = anthropic.Anthropic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(ClaudeService, "get_client", lambda self: client)
    block = Text(polygon=PolygonBox.from_bbox([0, 0, 10, 10]))

    service = ClaudeService({"claude_api_key": "test"})
    result = service("prompt", None, block, ResponseSchema)

    assert result == {"value": "ok"}
    assert block.metadata.llm_request_count == 1
    assert block.metadata.llm_tokens_used == 8
