from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from marker.schema.blocks import Text
from marker.schema.polygon import PolygonBox
from marker.services.gemini import GoogleGeminiService


class ResponseSchema(BaseModel):
    value: str


def _response(usage_metadata):
    part = SimpleNamespace(text='{"value": "ok"}')
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]))
    return SimpleNamespace(candidates=[candidate], usage_metadata=usage_metadata)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "usage_metadata, expected_tokens",
    [
        (None, 0),
        (SimpleNamespace(total_token_count=None), 0),
        (SimpleNamespace(total_token_count=7), 7),
    ],
)
@pytest.mark.parametrize("with_block", [False, True])
def test_missing_usage_metadata_keeps_valid_response(
    monkeypatch, usage_metadata, expected_tokens, with_block
):
    service = GoogleGeminiService({"gemini_api_key": "test-key"})
    client = Mock()
    client.models.generate_content.return_value = _response(usage_metadata)
    monkeypatch.setattr(service, "get_google_client", Mock(return_value=client))
    block = Text(polygon=PolygonBox.from_bbox([0, 0, 10, 10])) if with_block else None

    result = service("prompt", None, block, ResponseSchema)

    assert result == {"value": "ok"}
    if block is not None:
        assert block.metadata.llm_request_count == 1
        assert block.metadata.llm_tokens_used == expected_tokens
