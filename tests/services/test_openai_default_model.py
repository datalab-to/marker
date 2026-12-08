from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from marker.services.openai import OpenAIService


class Answer(BaseModel):
    text: str


@pytest.mark.cpu
def test_openai_default_model_is_sent_to_api():
    service = OpenAIService({"openai_api_key": "test"})
    client = MagicMock()
    response = client.chat.completions.parse.return_value
    response.choices[0].message.content = '{"text": "ok"}'
    response.usage.total_tokens = 1
    service.get_client = lambda: client

    assert service("prompt", None, None, Answer) == {"text": "ok"}
    assert client.chat.completions.parse.call_args.kwargs["model"] == "gpt-6.1-terra"
