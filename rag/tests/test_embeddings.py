import io
import json

import pytest

from rag.src.embeddings import LocalEmbeddings


@pytest.mark.parametrize("invalid", [[], [0.0] * 1024, [float("nan")] * 1024])
def test_reject_invalid_embedding(monkeypatch, invalid):
    client = LocalEmbeddings()
    response = {"data": [{"index": 0, "embedding": invalid}]}
    monkeypatch.setattr(
        client.opener, "open", lambda request, timeout: io.BytesIO(json.dumps(response).encode())
    )

    with pytest.raises(ValueError, match="некорректный эмбеддинг"):
        client.embed(["заметка"])


def test_return_vectors_in_input_order(monkeypatch):
    client = LocalEmbeddings(port=18082)
    first = [3.0, 0.0] + [0.0] * 1022
    second = [0.0, 4.0] + [0.0] * 1022

    def open_response(request, timeout):
        assert request.full_url == "http://127.0.0.1:18082/v1/embeddings"
        assert json.loads(request.data)["input"] == ["первый", "второй"]
        response = {"data": [{"index": 1, "embedding": second}, {"index": 0, "embedding": first}]}
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(client.opener, "open", open_response)
    vectors = client.embed(["первый", "второй"])

    assert [vector[:2] for vector in vectors] == [(1.0, 0.0), (0.0, 1.0)]
