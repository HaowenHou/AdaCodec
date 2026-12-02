from fastapi.testclient import TestClient

from adacodec_streaming.backend import Completion, ModelInfo
from adacodec_streaming.server import Settings, create_app
from conftest import messages, simple_estimate


def make_client(tokenizer, max_sessions=2):
    class FakeBackend:
        def __init__(self, settings):
            self.tokenizer = tokenizer
            self.info = ModelInfo(image_size=32)
            self.calls, self.closed = [], False

        def generate(self, request, sampling):
            self.calls.append((request, sampling))
            return Completion("</response>There is movement.", len(request.prompt_token_ids), 4)

        def close(self):
            self.closed = True

    return TestClient(create_app(Settings("test-model", max_sessions=max_sessions, max_frames=8),
                                 backend_factory=FakeBackend, estimator_factory=lambda: simple_estimate))


def test_chat_incremental_isolation_reset_and_json_contract(tokenizer, frame_urls):
    with make_client(tokenizer) as client:
        assert client.get("/healthz").status_code == 200
        payload = {"messages": messages(frame_urls[:2]), "session_id": "first", "stream": False}
        first = client.post("/v1/chat/completions", json=payload)
        assert first.status_code == 200, first.text
        assert first.json()["gop"]["new_frames"] == 2
        assert first.json()["choices"][0]["message"]["content"].startswith("</response>")
        payload["messages"] = messages(frame_urls[:3])
        second = client.post("/v1/chat/completions", json=payload)
        assert second.json()["gop"]["new_frames"] == 1
        other = client.post("/v1/chat/completions", json={**payload, "session_id": "second"})
        assert other.json()["gop"]["new_frames"] == 3
        assert client.delete("/v1/sessions/first").json()["removed"]
        assert client.post("/v1/chat/completions", json=payload).json()["gop"]["new_frames"] == 3
        assert client.post("/v1/chat/completions", json={**payload, "session_id": "third"}).status_code == 200
        assert "second" not in client.app.state.sessions
        assert client.get("/healthz").json()["sessions"] == 2
        backend = client.app.state.backend
    assert backend.closed


def test_input_errors_do_not_create_sessions(tokenizer, frame_urls):
    with make_client(tokenizer) as client:
        valid = {"session_id": "one", "messages": messages(frame_urls[:1])}
        for payload in ({**valid, "stream": True}, {"messages": valid["messages"]},
                        {**valid, "fps": -1}, {**valid, "messages": []},
                        {**valid, "max_tokens": 0}, {**valid, "messages": messages(["file:///local/image.png"])}):
            response = client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 400, response.text
        assert client.get("/healthz").json()["sessions"] == 0


def test_backend_failure_does_not_commit_new_frame_state(tokenizer, frame_urls):
    with make_client(tokenizer) as client:
        payload = {"session_id": "one", "messages": messages(frame_urls[:1])}
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        backend = client.app.state.backend
        original = backend.generate
        backend.generate = lambda *args: (_ for _ in ()).throw(RuntimeError("engine failure"))
        payload["messages"] = messages(frame_urls[:3])
        assert client.post("/v1/chat/completions", json=payload).status_code == 500
        assert len(client.app.state.sessions["one"]["hashes"]) == 1
        backend.generate = original
        assert client.post("/v1/chat/completions", json=payload).json()["gop"]["new_frames"] == 2
