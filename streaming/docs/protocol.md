# Minimal streaming-video chat protocol

The service provides:

| Endpoint | Behavior |
| --- | --- |
| `GET /healthz` | Ready status, served model name, session count, patch mode |
| `GET /v1/models` | One served model alias |
| `POST /v1/chat/completions` | One complete JSON assistant reply for a cumulative-video turn |
| `DELETE /v1/sessions/{session_id}` | Remove application state for a session |

## Request

```json
{
  "model": "adacodec-streaming",
  "session_id": "camera-01",
  "stream": false,
  "fps": 4,
  "messages": [
    {"role": "system", "content": "You are a helpful real-time video assistant."},
    {"role": "user", "content": [
      {"type": "text", "text": "Describe important changes. <0.0 seconds>"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
    ]}
  ],
  "max_tokens": 128,
  "temperature": 0,
  "top_p": 1,
  "top_k": 20,
  "presence_penalty": 0,
  "repetition_penalty": 1,
  "skip_special_tokens": false
}
```

`x-streaming-session` takes precedence over body `session_id`, which can also appear under `extra_body`. Session IDs contain 1–128 letters, digits, or `_.:-`. Give different conversations distinct IDs. Images must be base64 JPEG/PNG data URLs. The service decodes them as RGB and resizes to the model's configured square frame size.

Every turn includes the cumulative conversation and frames in time order. To preserve the model's conversational prefix, include its previous assistant replies before adding the next user frame. Timestamps are text supplied by the client. The `fps` field declares the session's frame cadence; it does not resample an incoming frame list or insert missing timestamps.

The returned JSON contains `choices`, token usage, and a `gop` object with I/P counts, the GOP plan, new-frame count, construction/generation time, and cached-token count when available. A repeated frame prefix can have `gop.new_frames=0`; changed conversation text can still invalidate the language-model prefix cache.

The generation fields shown above are supported; `extra_body` can supply them and explicit top-level fields take precedence. This implementation returns one completion and is not a full replacement for the vLLM OpenAI serving API. SSE, tools, audio, log probabilities, and response-format adapters are outside its interface.

## Chunking and failure

Frame and model-context limits are finite. The service estimates expanded image/P-frame placeholder tokens before generation. Start a new chunk/session before exhausting the model's context. A new chunk does not automatically retain a summary of the prior chunk; applications can supply their own summary as text.

HTTP 400 reports malformed inputs, unsupported streaming mode, or exceeded input/context limits. HTTP 500 reports an engine/runtime failure with details in the server log. A failed inference does not commit its new application session state; the client may retry the same cumulative turn after resolving the problem.

Sessions are evicted in least-recently-used order when the configured bound is exceeded. If a session was evicted, its next cumulative request is rebuilt. The server serializes turns; clients should send one ordered outstanding request per session.
