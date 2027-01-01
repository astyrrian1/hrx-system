# Full-duplex realtime audio service

A `realtime` deployment serves `GET /v1/realtime` upgraded in place over
RFC 6455 WebSocket (`Sec-WebSocket-Protocol: loom.realtime.v1`). Browser
`Origin` admission follows the HTTP server's `origin.h` policy; disallowed
origins reject with HTTP 403 before upgrade. When multiple models are
registered, clients select the deployment via the `X-Loom-Model` request header
or a percent-encoded `?model=<name>` query parameter. Duplicate or malformed
`?model=` parameters reject with HTTP 400; a single registered deployment may
omit the selector.

## Wire contract

Cadence is client-driven under WebSocket send credit: each binary input frame
of exactly `frame_samples * 4` bytes (mono little-endian F32, finite samples)
produces one binary output frame of the same length followed by one JSON
`frame.meta` event. Control frames are UTF-8 JSON objects carrying a required
string `"type"` field.

Client to server:

* `{"type":"session.start","prompt_tokens":[...]}` — resets per-session state,
  prefills optional int32 prompt token IDs (up to 4096, or `null`/omitted),
  resets the streaming UTF-8 decoder, and replies with `session.ready`. Sending
  `session.start` again resets the active session cleanly.
* `<binary: frame_samples * 4 bytes>` — steps one full-duplex frame after
  `session.start`. Wrong byte lengths reject with `bad_frame_size`; non-finite
  samples reject with `invalid_pcm` without invoking the backend.
* `{"type":"session.barge_in"}` — latches interruption for the next audio frame,
  resets the streaming UTF-8 decoder, and replies with `turn.interrupted`.
* `{"type":"session.end"}` — emits `session.ended` and sends an orderly
  RFC 6455 Close (`1000`).

Binary audio, `session.barge_in`, and `session.end` received before
`session.start` reject with `session_not_started` without closing the socket.
`PING` frames receive matching `PONG` replies until local close begins.

Server to client:

* `{"type":"session.ready","session_id":"rt-1","sample_rate":24000,"frame_samples":3200,"frame_rate_hz":7.500,"channels":1,"pcm_dtype":"f32le","mode":"compiled"|"loopback-stub"}`
* `<binary: frame_samples * 4 bytes>` followed by
  `{"type":"frame.meta","session_id":"rt-1","frame_index":0,"token_id":...,"pad":true|false,"eop":true|false,"text":"...","in_rms":0.000000,"out_rms":0.000000,"server_step_us":...}`
* `{"type":"turn.interrupted","session_id":"rt-1","frame_index":...}`
* `{"type":"session.ended","session_id":"rt-1","frames":...}`
* `{"type":"error","code":"...","message":"..."}` (or `expected_bytes` /
  `actual_bytes` for `bad_frame_size`). Protocol and validation errors stay
  local to the sending peer.

## Ownership, backpressure, and lifecycle

[service.h](service.h) decouples the WebSocket protocol owner from execution via
`loom_serve_realtime_backend_t`. Every service and backend callback executes on
the serialized serving owner; `advance()` services slots round-robin and
executes at most one model-invoking step per turn. Backend execution failures
close the affected slot and surface from `advance()` as a terminal service
error.

Up to `max_sessions` concurrent connections are admitted (default 4, hard cap
16); additional upgrades reject with HTTP 503 before handshake acceptance.
Queued peer messages are held whenever transport send credit cannot cover the
next output frame, and any second frame in a two-frame reply (`frame.meta` or
Close) that hits backpressure is retained per slot and flushed when send credit
returns rather than terminating a healthy peer.

Orderly teardown calls `loom_serve_websocket_finish` only after both local and
peer Close frames complete; transport errors, peer disconnects, and service
destruction call `loom_serve_websocket_abort`. Under
`LOOM_RUNTIME_SERVICE_FLAG_STOPPING`, new upgrades reject with HTTP 503, active
slots stop launching model work and transmit Close (`1001`) once, and each slot
finishes on peer Close echo or aborts on disconnect.

## Configuration and compiled runtime

[runtime.h](runtime.h) executes a compiled four-stage command-program pipeline
(`encode -> lm -> flow -> decode`) with shared parameter buffers and per-session
recurrent/KV device state. It requires `--pool_backing=fixed` and loads
asynchronously on the host preparation queue so registration `prepare` and
`retire` never block the serving owner.

All compiled artifacts, stage symbols, embedding tensor metadata (`BF16`
`[vocab_size, hidden_size]`), control token IDs, and state byte extents must be
declared explicitly in model or deployment `options` JSON; missing or malformed
declarations fail registration. A test-only loopback deployment (`"mode":
"loopback-stub"`) requires explicit `{"loopback": true}` opt-in in `options`.
