// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_REALTIME_SERVICE_H_
#define LOOM_SERVE_SERVICE_REALTIME_SERVICE_H_

#include "iree/async/proactor.h"
#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "loom/runtime/wake.h"
#include "loom/serve/service/service.h"

#ifdef __cplusplus
extern "C" {
#endif

// Public wire and capacity bounds for the realtime service contract.
enum {
  LOOM_SERVE_REALTIME_MIN_SAMPLE_RATE = 1000u,
  LOOM_SERVE_REALTIME_MAX_SAMPLE_RATE = 192000u,
  LOOM_SERVE_REALTIME_DEFAULT_SAMPLE_RATE = 24000u,
  LOOM_SERVE_REALTIME_DEFAULT_FRAME_SAMPLES = 3200u,
  LOOM_SERVE_REALTIME_MAX_FRAME_SAMPLES = 16384u,
  LOOM_SERVE_REALTIME_DEFAULT_MAX_SESSIONS = 4u,
  LOOM_SERVE_REALTIME_HARD_MAX_SESSIONS = 16u,
  LOOM_SERVE_REALTIME_MAX_PROMPT_TOKENS = 4096u,
};

// Per-frame semantic summary emitted alongside the binary PCM output frame.
typedef struct loom_serve_realtime_frame_result_t {
  // Model-emitted text token identifier, or -1 when no token is emitted.
  int32_t token_id;
  // True when no spoken text token was emitted on this frame.
  bool pad;
  // True when the model marked end-of-phrase on this frame.
  bool eop;
  // Root-mean-square amplitude of the produced output waveform frame.
  float out_rms;
} loom_serve_realtime_frame_result_t;

// Backend vtable driving per-session full-duplex frame stepping.
// All callbacks execute on the serialized serving owner; none may reenter the
// service or retain borrowed input/output pointers past return.
// A NULL |step_session| selects the test-only loopback stub tagged
// "mode":"loopback-stub" in session.ready.
typedef struct loom_serve_realtime_backend_t {
  // Borrowed backend owner, outliving the service and all active sessions.
  void* self;
  // Optional per-session state allocation called at WebSocket acceptance.
  // Must write a non-NULL handle to *out_session on OK and leave it NULL on
  // failure. When NULL, |self| is passed to reset_session and step_session.
  iree_status_t (*create_session)(void* self, void** out_session);
  // Releases a handle returned by |create_session|. Must tolerate NULL.
  void (*destroy_session)(void* self, void* session);
  // Optional session reset and text-token prefill called on session.start.
  // |prompt_tokens| is borrowed only during this call.
  iree_status_t (*reset_session)(void* session_or_self,
                                 const int32_t* prompt_tokens,
                                 iree_host_size_t prompt_count);
  // Steps one finite mono F32LE audio frame. |pcm_in| and |pcm_out| each hold
  // |sample_count| samples and are borrowed only during this call.
  iree_status_t (*step_session)(void* session_or_self, const float* pcm_in,
                                iree_host_size_t sample_count, bool barge_in,
                                float* pcm_out,
                                loom_serve_realtime_frame_result_t* out_result);
} loom_serve_realtime_backend_t;

typedef struct loom_serve_realtime_service_options_t {
  // Nonempty deployment name, borrowed through service retirement.
  iree_string_view_t name;
  // Audio sample rate in Hz, within [MIN_SAMPLE_RATE, MAX_SAMPLE_RATE].
  uint32_t sample_rate;
  // Mono F32LE samples per frame, within [1, MAX_FRAME_SAMPLES].
  uint32_t frame_samples;
  // Maximum concurrent WebSocket sessions, within [1, HARD_MAX_SESSIONS].
  uint32_t max_sessions;
  // Optional model-defined PAD token sentinel, or -1 when unused.
  int32_t pad_token_id;
  // Optional model-defined EOP token sentinel, or -1 when unused.
  int32_t eop_token_id;
  // Optional immutable tokenizer borrowed through service retirement for
  // incremental UTF-8 decoding of emitted token_ids.
  const iree_tokenizer_t* tokenizer;
  // Optional execution backend; NULL step_session runs the loopback stub.
  loom_serve_realtime_backend_t backend;
  // Optional proactor used to arm the bounded STOPPING close wake timer.
  iree_async_proactor_t* proactor;
} loom_serve_realtime_service_options_t;

// Returns neutral default options (24 kHz, 3200 samples, 4 sessions, -1 token
// sentinels, empty name and backend).
loom_serve_realtime_service_options_t
loom_serve_realtime_service_options_default(void);

typedef struct loom_serve_realtime_service_t loom_serve_realtime_service_t;

// Allocates a realtime WebSocket service with bounded concurrent session slots.
// On failure *out_service is set to NULL.
iree_status_t loom_serve_realtime_service_allocate(
    const loom_serve_realtime_service_options_t* options,
    iree_allocator_t host_allocator,
    loom_serve_realtime_service_t** out_service);

// Aborts any remaining sessions and frees service storage. Must be called only
// after the serialized owner stops invoking interface callbacks. NULL is valid.
void loom_serve_realtime_service_free(loom_serve_realtime_service_t* service);

// Borrows the transport-neutral service interface backed by |service|.
loom_serve_service_t loom_serve_realtime_service_interface(
    loom_serve_realtime_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_REALTIME_SERVICE_H_
