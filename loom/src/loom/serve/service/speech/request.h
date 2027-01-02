// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_
#define LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

struct loom_serve_text_capture_t;

// Qwen3-Omni Thinker -> Talker TAP_LAYER=24 conditioning slot layout.
// Mirrors omni_stage4_layout.h (voice slots occupy [0, 131072)).
#define LOOM_SERVE_SPEECH_TAP24_HEADER_OFFSET 131072u
#define LOOM_SERVE_SPEECH_TAP24_HEADER_BYTES 64u
#define LOOM_SERVE_SPEECH_TAP24_DATA_OFFSET 131136u
#define LOOM_SERVE_SPEECH_TAP24_MAX_TOKENS 512u
#define LOOM_SERVE_SPEECH_TAP24_DIM 2048u
#define LOOM_SERVE_SPEECH_TAP24_DATA_BYTES \
  (LOOM_SERVE_SPEECH_TAP24_MAX_TOKENS * LOOM_SERVE_SPEECH_TAP24_DIM * 4u)
#define LOOM_SERVE_SPEECH_TAP24_MAGIC 0x54415032u
#define LOOM_SERVE_SPEECH_TAP24_VERSION 1u
#define LOOM_SERVE_SPEECH_TAP24_LAYER 24u
#define LOOM_SERVE_SPEECH_TAP24_DTYPE_F32 0u
#define LOOM_SERVE_SPEECH_TAP24_STRIDE_BYTES \
  (LOOM_SERVE_SPEECH_TAP24_DIM * 4u)
#define LOOM_SERVE_SPEECH_TAP24_FLAGS_ACTIVE 1u

// Optional native-only conditioning attached to a speech request.
// Zero-initialized for standard UTF-8 Speech ABI v2 requests.
typedef struct loom_serve_speech_conditioning_t {
  // Optional retained Thinker capture carrying TAP_LAYER=24 hidden states.
  struct loom_serve_text_capture_t* tap_capture;
  // Cohort span ordinal within tap_capture.
  iree_host_size_t tap_span;
  // Thinker transformer layer index (expected: 24).
  uint32_t tap_layer;
  // Hidden dimension per token (expected: 2048).
  uint32_t tap_dim;
  // Number of token rows in the captured f32 tensor (1..512).
  uint32_t tap_tokens;
} loom_serve_speech_conditioning_t;

// Zero selects standard 24 kHz mono PCM16 over chunked HTTP.
typedef struct loom_serve_speech_http_profile_t {
  // Retain the source sample rate and channel count.
  bool native_pcm;
  // Frame PCM16 blocks as server-sent events.
  bool event_stream;
  // Optional static X-Loom-Tap-Status value ("hit" or "miss-fallback").
  // NULL omits the header so standard requests match upstream responses.
  const char* tap_status;
} loom_serve_speech_http_profile_t;

// Owned synthesis input, independent of tokenization and voice conditioning.
typedef struct loom_serve_speech_request_t {
  // Decoded UTF-8 text to synthesize; never borrowed from the connection.
  iree_string_builder_t input;
  // Decoded voice selector, including custom voice objects' id field.
  iree_string_builder_t voice;
  // Optional decoded UTF-8 instructions, interpreted by the source model.
  iree_string_builder_t instructions;
  // Native sampling key; zero when omitted. Interpretation belongs to source.
  uint64_t seed;
  // Requested speech speed in [0.25, 4], with one meaning the natural speed.
  float speed;
  // HTTP waveform geometry and framing, independent of model controls.
  loom_serve_speech_http_profile_t profile;
  // Optional server-minted Thinker tap handle parsed from HTTP JSON "tap_id".
  iree_string_builder_t tap_id;
  // When true (default), missing/expired tap_id falls back unconditioned.
  bool tap_optional;
  // Optional native-only Thinker tap_24 conditioning; zero for ABI v2 text.
  loom_serve_speech_conditioning_t conditioning;
} loom_serve_speech_request_t;

// Validates tap_24 dimensions and conditioning buffer capacity. Checks that
// tokens is in [1, 512], dim == 2048, required data bytes <= 4 MiB, and
// conditioning_capacity >= 131136 + tokens * dim * 4.
iree_status_t loom_serve_speech_tap24_validate_buffer(
    iree_device_size_t conditioning_capacity, uint32_t dim, uint32_t tokens,
    iree_device_size_t* out_data_bytes);

// Encodes the 64-byte (16 LE uint32 words) TAP2 header:
// [0]=magic, [1]=version, [2]=layer, [3]=tokens, [4]=dim, [5]=dtype,
// [6]=stride_bytes, [7]=flags, [8..15]=0.
void loom_serve_speech_tap24_encode_header(
    uint32_t layer, uint32_t dim, uint32_t tokens,
    uint8_t out_header[LOOM_SERVE_SPEECH_TAP24_HEADER_BYTES]);

// Validates bounds (tokens in [1, 512], dim == 2048, span in range), retains
// capture, and attaches it to request->conditioning. Releases any previously
// attached capture. On error, request is left unchanged.
iree_status_t loom_serve_speech_request_attach_tap_capture(
    loom_serve_speech_request_t* request,
    struct loom_serve_text_capture_t* capture, iree_host_size_t span,
    uint32_t layer, uint32_t dim, uint32_t tokens);

// Copies a native request without JSON encoding. Text, voice, and instructions
// must be UTF-8; text and voice are nonempty and voice contains no NUL. Speed
// is finite and in [0.25, 4]. Source preparation owns model-specific limits and
// voice/instruction support. Failure leaves a deinitializable empty value.
iree_status_t loom_serve_speech_request_initialize_text(
    iree_string_view_t input, iree_string_view_t voice,
    iree_string_view_t instructions, uint64_t seed, float speed,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request);

// Decodes one complete UTF-8 JSON/JSONC speech request. Model, nonempty input
// and voice are required; voice accepts a string or an object containing id.
// The response format is "pcm" or "pcm_native". The stream format defaults
// to "audio" and can be "sse". Speed defaults to one. Seed is an optional
// unsigned integer or decimal-string extension. Source preparation owns text
// capacity, voice availability, instruction and speed support. Unknown,
// duplicate, wrongly typed and trailing fields reject before model admission.
// Failure releases partial storage and leaves a deinitializable empty value.
loom_service_preparation_result_t loom_serve_speech_request_initialize(
    iree_string_view_t body, iree_string_view_t model,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request);

// Releases owned decoded strings. An empty value is accepted.
void loom_serve_speech_request_deinitialize(
    loom_serve_speech_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_
