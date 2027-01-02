// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_REALTIME_RUNTIME_H_
#define LOOM_SERVE_SERVICE_REALTIME_RUNTIME_H_

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/device/pool.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/program/sources.h"
#include "loom/serve/service/realtime/service.h"

#ifdef __cplusplus
extern "C" {
#endif

// Compiled four-stage full-duplex command-program runner:
//   encode -> lm -> flow -> decode
// Shares immutable compiled weights, parameter buffers, and recorded command
// buffers across concurrent sessions while giving each session independent
// recurrent/KV device state. All session callbacks execute on the serialized
// serving owner.
typedef struct loom_serve_realtime_runtime_t loom_serve_realtime_runtime_t;

// Declarative stage symbols, audio geometry, and state buffer extents for one
// compiled realtime model. All model-specific symbols, tensor names, dimensions
// and state extents must be supplied explicitly by model options.
typedef struct loom_serve_realtime_runtime_spec_t {
  iree_string_view_t encode_symbol;
  iree_string_view_t lm_symbol;
  iree_string_view_t flow_symbol;
  iree_string_view_t decode_symbol;
  iree_string_view_t embed_tensor;
  uint32_t sample_rate;
  uint32_t frame_samples;
  uint32_t max_sessions;
  uint32_t context_capacity;
  uint32_t vocab_size;
  uint32_t hidden_size;
  uint32_t latent_size;
  int32_t pad_token_id;
  int32_t eop_token_id;
  uint64_t gdn_state_bytes;
  uint64_t gdn_conv_bytes;
  uint64_t kv_cache_bytes;
  uint64_t enc_state_bytes;
  uint64_t dec_state_bytes;
  float flow_conditioning[4];
  float temperature;
  float eop_bias;
  float reference_max_seconds;
} loom_serve_realtime_runtime_spec_t;

// Returns neutral default geometry (24 kHz, 3200 samples, 4 sessions, 8192
// context) with empty symbols and zero model-specific extents.
loom_serve_realtime_runtime_spec_t loom_serve_realtime_runtime_spec_default(
    void);

// Source artifact paths required to JIT-compile and run a realtime deployment.
typedef struct loom_serve_realtime_runtime_paths_t {
  iree_string_view_t commands;
  iree_string_view_t pack;
  iree_string_view_t weights;
  iree_string_view_t safetensors;
  iree_string_view_t tokenizer;      // Optional HuggingFace tokenizer.json.
  iree_string_view_t reference_wav;  // Optional mono reference voice WAV.
} loom_serve_realtime_runtime_paths_t;

// Value-safe storage for resolved realtime deployment config. Contains no
// self-referential pointers; call loom_serve_realtime_resolved_config_views()
// to obtain borrowed path/spec views tied to the caller's live instance.
typedef struct loom_serve_realtime_resolved_config_t {
  // True only when options explicitly opted into test-only loopback mode.
  bool loopback;
  uint32_t sample_rate;
  uint32_t frame_samples;
  uint32_t max_sessions;
  uint32_t context_capacity;
  uint32_t vocab_size;
  uint32_t hidden_size;
  uint32_t latent_size;
  int32_t pad_token_id;
  int32_t eop_token_id;
  uint64_t gdn_state_bytes;
  uint64_t gdn_conv_bytes;
  uint64_t kv_cache_bytes;
  uint64_t enc_state_bytes;
  uint64_t dec_state_bytes;
  float flow_conditioning[4];
  float temperature;
  float eop_bias;
  float reference_max_seconds;
  char commands_buf[512];
  char pack_buf[512];
  char weights_buf[512];
  char safetensors_buf[512];
  char tokenizer_buf[512];
  char reference_wav_buf[512];
  char encode_sym_buf[128];
  char lm_sym_buf[128];
  char flow_sym_buf[128];
  char decode_sym_buf[128];
  char embed_tensor_buf[128];
} loom_serve_realtime_resolved_config_t;

// Builds borrowed path and spec string views pointing into |config|.
void loom_serve_realtime_resolved_config_views(
    const loom_serve_realtime_resolved_config_t* config,
    loom_serve_realtime_runtime_paths_t* out_paths,
    loom_serve_realtime_runtime_spec_t* out_spec);

// Resolves and validates paths and spec from model card metadata and/or
// deployment options JSON. Rejects malformed JSON, out-of-range values, and
// incomplete compiled artifact/spec declarations unless {"loopback":true} is
// explicitly requested.
iree_status_t loom_serve_realtime_runtime_resolve_config(
    const loom_runtime_sources_t* sources, iree_string_view_t options_json,
    loom_serve_realtime_resolved_config_t* out_config);

// Validates a safetensors header and locates a BF16 [vocab_size, hidden_size]
// embedding table byte offset within |file_bytes|. Exposed for unit testing.
iree_status_t loom_serve_realtime_safetensors_find_bf16_table(
    iree_const_byte_span_t file_bytes, iree_string_view_t tensor_name,
    uint32_t vocab_size, uint32_t hidden_size,
    const uint8_t** out_table_bytes);

// Compiles the four command-program stages, loads/activates packed weights,
// maps the safetensors embedding table, and allocates shared scratch buffers.
// May run on a host preparation worker; |device| and |pool| must outlive the
// returned runtime. On failure *out_runtime is set to NULL.
iree_status_t loom_serve_realtime_runtime_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_realtime_runtime_paths_t* paths,
    const loom_serve_realtime_runtime_spec_t* spec,
    iree_allocator_t host_allocator,
    loom_serve_realtime_runtime_t** out_runtime);

// Drains device execution and releases all compiled stages, weights, and host
// resources. Must be called only after all sessions have been destroyed.
// NULL is accepted.
void loom_serve_realtime_runtime_free(loom_serve_realtime_runtime_t* runtime);

// Returns the borrowed compilation report populated during allocation.
const loom_runtime_compilation_report_t* loom_serve_realtime_runtime_report(
    const loom_serve_realtime_runtime_t* runtime);

// Returns the optional owned tokenizer loaded from paths->tokenizer, or NULL.
const iree_tokenizer_t* loom_serve_realtime_runtime_tokenizer(
    const loom_serve_realtime_runtime_t* runtime);

// Returns the service backend vtable borrowing |runtime|.
loom_serve_realtime_backend_t loom_serve_realtime_runtime_backend(
    loom_serve_realtime_runtime_t* runtime);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_REALTIME_RUNTIME_H_
