// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/realtime/runtime.h"

#include <limits.h>
#include <math.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/api.h"
#include "iree/io/file_contents.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "loom/model/card.h"
#include "loom/runtime/command/program.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/parameter/weights.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/sources.h"
#include "loom/runtime/storage/load.h"

enum {
  LOOM_SERVE_REALTIME_STAGE_ENCODE = 0,
  LOOM_SERVE_REALTIME_STAGE_LM = 1,
  LOOM_SERVE_REALTIME_STAGE_FLOW = 2,
  LOOM_SERVE_REALTIME_STAGE_DECODE = 3,
  LOOM_SERVE_REALTIME_STAGE_COUNT = 4,
  LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT = 69,
  LOOM_SERVE_REALTIME_DRY_MAX_ENTRIES = 32,
  LOOM_SERVE_REALTIME_DRY_LOOKBACK = 1024,
  LOOM_SERVE_REALTIME_DRY_MAX_MATCH = 32,
  LOOM_SERVE_REALTIME_DRY_HISTORY_CAP = 1057,
};

typedef struct loom_serve_realtime_session_t {
  loom_serve_realtime_runtime_t* runtime;
  iree_hal_buffer_t* gdn_state[2];
  iree_hal_buffer_t* gdn_conv[2];
  iree_hal_buffer_t* encoder_state[2];
  iree_hal_buffer_t* decoder_state[2];
  iree_hal_buffer_t* k_cache;
  iree_hal_buffer_t* v_cache;
  iree_hal_buffer_t* pcm_in;
  iree_hal_buffer_t* pcm_out;
  iree_hal_buffer_t* user_latent;
  iree_hal_buffer_t* model_latent;
  iree_hal_buffer_t* next_latent;
  iree_hal_buffer_t* hidden;
  iree_hal_buffer_t* token_embed;
  uint32_t frame_pos;
  int32_t prev_token;
  bool has_model;
  uint64_t rng_state;
  int32_t dry_history[LOOM_SERVE_REALTIME_DRY_HISTORY_CAP];
  uint32_t dry_len;
} loom_serve_realtime_session_t;

struct loom_serve_realtime_runtime_t {
  iree_allocator_t host_allocator;
  loom_runtime_device_t* device;
  loom_runtime_pool_t* pool;
  loom_runtime_execution_t* execution;
  loom_runtime_jit_t* jit;
  loom_runtime_compilation_report_t report;
  loom_runtime_jit_stage_t* stages[LOOM_SERVE_REALTIME_STAGE_COUNT];
  loom_runtime_weights_t* weights;
  loom_runtime_parameter_sources_t* parameter_sources;
  iree_hal_buffer_t* parameter_buffers[LOOM_SERVE_REALTIME_STAGE_COUNT];
  iree_hal_command_buffer_t* commands[LOOM_SERVE_REALTIME_STAGE_COUNT];
  uint64_t transient_bytes;
  uint64_t next_rng_seed;

  // Shared per-step scratch buffers (owner-serialized execution).
  iree_hal_buffer_t* transient_buffer;
  iree_hal_buffer_t* pad_embed;
  iree_hal_buffer_t* eop_embed;
  iree_hal_buffer_t* step_cfg_i32;
  iree_hal_buffer_t* step_cfg_f32;
  iree_hal_buffer_t* flow_cfg;
  iree_hal_buffer_t* noise_buffer;
  iree_hal_buffer_t* output_token;
  iree_hal_buffer_t* output_stream_logits;
  iree_hal_buffer_t* silence_latent;
  bool has_silence_latent;
  float* noise_scratch;

  // Read-only mapped safetensors file for host-side BF16 embedding lookup.
  iree_io_file_contents_t* safetensors_contents;
  const uint8_t* embed_table;

  // Optional owned HuggingFace tokenizer loaded from tokenizer.json.
  iree_tokenizer_t* tokenizer;

  // Optional pre-encoded reference voice clip latents (host memory).
  float* ref_latents;
  uint32_t ref_frame_count;
  uint32_t room_tone_index;

  // Derived byte extents validated at runtime allocation.
  uint64_t row_bytes;
  uint64_t pcm_bytes;
  uint64_t latent_bytes;
  uint64_t hidden_bytes;

  loom_serve_realtime_runtime_spec_t spec;
  char encode_sym_buf[128];
  char lm_sym_buf[128];
  char flow_sym_buf[128];
  char decode_sym_buf[128];
  char embed_tensor_buf[128];
};

loom_serve_realtime_runtime_spec_t loom_serve_realtime_runtime_spec_default(
    void) {
  return (loom_serve_realtime_runtime_spec_t){
      .sample_rate = LOOM_SERVE_REALTIME_DEFAULT_SAMPLE_RATE,
      .frame_samples = LOOM_SERVE_REALTIME_DEFAULT_FRAME_SAMPLES,
      .max_sessions = LOOM_SERVE_REALTIME_DEFAULT_MAX_SESSIONS,
      .context_capacity = 8192u,
      .pad_token_id = -1,
      .eop_token_id = -1,
      .flow_conditioning = {0.0f, 0.0f, 0.0f, 1.0f},
      .temperature = 0.7f,
      .eop_bias = 0.0f,
      .reference_max_seconds = 6.0f,
  };
}

void loom_serve_realtime_resolved_config_views(
    const loom_serve_realtime_resolved_config_t* config,
    loom_serve_realtime_runtime_paths_t* out_paths,
    loom_serve_realtime_runtime_spec_t* out_spec) {
  *out_paths = (loom_serve_realtime_runtime_paths_t){
      .commands = iree_make_cstring_view(config->commands_buf),
      .pack = iree_make_cstring_view(config->pack_buf),
      .weights = iree_make_cstring_view(config->weights_buf),
      .safetensors = iree_make_cstring_view(config->safetensors_buf),
      .tokenizer = iree_make_cstring_view(config->tokenizer_buf),
      .reference_wav = iree_make_cstring_view(config->reference_wav_buf),
  };
  *out_spec = (loom_serve_realtime_runtime_spec_t){
      .encode_symbol = iree_make_cstring_view(config->encode_sym_buf),
      .lm_symbol = iree_make_cstring_view(config->lm_sym_buf),
      .flow_symbol = iree_make_cstring_view(config->flow_sym_buf),
      .decode_symbol = iree_make_cstring_view(config->decode_sym_buf),
      .embed_tensor = iree_make_cstring_view(config->embed_tensor_buf),
      .sample_rate = config->sample_rate,
      .frame_samples = config->frame_samples,
      .max_sessions = config->max_sessions,
      .context_capacity = config->context_capacity,
      .vocab_size = config->vocab_size,
      .hidden_size = config->hidden_size,
      .latent_size = config->latent_size,
      .pad_token_id = config->pad_token_id,
      .eop_token_id = config->eop_token_id,
      .gdn_state_bytes = config->gdn_state_bytes,
      .gdn_conv_bytes = config->gdn_conv_bytes,
      .kv_cache_bytes = config->kv_cache_bytes,
      .enc_state_bytes = config->enc_state_bytes,
      .dec_state_bytes = config->dec_state_bytes,
      .flow_conditioning = {config->flow_conditioning[0],
                            config->flow_conditioning[1],
                            config->flow_conditioning[2],
                            config->flow_conditioning[3]},
      .temperature = config->temperature,
      .eop_bias = config->eop_bias,
      .reference_max_seconds = config->reference_max_seconds,
  };
}

static iree_status_t loom_serve_realtime_copy_cstr(iree_string_view_t src,
                                                   char* dst, size_t cap,
                                                   const char* field_name) {
  if (src.size >= cap) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime option '%s' exceeds maximum length",
                            field_name);
  }
  if (src.size > 0) memcpy(dst, src.data, src.size);
  dst[src.size] = '\0';
  return iree_ok_status();
}

static bool loom_serve_realtime_path_is_confined(iree_string_view_t rel) {
  if (!rel.size || rel.data[0] == '/' || rel.data[0] == '\\') {
    return false;
  }
  iree_host_size_t seg_start = 0;
  for (iree_host_size_t i = 0; i <= rel.size; ++i) {
    const char c = i < rel.size ? rel.data[i] : '/';
    if (c == '\0') {
      return false;
    }
    if (c == '/' || c == '\\') {
      const iree_host_size_t seg_len = i - seg_start;
      if (seg_len == 2 && rel.data[seg_start] == '.' &&
          rel.data[seg_start + 1] == '.') {
        return false;
      }
      seg_start = i + 1;
    }
  }
  return true;
}

static bool loom_serve_realtime_canonical_is_within(const char* canon_base,
                                                    const char* canon_target) {
  const size_t base_len = strlen(canon_base);
  if (base_len == 1 && canon_base[0] == '/') {
    return canon_target[0] == '/';
  }
  return strncmp(canon_target, canon_base, base_len) == 0 &&
         (canon_target[base_len] == '/' || canon_target[base_len] == '\0');
}

static iree_status_t loom_serve_realtime_join_path(iree_string_view_t base,
                                                   iree_string_view_t rel,
                                                   char* dst, size_t cap,
                                                   const char* field_name) {
  if (!rel.size) {
    dst[0] = '\0';
    return iree_ok_status();
  }
  if (!base.size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime path '%s' requires a non-empty model root directory",
        field_name);
  }
  if (!loom_serve_realtime_path_is_confined(rel)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime path '%s' must be relative and confined to the model root",
        field_name);
  }
  const bool slash = (base.data[base.size - 1] == '/');
  int n = iree_snprintf(dst, cap, "%.*s%s%.*s", (int)base.size, base.data,
                        slash ? "" : "/", (int)rel.size, rel.data);
  if (n < 0 || (size_t)n >= cap) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime path '%s' exceeds maximum length",
                            field_name);
  }
  char base_cstr[PATH_MAX];
  if (base.size >= sizeof(base_cstr)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime model root exceeds PATH_MAX");
  }
  memcpy(base_cstr, base.data, base.size);
  base_cstr[base.size] = '\0';
  char canon_base[PATH_MAX];
  if (realpath(base_cstr, canon_base) != NULL) {
    char probe[PATH_MAX];
    if ((size_t)n >= sizeof(probe)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime path '%s' exceeds PATH_MAX",
                              field_name);
    }
    memcpy(probe, dst, (size_t)n + 1);
    while (probe[0] != '\0') {
      char canon_target[PATH_MAX];
      if (realpath(probe, canon_target) != NULL) {
        if (!loom_serve_realtime_canonical_is_within(canon_base,
                                                     canon_target)) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "realtime path '%s' escapes model root", field_name);
        }
        break;
      }
      if (errno != ENOENT) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "realtime path '%s' failed canonicalization",
                                field_name);
      }
      struct stat st;
      if (lstat(probe, &st) == 0 && S_ISLNK(st.st_mode)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "realtime path '%s' contains a dangling symlink", field_name);
      }
      char* last_slash = strrchr(probe, '/');
      if (!last_slash || last_slash == probe) {
        break;
      }
      *last_slash = '\0';
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_parse_double(
    iree_string_view_t raw, const char* field_name, double* out_value) {
  if (!raw.size || raw.size >= 64) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid floating-point option '%s'", field_name);
  }
  char buf[64];
  memcpy(buf, raw.data, raw.size);
  buf[raw.size] = '\0';
  char* end = NULL;
  double v = strtod(buf, &end);
  if (end != buf + raw.size || !isfinite(v)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid floating-point option '%s'", field_name);
  }
  *out_value = v;
  return iree_ok_status();
}

typedef struct loom_serve_realtime_flow_parse_t {
  float values[4];
  iree_host_size_t count;
} loom_serve_realtime_flow_parse_t;

static iree_status_t loom_serve_realtime_flow_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)index;
  loom_serve_realtime_flow_parse_t* parsed = user_data;
  if (parsed->count >= 4 || type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "flow_conditioning must be a 4-number JSON array");
  }
  double d = 0.0;
  IREE_RETURN_IF_ERROR(
      loom_serve_realtime_parse_double(value, "flow_conditioning", &d));
  parsed->values[parsed->count++] = (float)d;
  return iree_ok_status();
}

typedef struct loom_serve_realtime_options_parse_t {
  iree_string_view_t base;
  loom_serve_realtime_resolved_config_t* config;
} loom_serve_realtime_options_parse_t;

static iree_status_t loom_serve_realtime_unescape_field(
    iree_string_view_t raw, iree_json_value_type_t type, char* dst, size_t cap,
    const char* field_name, iree_string_view_t* out_view) {
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime option '%s' must be a string",
                            field_name);
  }
  iree_host_size_t len = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, cap - 1, dst, &len));
  if (len == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime option '%s' must be nonempty",
                            field_name);
  }
  dst[len] = '\0';
  if (out_view) *out_view = iree_make_string_view(dst, len);
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_parse_u64_range(
    iree_string_view_t raw, iree_json_value_type_t type, uint64_t min_val,
    uint64_t max_val, const char* field_name, uint64_t* out_value) {
  if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime option '%s' must be an integer",
                            field_name);
  }
  uint64_t v = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(raw, &v));
  if (v < min_val || v > max_val) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime option '%s' out of range [%" PRIu64
                            ", %" PRIu64 "]",
                            field_name, min_val, max_val);
  }
  *out_value = v;
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_options_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_realtime_options_parse_t* ctx = user_data;
  loom_serve_realtime_resolved_config_t* cfg = ctx->config;
  char tmp[512];
  iree_string_view_t decoded = iree_string_view_empty();
  uint64_t u = 0;

  if (iree_string_view_equal(key, IREE_SV("loopback"))) {
    if (type != IREE_JSON_VALUE_TYPE_TRUE &&
        type != IREE_JSON_VALUE_TYPE_FALSE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime option 'loopback' must be a boolean");
    }
    cfg->loopback = (type == IREE_JSON_VALUE_TYPE_TRUE);
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("commands"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_unescape_field(
        value, type, tmp, sizeof(tmp), "commands", &decoded));
    return loom_serve_realtime_join_path(
        ctx->base, decoded, cfg->commands_buf, sizeof(cfg->commands_buf),
        "commands");
  }
  if (iree_string_view_equal(key, IREE_SV("pack"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_unescape_field(
        value, type, tmp, sizeof(tmp), "pack", &decoded));
    return loom_serve_realtime_join_path(ctx->base, decoded, cfg->pack_buf,
                                         sizeof(cfg->pack_buf), "pack");
  }
  if (iree_string_view_equal(key, IREE_SV("weights"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_unescape_field(
        value, type, tmp, sizeof(tmp), "weights", &decoded));
    return loom_serve_realtime_join_path(ctx->base, decoded, cfg->weights_buf,
                                         sizeof(cfg->weights_buf), "weights");
  }
  if (iree_string_view_equal(key, IREE_SV("safetensors"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_unescape_field(
        value, type, tmp, sizeof(tmp), "safetensors", &decoded));
    return loom_serve_realtime_join_path(
        ctx->base, decoded, cfg->safetensors_buf, sizeof(cfg->safetensors_buf),
        "safetensors");
  }
  if (iree_string_view_equal(key, IREE_SV("tokenizer"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_unescape_field(
        value, type, tmp, sizeof(tmp), "tokenizer", &decoded));
    return loom_serve_realtime_join_path(ctx->base, decoded, cfg->tokenizer_buf,
                                         sizeof(cfg->tokenizer_buf),
                                         "tokenizer");
  }
  if (iree_string_view_equal(key, IREE_SV("reference_wav"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_unescape_field(
        value, type, tmp, sizeof(tmp), "reference_wav", &decoded));
    return loom_serve_realtime_join_path(
        ctx->base, decoded, cfg->reference_wav_buf,
        sizeof(cfg->reference_wav_buf), "reference_wav");
  }
  if (iree_string_view_equal(key, IREE_SV("encode_symbol"))) {
    return loom_serve_realtime_unescape_field(
        value, type, cfg->encode_sym_buf, sizeof(cfg->encode_sym_buf),
        "encode_symbol", NULL);
  }
  if (iree_string_view_equal(key, IREE_SV("lm_symbol"))) {
    return loom_serve_realtime_unescape_field(value, type, cfg->lm_sym_buf,
                                              sizeof(cfg->lm_sym_buf),
                                              "lm_symbol", NULL);
  }
  if (iree_string_view_equal(key, IREE_SV("flow_symbol"))) {
    return loom_serve_realtime_unescape_field(value, type, cfg->flow_sym_buf,
                                              sizeof(cfg->flow_sym_buf),
                                              "flow_symbol", NULL);
  }
  if (iree_string_view_equal(key, IREE_SV("decode_symbol"))) {
    return loom_serve_realtime_unescape_field(
        value, type, cfg->decode_sym_buf, sizeof(cfg->decode_sym_buf),
        "decode_symbol", NULL);
  }
  if (iree_string_view_equal(key, IREE_SV("embed_tensor"))) {
    return loom_serve_realtime_unescape_field(
        value, type, cfg->embed_tensor_buf, sizeof(cfg->embed_tensor_buf),
        "embed_tensor", NULL);
  }
  if (iree_string_view_equal(key, IREE_SV("sample_rate"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, LOOM_SERVE_REALTIME_MIN_SAMPLE_RATE,
        LOOM_SERVE_REALTIME_MAX_SAMPLE_RATE, "sample_rate", &u));
    cfg->sample_rate = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("frame_samples"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 1, LOOM_SERVE_REALTIME_MAX_FRAME_SAMPLES, "frame_samples",
        &u));
    cfg->frame_samples = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("max_sessions"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 1, LOOM_SERVE_REALTIME_HARD_MAX_SESSIONS, "max_sessions",
        &u));
    cfg->max_sessions = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("context_capacity"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 1, 1u << 20, "context_capacity", &u));
    cfg->context_capacity = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("vocab_size"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 1, 1u << 24, "vocab_size", &u));
    cfg->vocab_size = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("hidden_size"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 1, 65536u, "hidden_size", &u));
    cfg->hidden_size = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("latent_size"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 1, 4096u, "latent_size", &u));
    cfg->latent_size = (uint32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("pad_token_id"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 0, INT32_MAX, "pad_token_id", &u));
    cfg->pad_token_id = (int32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("eop_token_id"))) {
    IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_u64_range(
        value, type, 0, INT32_MAX, "eop_token_id", &u));
    cfg->eop_token_id = (int32_t)u;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("gdn_state_bytes"))) {
    return loom_serve_realtime_parse_u64_range(
        value, type, 1, UINT64_C(1) << 34, "gdn_state_bytes",
        &cfg->gdn_state_bytes);
  }
  if (iree_string_view_equal(key, IREE_SV("gdn_conv_bytes"))) {
    return loom_serve_realtime_parse_u64_range(
        value, type, 1, UINT64_C(1) << 34, "gdn_conv_bytes",
        &cfg->gdn_conv_bytes);
  }
  if (iree_string_view_equal(key, IREE_SV("kv_cache_bytes"))) {
    return loom_serve_realtime_parse_u64_range(
        value, type, 1, UINT64_C(1) << 34, "kv_cache_bytes",
        &cfg->kv_cache_bytes);
  }
  if (iree_string_view_equal(key, IREE_SV("enc_state_bytes"))) {
    return loom_serve_realtime_parse_u64_range(
        value, type, 1, UINT64_C(1) << 32, "enc_state_bytes",
        &cfg->enc_state_bytes);
  }
  if (iree_string_view_equal(key, IREE_SV("dec_state_bytes"))) {
    return loom_serve_realtime_parse_u64_range(
        value, type, 1, UINT64_C(1) << 32, "dec_state_bytes",
        &cfg->dec_state_bytes);
  }
  if (iree_string_view_equal(key, IREE_SV("guidance_scale"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime option 'guidance_scale' must be numeric");
    }
    double d = 0.0;
    IREE_RETURN_IF_ERROR(
        loom_serve_realtime_parse_double(value, "guidance_scale", &d));
    if (d <= 0.0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime option 'guidance_scale' must be > 0");
    }
    cfg->flow_conditioning[3] = (float)d;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("temperature"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime option 'temperature' must be numeric");
    }
    double d = 0.0;
    IREE_RETURN_IF_ERROR(
        loom_serve_realtime_parse_double(value, "temperature", &d));
    if (d < 0.0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime option 'temperature' must be >= 0");
    }
    cfg->temperature = (float)d;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("reference_max_seconds"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "realtime option 'reference_max_seconds' must be numeric");
    }
    double d = 0.0;
    IREE_RETURN_IF_ERROR(
        loom_serve_realtime_parse_double(value, "reference_max_seconds", &d));
    const double kMaxReferenceSeconds = 60.0;
    if (!isfinite(d) || d <= 0.0 || d > kMaxReferenceSeconds ||
        !isfinite((float)d) || (float)d <= 0.0f) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "realtime option 'reference_max_seconds' must be finite in (0, 60]");
    }
    cfg->reference_max_seconds = (float)d;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("eop_bias"))) {
    if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "realtime option 'eop_bias' must be numeric");
    }
    double d = 0.0;
    IREE_RETURN_IF_ERROR(
        loom_serve_realtime_parse_double(value, "eop_bias", &d));
    cfg->eop_bias = (float)d;
    return iree_ok_status();
  }
  if (iree_string_view_equal(key, IREE_SV("flow_conditioning"))) {
    if (type != IREE_JSON_VALUE_TYPE_ARRAY) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "realtime option 'flow_conditioning' must be a 4-number array");
    }
    loom_serve_realtime_flow_parse_t parsed = {{0}, 0};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        value, loom_serve_realtime_flow_visit, &parsed));
    if (parsed.count != 4) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "realtime option 'flow_conditioning' requires exactly 4 numbers");
    }
    memcpy(cfg->flow_conditioning, parsed.values, sizeof(cfg->flow_conditioning));
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown realtime option '%.*s'", (int)key.size,
                          key.data);
}

static iree_status_t loom_serve_realtime_parse_options_object(
    iree_string_view_t base, iree_string_view_t json,
    loom_serve_realtime_resolved_config_t* config) {
  iree_string_view_t trimmed = iree_string_view_trim(json);
  if (!trimmed.size) return iree_ok_status();
  if (trimmed.data[0] != '{') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime options must be a JSON object");
  }
  loom_serve_realtime_options_parse_t ctx = {.base = base, .config = config};
  return iree_json_enumerate_object_typed(
      trimmed, loom_serve_realtime_options_visit, &ctx);
}

static iree_status_t loom_serve_realtime_validate_spec(
    const loom_serve_realtime_runtime_paths_t* paths,
    const loom_serve_realtime_runtime_spec_t* spec) {
  if (!paths->commands.size || !paths->pack.size || !paths->weights.size ||
      !paths->safetensors.size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime compiled deployment requires options: commands, pack, "
        "weights, and safetensors (or explicit loopback:true for testing)");
  }
  if (!spec->encode_symbol.size || !spec->lm_symbol.size ||
      !spec->flow_symbol.size || !spec->decode_symbol.size ||
      !spec->embed_tensor.size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime compiled deployment requires encode_symbol, lm_symbol, "
        "flow_symbol, decode_symbol, and embed_tensor");
  }
  if (spec->sample_rate < LOOM_SERVE_REALTIME_MIN_SAMPLE_RATE ||
      spec->sample_rate > LOOM_SERVE_REALTIME_MAX_SAMPLE_RATE ||
      spec->frame_samples == 0 ||
      spec->frame_samples > LOOM_SERVE_REALTIME_MAX_FRAME_SAMPLES ||
      spec->max_sessions == 0 ||
      spec->max_sessions > LOOM_SERVE_REALTIME_HARD_MAX_SESSIONS ||
      spec->context_capacity == 0 || spec->vocab_size == 0 ||
      spec->hidden_size == 0 || spec->latent_size == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime compiled deployment has missing or out-of-range geometry");
  }
  if (spec->gdn_state_bytes == 0 || spec->gdn_conv_bytes == 0 ||
      spec->kv_cache_bytes == 0 || spec->enc_state_bytes == 0 ||
      spec->dec_state_bytes == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime compiled deployment requires positive state byte extents "
        "(gdn_state_bytes, gdn_conv_bytes, kv_cache_bytes, enc_state_bytes, "
        "dec_state_bytes)");
  }
  if (spec->pad_token_id < 0 ||
      (uint32_t)spec->pad_token_id >= spec->vocab_size ||
      spec->eop_token_id < 0 ||
      (uint32_t)spec->eop_token_id >= spec->vocab_size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime compiled deployment requires pad_token_id and eop_token_id "
        "within [0, vocab_size)");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_realtime_runtime_resolve_config(
    const loom_runtime_sources_t* sources, iree_string_view_t options_json,
    loom_serve_realtime_resolved_config_t* out_config) {
  memset(out_config, 0, sizeof(*out_config));
  const loom_serve_realtime_runtime_spec_t def =
      loom_serve_realtime_runtime_spec_default();
  out_config->sample_rate = def.sample_rate;
  out_config->frame_samples = def.frame_samples;
  out_config->max_sessions = def.max_sessions;
  out_config->context_capacity = def.context_capacity;
  out_config->pad_token_id = def.pad_token_id;
  out_config->eop_token_id = def.eop_token_id;
  memcpy(out_config->flow_conditioning, def.flow_conditioning,
         sizeof(out_config->flow_conditioning));
  out_config->temperature = def.temperature;
  out_config->eop_bias = def.eop_bias;
  out_config->reference_max_seconds = def.reference_max_seconds;

  const iree_string_view_t base =
      sources ? sources->base_directory : iree_string_view_empty();

  // 1. Resolve declared assets and options from a model card when present.
  if (sources && sources->card) {
    const loom_model_selection_t* sel =
        loom_model_card_selection(sources->card);
    if (sel) {
      IREE_RETURN_IF_ERROR(loom_serve_realtime_parse_options_object(
          base, sel->options, out_config));
      for (iree_host_size_t i = 0; i < sel->inputs.count; ++i) {
        iree_string_view_t p = sel->inputs.values[i].file.path;
        if (!out_config->weights_buf[0] &&
            iree_string_view_ends_with(p, IREE_SV(".loom"))) {
          IREE_RETURN_IF_ERROR(loom_serve_realtime_join_path(
              base, p, out_config->weights_buf, sizeof(out_config->weights_buf),
              "weights"));
        }
      }
      for (iree_host_size_t i = 0; i < sel->parameter_count; ++i) {
        const loom_model_parameter_t* param = &sel->parameters[i];
        for (iree_host_size_t j = 0; j < param->files.count; ++j) {
          if (!out_config->safetensors_buf[0] &&
              iree_string_view_equal(param->files.values[j].format,
                                     IREE_SV("safetensors"))) {
            IREE_RETURN_IF_ERROR(loom_serve_realtime_join_path(
                base, param->files.values[j].path, out_config->safetensors_buf,
                sizeof(out_config->safetensors_buf), "safetensors"));
          }
        }
      }
      if (!out_config->tokenizer_buf[0] && sel->tokenizer_count > 0 &&
          sel->tokenizers[0].file.path.size) {
        IREE_RETURN_IF_ERROR(loom_serve_realtime_join_path(
            base, sel->tokenizers[0].file.path, out_config->tokenizer_buf,
            sizeof(out_config->tokenizer_buf), "tokenizer"));
      }
    }
  }

  // 2. Apply explicit deployment options JSON overrides.
  IREE_RETURN_IF_ERROR(
      loom_serve_realtime_parse_options_object(base, options_json, out_config));

  if (out_config->loopback) {
    return iree_ok_status();
  }
  loom_serve_realtime_runtime_paths_t paths;
  loom_serve_realtime_runtime_spec_t spec;
  loom_serve_realtime_resolved_config_views(out_config, &paths, &spec);
  return loom_serve_realtime_validate_spec(&paths, &spec);
}

static uint16_t loom_serve_realtime_read_u16_le(const uint8_t* p) {
  return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t loom_serve_realtime_read_u32_le(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

// Loads a mono PCM16 or IEEE F32 RIFF/WAVE file into zero-padded frames of
// |frame_samples| floats (up to |max_seconds|) and reports the quietest whole
// frame index for room-tone conditioning.
static iree_status_t loom_serve_realtime_load_wav_mono_f32(
    iree_string_view_t path, uint32_t expected_sample_rate,
    uint32_t frame_samples, float max_seconds, iree_allocator_t host_allocator,
    float** out_samples, uint32_t* out_frame_count,
    uint32_t* out_room_tone_index) {
  *out_samples = NULL;
  *out_frame_count = 0;
  *out_room_tone_index = 0;
  iree_io_file_contents_t* contents = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_read(path, host_allocator, &contents));

  const uint8_t* base = contents->const_buffer.data;
  const uint64_t file_size = (uint64_t)contents->const_buffer.data_length;
  iree_status_t status = iree_ok_status();
  bool have_fmt = false;
  bool have_data = false;
  uint16_t audio_fmt = 0;
  uint16_t channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;
  const uint8_t* pcm_data = NULL;
  uint32_t pcm_bytes = 0;

  if (file_size < 12 || memcmp(base, "RIFF", 4) != 0 ||
      memcmp(base + 8, "WAVE", 4) != 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "reference_wav is not a RIFF/WAVE file");
  } else {
    uint64_t off = 12;
    while (off + 8 <= file_size) {
      const uint8_t* hdr = base + off;
      const uint32_t sz = loom_serve_realtime_read_u32_le(hdr + 4);
      off += 8;
      if (off + sz > file_size) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "reference_wav chunk exceeds file size");
        break;
      }
      if (memcmp(hdr, "fmt ", 4) == 0) {
        if (have_fmt) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "reference_wav contains duplicate fmt chunk");
          break;
        }
        if (sz < 16) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "reference_wav fmt chunk is truncated");
          break;
        }
        audio_fmt = loom_serve_realtime_read_u16_le(base + off);
        channels = loom_serve_realtime_read_u16_le(base + off + 2);
        sample_rate = loom_serve_realtime_read_u32_le(base + off + 4);
        bits_per_sample = loom_serve_realtime_read_u16_le(base + off + 14);
        have_fmt = true;
      } else if (memcmp(hdr, "data", 4) == 0) {
        if (have_data) {
          status = iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "reference_wav contains duplicate data chunk");
          break;
        }
        pcm_data = base + off;
        pcm_bytes = sz;
        have_data = true;
      }
      off += (uint64_t)sz + (sz & 1u);
    }
  }

  if (iree_status_is_ok(status)) {
    const bool valid_pcm16 = (audio_fmt == 1 && bits_per_sample == 16);
    const bool valid_f32 = (audio_fmt == 3 && bits_per_sample == 32);
    if (!have_fmt || !have_data || channels != 1 ||
        sample_rate != expected_sample_rate || (!valid_pcm16 && !valid_f32)) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "reference_wav must be mono %u Hz PCM16 or F32 WAV",
          expected_sample_rate);
    }
  }

  if (iree_status_is_ok(status)) {
    const uint32_t bytes_per_sample = bits_per_sample / 8u;
    uint32_t total_samples = pcm_bytes / bytes_per_sample;
    if ((pcm_bytes % bytes_per_sample) != 0) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "reference_wav has a partial PCM sample frame");
    } else if (total_samples == 0) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "reference_wav contains no audio samples");
    } else {
      if (!isfinite(max_seconds) || max_seconds <= 0.0f ||
          max_seconds > 60.0f) {
        max_seconds = 60.0f;
      }
      const double max_frames_d =
          ((double)max_seconds * (double)expected_sample_rate) /
          (double)frame_samples;
      const double max_safe_frames = (double)(UINT32_MAX / frame_samples);
      uint32_t max_frames =
          max_frames_d >= max_safe_frames
              ? (uint32_t)max_safe_frames
              : (uint32_t)max_frames_d;
      if (max_frames == 0) {
        max_frames = 1;
      }
      const uint32_t max_samples = max_frames * frame_samples;
      uint32_t start_sample = 0;
      if (total_samples > max_samples) {
        start_sample = total_samples - max_samples;
        total_samples = max_samples;
      }
      const uint32_t frames =
          (total_samples + frame_samples - 1u) / frame_samples;
      const uint64_t padded_samples = (uint64_t)frames * (uint64_t)frame_samples;
      float* samples = NULL;
      status = iree_allocator_malloc(
          host_allocator, (iree_host_size_t)(padded_samples * sizeof(float)),
          (void**)&samples);
      if (iree_status_is_ok(status)) {
        memset(samples, 0, (size_t)(padded_samples * sizeof(float)));
        if (audio_fmt == 1) {
          for (uint32_t i = 0; i < total_samples; ++i) {
            const uint16_t raw = loom_serve_realtime_read_u16_le(
                pcm_data + (size_t)(start_sample + i) * 2u);
            samples[i] = (float)((int16_t)raw) * (1.0f / 32768.0f);
          }
        } else {
          for (uint32_t i = 0; i < total_samples; ++i) {
            float v = 0.0f;
            memcpy(&v, pcm_data + (size_t)(start_sample + i) * 4u, sizeof(v));
            samples[i] = isfinite(v) ? v : 0.0f;
          }
        }
        const uint32_t whole_frames = total_samples / frame_samples;
        uint32_t quiet_idx = 0;
        double min_energy = 1e30;
        for (uint32_t f = 0; f < whole_frames; ++f) {
          double e = 0.0;
          const float* fp = samples + (size_t)f * frame_samples;
          for (uint32_t i = 0; i < frame_samples; ++i) {
            e += (double)fp[i] * (double)fp[i];
          }
          if (e < min_energy) {
            min_energy = e;
            quiet_idx = f;
          }
        }
        *out_samples = samples;
        *out_frame_count = frames;
        *out_room_tone_index = quiet_idx;
      }
    }
  }

  iree_io_file_contents_free(contents);
  return status;
}

static void loom_serve_realtime_release_buf(
    loom_runtime_execution_t* execution, iree_hal_buffer_t** buffer);

static iree_status_t loom_serve_realtime_load_tokenizer_file(
    iree_string_view_t path, iree_allocator_t host_allocator,
    iree_tokenizer_t** out_tokenizer) {
  *out_tokenizer = NULL;
  iree_io_file_contents_t* contents = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_read(path, host_allocator, &contents));
  iree_string_view_t json = iree_make_string_view(
      (const char*)contents->const_buffer.data,
      contents->const_buffer.data_length);
  iree_status_t status =
      iree_tokenizer_from_huggingface_json(json, host_allocator, out_tokenizer);
  iree_io_file_contents_free(contents);
  return status;
}

typedef struct loom_serve_realtime_u64_pair_t {
  uint64_t values[2];
  iree_host_size_t count;
} loom_serve_realtime_u64_pair_t;

static iree_status_t loom_serve_realtime_u64_pair_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)index;
  loom_serve_realtime_u64_pair_t* pair = user_data;
  if (pair->count >= 2 || type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected 2-element integer array in safetensors");
  }
  return iree_json_parse_uint64(value, &pair->values[pair->count++]);
}

iree_status_t loom_serve_realtime_safetensors_find_bf16_table(
    iree_const_byte_span_t file_bytes, iree_string_view_t tensor_name,
    uint32_t vocab_size, uint32_t hidden_size,
    const uint8_t** out_table_bytes) {
  *out_table_bytes = NULL;
  if (!tensor_name.size || vocab_size == 0 || hidden_size == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid embedding table dimensions");
  }
  const uint8_t* base = file_bytes.data;
  const uint64_t file_size = (uint64_t)file_bytes.data_length;
  if (file_size < 16) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "safetensors file is too small");
  }
  uint64_t header_len = 0;
  memcpy(&header_len, base, sizeof(header_len));
  if (header_len == 0 || header_len > file_size - 8) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid safetensors header length");
  }
  const uint64_t data_base = 8 + header_len;
  const uint64_t data_size = file_size - data_base;
  iree_string_view_t header_json =
      iree_make_string_view((const char*)(base + 8), (iree_host_size_t)header_len);

  iree_string_view_t tensor_obj = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(header_json, tensor_name, &tensor_obj));

  iree_string_view_t dtype_val = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(tensor_obj, IREE_SV("dtype"), &dtype_val));
  if (!iree_string_view_equal(dtype_val, IREE_SV("BF16"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "embedding tensor '%.*s' dtype must be BF16, got '%.*s'",
                            (int)tensor_name.size, tensor_name.data,
                            (int)dtype_val.size, dtype_val.data);
  }

  iree_string_view_t shape_arr = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(tensor_obj, IREE_SV("shape"), &shape_arr));
  loom_serve_realtime_u64_pair_t shape = {{0, 0}, 0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      shape_arr, loom_serve_realtime_u64_pair_visit, &shape));
  if (shape.count != 2 || shape.values[0] != vocab_size ||
      shape.values[1] != hidden_size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "embedding tensor '%.*s' shape mismatch (expected [%u, %u])",
        (int)tensor_name.size, tensor_name.data, vocab_size, hidden_size);
  }

  iree_string_view_t offsets_arr = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_json_lookup_object_value(
      tensor_obj, IREE_SV("data_offsets"), &offsets_arr));
  loom_serve_realtime_u64_pair_t offsets = {{0, 0}, 0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      offsets_arr, loom_serve_realtime_u64_pair_visit, &offsets));
  const uint64_t expected_bytes =
      (uint64_t)vocab_size * (uint64_t)hidden_size * 2ULL;
  if (offsets.count != 2 || offsets.values[0] > offsets.values[1] ||
      offsets.values[1] > data_size ||
      (offsets.values[1] - offsets.values[0]) != expected_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "embedding tensor '%.*s' data_offsets out of bounds or size mismatch",
        (int)tensor_name.size, tensor_name.data);
  }
  *out_table_bytes = base + data_base + offsets.values[0];
  return iree_ok_status();
}

typedef struct loom_serve_realtime_storage_wait_t {
  iree_notification_t notification;
  iree_atomic_int32_t woken;
} loom_serve_realtime_storage_wait_t;

static void loom_serve_realtime_storage_wake(void* user_data) {
  loom_serve_realtime_storage_wait_t* wait = user_data;
  iree_atomic_store(&wait->woken, 1, iree_memory_order_release);
  iree_notification_post(&wait->notification, IREE_ALL_WAITERS);
}

static bool loom_serve_realtime_storage_is_woken(void* user_data) {
  loom_serve_realtime_storage_wait_t* wait = user_data;
  return iree_atomic_exchange(&wait->woken, 0, iree_memory_order_acq_rel) != 0;
}

static iree_hal_buffer_binding_t loom_serve_realtime_bind(
    iree_hal_buffer_t* buffer, uint64_t bytes) {
  return (iree_hal_buffer_binding_t){
      .buffer = buffer, .offset = 0, .length = bytes};
}

static iree_status_t loom_serve_realtime_alloc_buffer(
    loom_runtime_execution_t* execution, uint64_t bytes, uint64_t align,
    iree_hal_buffer_t** out_buffer) {
  iree_hal_pool_reservation_request_t request = {
      .allocation_size = bytes,
      .min_alignment = align,
  };
  return loom_runtime_execution_alloca(execution, 1, &request, out_buffer);
}

static iree_status_t loom_serve_realtime_upload_buffer(
    loom_runtime_execution_t* execution, iree_hal_buffer_t* buffer,
    const void* src, uint64_t bytes, uint64_t* out_signal) {
  iree_hal_transfer_region_t region = {
      .row_length = bytes, .row_count = 1, .slice_count = 1};
  if (bytes <= 65536u) {
    iree_hal_transfer_operation_t op = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
        .update = {.source_buffer = src,
                   .source_offset = 0,
                   .target_buffer = buffer,
                   .target_offset = 0,
                   .region = &region},
    };
    return loom_runtime_execution_transfer(execution, 1, &op, out_signal);
  }
  iree_hal_transfer_operation_t op = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {.source = src,
                 .target_buffer = buffer,
                 .target_offset = 0,
                 .region = &region},
  };
  return loom_runtime_execution_transfer(execution, 1, &op, out_signal);
}

// Waits for all submitted GPU work on |execution| without waiting for live
// workspace allocations to be retired (unlike loom_runtime_execution_drain).
static void loom_serve_realtime_wait_work(loom_runtime_execution_t* execution) {
  if (!execution) return;
  const loom_runtime_execution_frontier_t frontier =
      loom_runtime_execution_frontier(execution);
  if (frontier.values[0] > 0) {
    iree_status_ignore(
        loom_runtime_execution_wait(execution, frontier.values[0]));
  }
}

static iree_status_t loom_serve_realtime_download_buffer(
    loom_runtime_execution_t* execution, iree_hal_buffer_t* buffer, void* dst,
    uint64_t bytes, uint64_t* out_signal) {
  iree_hal_transfer_region_t region = {
      .row_length = bytes, .row_count = 1, .slice_count = 1};
  iree_hal_transfer_operation_t op = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {.source_buffer = buffer,
                   .source_offset = 0,
                   .target = dst,
                   .region = &region},
  };
  return loom_runtime_execution_transfer(execution, 1, &op, out_signal);
}

static iree_status_t loom_serve_realtime_fill_zero(
    loom_runtime_execution_t* execution, iree_hal_buffer_t* buffer,
    uint64_t bytes, uint64_t* out_signal) {
  static const uint32_t kZeroPattern = 0u;
  iree_hal_fill_region_t region = {
      .row_length = bytes, .row_count = 1, .slice_count = 1};
  iree_hal_transfer_operation_t op = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
      .fill = {.target_buffer = buffer,
               .target_offset = 0,
               .region = &region,
               .pattern = &kZeroPattern,
               .pattern_length = sizeof(kZeroPattern)},
  };
  return loom_runtime_execution_transfer(execution, 1, &op, out_signal);
}

static iree_status_t loom_serve_realtime_copy_buffer(
    loom_runtime_execution_t* execution, iree_hal_buffer_t* src_buffer,
    iree_hal_buffer_t* dst_buffer, uint64_t bytes, uint64_t* out_signal) {
  iree_hal_transfer_region_t region = {
      .row_length = bytes, .row_count = 1, .slice_count = 1};
  iree_hal_transfer_operation_t op = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
      .copy = {.source_buffer = src_buffer,
               .source_offset = 0,
               .target_buffer = dst_buffer,
               .target_offset = 0,
               .region = &region},
  };
  return loom_runtime_execution_transfer(execution, 1, &op, out_signal);
}

static void loom_serve_realtime_dry_push(loom_serve_realtime_session_t* s,
                                         int32_t token_id) {
  const loom_serve_realtime_runtime_t* rt = s->runtime;
  if (token_id < 0 || token_id == rt->spec.pad_token_id ||
      token_id == rt->spec.eop_token_id) {
    return;
  }
  if (s->dry_len >= LOOM_SERVE_REALTIME_DRY_HISTORY_CAP) {
    memmove(s->dry_history, s->dry_history + 1,
            (LOOM_SERVE_REALTIME_DRY_HISTORY_CAP - 1) * sizeof(int32_t));
    s->dry_len = LOOM_SERVE_REALTIME_DRY_HISTORY_CAP - 1;
  }
  s->dry_history[s->dry_len++] = token_id;
}

// Fills step_cfg_f32[69] = {eop_bias, temperature, rng_u01, force_text,
// dry_count, (token_id, penalty) * 32} matching Haru DryConfig(0.8, 1.75, 1).
static void loom_serve_realtime_dry_fill_cfg(
    const loom_serve_realtime_session_t* s, float eop_bias, float temperature,
    float rng_u01, float force_text,
    float cf[LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT]) {
  const loom_serve_realtime_runtime_t* rt = s->runtime;
  memset(cf, 0, sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT);
  cf[0] = eop_bias;
  cf[1] = temperature;
  cf[2] = rng_u01;
  cf[3] = force_text;
  if (s->dry_len < 2) return;

  const uint32_t n = s->dry_len;
  const int32_t last = s->dry_history[n - 1];
  const uint32_t min_j = (n > 1u + LOOM_SERVE_REALTIME_DRY_LOOKBACK)
                             ? (n - 1u - LOOM_SERVE_REALTIME_DRY_LOOKBACK)
                             : 0u;
  int32_t cand_tok[LOOM_SERVE_REALTIME_DRY_LOOKBACK];
  uint8_t cand_len[LOOM_SERVE_REALTIME_DRY_LOOKBACK];
  uint32_t cand_count = 0;

  for (uint32_t j = n - 1; j-- > min_j;) {
    if (s->dry_history[j] != last) continue;
    uint32_t len = 1;
    while (len < LOOM_SERVE_REALTIME_DRY_MAX_MATCH && len <= j &&
           s->dry_history[j - len] == s->dry_history[n - 1 - len]) {
      ++len;
    }
    const int32_t tok = s->dry_history[j + 1];
    if (tok < 0 || tok == rt->spec.pad_token_id ||
        tok == rt->spec.eop_token_id) {
      continue;
    }
    uint32_t found = cand_count;
    for (uint32_t c = 0; c < cand_count; ++c) {
      if (cand_tok[c] == tok) {
        found = c;
        break;
      }
    }
    if (found < cand_count) {
      if (len > cand_len[found]) cand_len[found] = (uint8_t)len;
    } else if (cand_count < LOOM_SERVE_REALTIME_DRY_LOOKBACK) {
      cand_tok[cand_count] = tok;
      cand_len[cand_count] = (uint8_t)len;
      ++cand_count;
    }
  }

  uint32_t out_n = 0;
  while (out_n < LOOM_SERVE_REALTIME_DRY_MAX_ENTRIES && out_n < cand_count) {
    uint32_t best = 0;
    uint8_t best_len = 0;
    for (uint32_t c = 0; c < cand_count; ++c) {
      if (cand_len[c] > best_len) {
        best_len = cand_len[c];
        best = c;
      }
    }
    if (best_len == 0) break;
    float pen = 0.8f * powf(1.75f, (float)(best_len - 1u));
    if (pen > 32.0f) pen = 32.0f;
    cf[5u + out_n * 2u] = (float)cand_tok[best];
    cf[6u + out_n * 2u] = pen;
    cand_len[best] = 0;
    ++out_n;
  }
  cf[4] = (float)out_n;
}

static float loom_serve_realtime_rand_u01(uint64_t* state) {
  if (*state == 0) *state = 0x9E3779B97F4A7C15ULL;
  uint64_t x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  return (float)((double)((x * 2685821657736338717ULL) >> 11) *
                 (1.0 / 9007199254740992.0));
}

static float loom_serve_realtime_rand_normal(uint64_t* state) {
  if (*state == 0) *state = 0x9E3779B97F4A7C15ULL;
  uint64_t x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  double u1 = ((double)((x * 2685821657736338717ULL) >> 11) + 0.5) *
              (1.0 / 9007199254740992.0);
  x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  double u2 = ((double)((x * 2685821657736338717ULL) >> 11) + 0.5) *
              (1.0 / 9007199254740992.0);
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

iree_status_t loom_serve_realtime_runtime_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_realtime_runtime_paths_t* paths,
    const loom_serve_realtime_runtime_spec_t* spec,
    iree_allocator_t host_allocator,
    loom_serve_realtime_runtime_t** out_runtime) {
  *out_runtime = NULL;
  if (!device || !pool || !paths || !spec) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "realtime runtime requires device, pool, paths, and spec");
  }
  IREE_RETURN_IF_ERROR(loom_serve_realtime_validate_spec(paths, spec));

  loom_serve_realtime_runtime_t* rt = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*rt), (void**)&rt));
  memset(rt, 0, sizeof(*rt));
  rt->host_allocator = host_allocator;
  rt->device = device;
  rt->pool = pool;
  rt->next_rng_seed = 1u;

  rt->spec = *spec;
  iree_status_t status = loom_serve_realtime_copy_cstr(
      spec->encode_symbol, rt->encode_sym_buf, sizeof(rt->encode_sym_buf),
      "encode_symbol");
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_copy_cstr(spec->lm_symbol, rt->lm_sym_buf,
                                           sizeof(rt->lm_sym_buf), "lm_symbol");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_copy_cstr(spec->flow_symbol, rt->flow_sym_buf,
                                           sizeof(rt->flow_sym_buf),
                                           "flow_symbol");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_copy_cstr(
        spec->decode_symbol, rt->decode_sym_buf, sizeof(rt->decode_sym_buf),
        "decode_symbol");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_copy_cstr(
        spec->embed_tensor, rt->embed_tensor_buf, sizeof(rt->embed_tensor_buf),
        "embed_tensor");
  }
  rt->spec.encode_symbol = iree_make_cstring_view(rt->encode_sym_buf);
  rt->spec.lm_symbol = iree_make_cstring_view(rt->lm_sym_buf);
  rt->spec.flow_symbol = iree_make_cstring_view(rt->flow_sym_buf);
  rt->spec.decode_symbol = iree_make_cstring_view(rt->decode_sym_buf);
  rt->spec.embed_tensor = iree_make_cstring_view(rt->embed_tensor_buf);

  rt->row_bytes = (uint64_t)rt->spec.hidden_size * 2ULL;
  rt->pcm_bytes = (uint64_t)rt->spec.frame_samples * sizeof(float);
  rt->latent_bytes = (uint64_t)rt->spec.latent_size * sizeof(float);
  rt->hidden_bytes = (uint64_t)rt->spec.hidden_size * sizeof(float);

  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, rt->spec.latent_size,
                                         sizeof(float),
                                         (void**)&rt->noise_scratch);
  }
  if (iree_status_is_ok(status) && paths->tokenizer.size) {
    status = loom_serve_realtime_load_tokenizer_file(
        paths->tokenizer, host_allocator, &rt->tokenizer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_io_file_contents_map(
        paths->safetensors, IREE_IO_FILE_ACCESS_READ, host_allocator,
        &rt->safetensors_contents);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_safetensors_find_bf16_table(
        rt->safetensors_contents->const_buffer, rt->spec.embed_tensor,
        rt->spec.vocab_size, rt->spec.hidden_size, &rt->embed_table);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_device_create_execution(device, pool, &rt->execution);
  }
  iree_string_view_t src_paths[3] = {paths->commands, paths->pack,
                                     paths->weights};
  loom_runtime_sources_t sources = {.count = 3, .values = src_paths};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_device_create_jit(device, &sources, &rt->report,
                                            &rt->jit);
  }
  iree_string_view_t stage_names[LOOM_SERVE_REALTIME_STAGE_COUNT] = {
      rt->spec.encode_symbol, rt->spec.lm_symbol, rt->spec.flow_symbol,
      rt->spec.decode_symbol};
  const uint32_t expected_rebindables[LOOM_SERVE_REALTIME_STAGE_COUNT] = {
      5u, 17u, 6u, 5u};
  const loomc_config_options_t cfg = {
      NULL, 0, {0}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
  for (int i = 0; i < LOOM_SERVE_REALTIME_STAGE_COUNT &&
                  iree_status_is_ok(status);
       ++i) {
    status =
        loom_runtime_jit_compile(rt->jit, stage_names[i], &cfg, &rt->stages[i]);
  }

  loom_serve_realtime_storage_wait_t storage_wait = {0};
  iree_notification_initialize(&storage_wait.notification);
  loom_runtime_storage_load_t storage_load = {
      .observer = {loom_serve_realtime_storage_wake, &storage_wait}};
  if (iree_status_is_ok(status)) {
    loom_runtime_weight_root_t roots[LOOM_SERVE_REALTIME_STAGE_COUNT];
    for (int i = 0; i < LOOM_SERVE_REALTIME_STAGE_COUNT &&
                    iree_status_is_ok(status);
         ++i) {
      const loom_cmd_program_t* program =
          loom_runtime_jit_stage_program(rt->stages[i]);
      if (program->parameter_roots.count < 1) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "realtime stage '%.*s' must declare at least one parameter root",
            (int)stage_names[i].size, stage_names[i].data);
        break;
      }
      if (program->requirements.rebindable_binding_count != expected_rebindables[i]) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "realtime stage '%.*s' rebindable binding count mismatch "
            "(expected %u, got %u)",
            (int)stage_names[i].size, stage_names[i].data,
            expected_rebindables[i], program->requirements.rebindable_binding_count);
        break;
      }
      loom_cmd_program_parameter_root_t root =
          loom_cmd_program_parameter_root_at(program, 0);
      roots[i] = (loom_runtime_weight_root_t){program, root,
                                              &rt->parameter_buffers[i]};
      if (program->requirements.transient.required_byte_length >
          rt->transient_bytes) {
        rt->transient_bytes =
            program->requirements.transient.required_byte_length;
      }
    }
    if (rt->transient_bytes < 256) rt->transient_bytes = 256;
    if (iree_status_is_ok(status)) {
      if (!loom_runtime_pool_fixed_source(pool)) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "realtime runtime requires --pool_backing=fixed");
      } else {
        loom_runtime_weight_placement_t placement = {
            .fixed = loom_runtime_pool_fixed_source(pool), .pool = NULL};
        status = loom_runtime_weights_allocate(
            loom_runtime_device_handle(device),
            loom_runtime_device_transfer_queue(device),
            loom_runtime_device_dispatch_queue(device), placement,
            &storage_load.bindings, loom_runtime_pool_workspace(pool), 0,
            LOOM_SERVE_REALTIME_STAGE_COUNT, roots, host_allocator,
            &rt->weights);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    loom_model_file_t st_file = {.path = paths->safetensors,
                                 .format = IREE_SV("safetensors")};
    loom_model_file_list_t st_list = {.count = 1, .values = &st_file};
    uint32_t ord0 = 0;
    status = loom_runtime_parameter_sources_create(
        NULL, &sources, 1, &st_list, host_allocator, &rt->parameter_sources);
    if (iree_status_is_ok(status)) {
      loom_runtime_preparation_parameter_t pparam = {
          .binding = 0,
          .source_count = 1,
          .sources = &st_list,
          .policy = paths->weights,
          .source_ordinals = &ord0,
      };
      status = loom_runtime_weights_prepare(
          rt->weights, loom_runtime_device_host(device), rt->jit,
          loom_runtime_device_command_mode(device), &sources, &pparam,
          rt->parameter_sources);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_storage_load_acquire_fixed(
        &storage_load, loom_runtime_device_allocation_group(device),
        host_allocator);
  }
  if (iree_status_is_ok(status)) {
    iree_status_t load_status = iree_ok_status();
    while (!loom_runtime_storage_load_advance(&storage_load, &load_status)) {
      iree_notification_await(&storage_wait.notification,
                              loom_serve_realtime_storage_is_woken,
                              &storage_wait, iree_make_timeout_ms(10));
    }
    status = load_status;
  }
  iree_notification_deinitialize(&storage_wait.notification);

  if (iree_status_is_ok(status)) {
    status = loom_runtime_weights_activate(rt->weights);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_weights_await(rt->weights);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_weights_import_readiness(rt->weights, rt->execution);
  }
  for (int i = 0; i < LOOM_SERVE_REALTIME_STAGE_COUNT &&
                  iree_status_is_ok(status);
       ++i) {
    iree_hal_buffer_t* fixed_list[1] = {rt->parameter_buffers[i]};
    status = loom_runtime_jit_stage_record(
        rt->stages[i],
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        loom_runtime_device_command_mode(device), NULL, fixed_list,
        &rt->commands[i]);
  }

  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(
        rt->execution, rt->transient_bytes, 256, &rt->transient_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->row_bytes, 256,
                                              &rt->pad_embed);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->row_bytes, 256,
                                              &rt->eop_embed);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, 16, 256,
                                              &rt->step_cfg_i32);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(
        rt->execution,
        sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT, 256,
        &rt->step_cfg_f32);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, 16, 256,
                                              &rt->flow_cfg);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->latent_bytes,
                                              256, &rt->noise_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, 4, 256,
                                              &rt->output_token);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, 8, 256,
                                              &rt->output_stream_logits);
  }
  if (iree_status_is_ok(status)) {
    uint64_t signal = 0;
    status = loom_serve_realtime_upload_buffer(
        rt->execution, rt->pad_embed,
        rt->embed_table + (uint64_t)rt->spec.pad_token_id * rt->row_bytes,
        rt->row_bytes, &signal);
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_upload_buffer(
          rt->execution, rt->eop_embed,
          rt->embed_table + (uint64_t)rt->spec.eop_token_id * rt->row_bytes,
          rt->row_bytes, &signal);
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_execution_wait(rt->execution, signal);
    }
  }

  // Optional startup encoding of a mono reference voice clip into raw latents.
  if (iree_status_is_ok(status) && paths->reference_wav.size > 0) {
    float* ref_pcm = NULL;
    uint32_t ref_frames = 0;
    uint32_t room_tone_idx = 0;
    status = loom_serve_realtime_load_wav_mono_f32(
        paths->reference_wav, rt->spec.sample_rate, rt->spec.frame_samples,
        rt->spec.reference_max_seconds, host_allocator, &ref_pcm, &ref_frames,
        &room_tone_idx);
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc(
          host_allocator,
          (iree_host_size_t)((uint64_t)ref_frames * rt->latent_bytes),
          (void**)&rt->ref_latents);
    }
    iree_hal_buffer_t* pcm_tmp = NULL;
    iree_hal_buffer_t* lat_tmp = NULL;
    iree_hal_buffer_t* enc_tmp[2] = {NULL, NULL};
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_alloc_buffer(rt->execution, rt->pcm_bytes,
                                                256, &pcm_tmp);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_alloc_buffer(rt->execution, rt->latent_bytes,
                                                256, &lat_tmp);
    }
    for (int i = 0; i < 2 && iree_status_is_ok(status); ++i) {
      status = loom_serve_realtime_alloc_buffer(
          rt->execution, rt->spec.enc_state_bytes, 256, &enc_tmp[i]);
    }
    uint64_t signal = 0;
    for (int i = 0; i < 2 && iree_status_is_ok(status); ++i) {
      status = loom_serve_realtime_fill_zero(
          rt->execution, enc_tmp[i], rt->spec.enc_state_bytes, &signal);
    }
    for (uint32_t f = 0; f < ref_frames && iree_status_is_ok(status); ++f) {
      const int ep = (int)(f & 1u);
      const int eq = 1 - ep;
      status = loom_serve_realtime_upload_buffer(
          rt->execution, pcm_tmp,
          ref_pcm + (size_t)f * rt->spec.frame_samples, rt->pcm_bytes, &signal);
      if (iree_status_is_ok(status)) {
        iree_hal_buffer_binding_t enc_bindings[5] = {
            loom_serve_realtime_bind(pcm_tmp, rt->pcm_bytes),
            loom_serve_realtime_bind(enc_tmp[ep], rt->spec.enc_state_bytes),
            loom_serve_realtime_bind(enc_tmp[eq], rt->spec.enc_state_bytes),
            loom_serve_realtime_bind(lat_tmp, rt->latent_bytes),
            loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
        };
        iree_hal_buffer_binding_table_t enc_bt = {5, enc_bindings};
        status = loom_runtime_execution_execute(
            rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_ENCODE],
            enc_bt, &signal);
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_realtime_download_buffer(
            rt->execution, lat_tmp,
            rt->ref_latents + (size_t)f * rt->spec.latent_size,
            rt->latent_bytes, &signal);
      }
    }
    if (iree_status_is_ok(status) && signal != 0) {
      status = loom_runtime_execution_wait(rt->execution, signal);
    }
    loom_serve_realtime_wait_work(rt->execution);
    loom_serve_realtime_release_buf(rt->execution, &enc_tmp[0]);
    loom_serve_realtime_release_buf(rt->execution, &enc_tmp[1]);
    loom_serve_realtime_release_buf(rt->execution, &lat_tmp);
    loom_serve_realtime_release_buf(rt->execution, &pcm_tmp);
    loom_serve_realtime_wait_work(rt->execution);
    iree_allocator_free(host_allocator, ref_pcm);
    if (iree_status_is_ok(status)) {
      rt->ref_frame_count = ref_frames;
      rt->room_tone_index = room_tone_idx;
    }
  }

  if (!iree_status_is_ok(status)) {
    loom_serve_realtime_runtime_free(rt);
    return status;
  }
  *out_runtime = rt;
  return iree_ok_status();
}

const loom_runtime_compilation_report_t* loom_serve_realtime_runtime_report(
    const loom_serve_realtime_runtime_t* runtime) {
  return runtime ? &runtime->report : NULL;
}

const iree_tokenizer_t* loom_serve_realtime_runtime_tokenizer(
    const loom_serve_realtime_runtime_t* runtime) {
  return runtime ? runtime->tokenizer : NULL;
}

void loom_serve_realtime_runtime_free(loom_serve_realtime_runtime_t* rt) {
  if (!rt) return;
  loom_serve_realtime_wait_work(rt->execution);
  for (int i = 0; i < LOOM_SERVE_REALTIME_STAGE_COUNT; ++i) {
    iree_hal_command_buffer_release(rt->commands[i]);
    rt->commands[i] = NULL;
  }
  for (int i = 0; i < LOOM_SERVE_REALTIME_STAGE_COUNT; ++i) {
    iree_hal_buffer_release(rt->parameter_buffers[i]);
    rt->parameter_buffers[i] = NULL;
  }
  iree_hal_buffer_release(rt->transient_buffer);
  iree_hal_buffer_release(rt->pad_embed);
  iree_hal_buffer_release(rt->eop_embed);
  iree_hal_buffer_release(rt->step_cfg_i32);
  iree_hal_buffer_release(rt->step_cfg_f32);
  iree_hal_buffer_release(rt->flow_cfg);
  iree_hal_buffer_release(rt->noise_buffer);
  iree_hal_buffer_release(rt->output_token);
  iree_hal_buffer_release(rt->output_stream_logits);
  iree_hal_buffer_release(rt->silence_latent);
  // Drain only after all workspace buffer views have been released.
  if (rt->execution) {
    iree_status_ignore(loom_runtime_execution_drain(rt->execution));
  }
  if (rt->weights) {
    iree_status_ignore(loom_runtime_weights_await_retirement(rt->weights));
    iree_status_ignore(loom_runtime_weights_free(rt->weights));
    rt->weights = NULL;
  }
  for (int i = 0; i < LOOM_SERVE_REALTIME_STAGE_COUNT; ++i) {
    if (rt->stages[i]) loom_runtime_jit_stage_free(rt->stages[i]);
    rt->stages[i] = NULL;
  }
  if (rt->parameter_sources) {
    loom_runtime_parameter_sources_release(rt->parameter_sources);
    rt->parameter_sources = NULL;
  }
  if (rt->execution) {
    loom_runtime_execution_release(rt->execution);
    rt->execution = NULL;
  }
  if (rt->jit) {
    loom_runtime_jit_release(rt->jit);
    rt->jit = NULL;
  }
  if (rt->tokenizer) {
    iree_tokenizer_free(rt->tokenizer);
    rt->tokenizer = NULL;
  }
  if (rt->safetensors_contents) {
    iree_io_file_contents_free(rt->safetensors_contents);
    rt->safetensors_contents = NULL;
  }
  iree_allocator_free(rt->host_allocator, rt->ref_latents);
  iree_allocator_free(rt->host_allocator, rt->noise_scratch);
  iree_allocator_free(rt->host_allocator, rt);
}

static void loom_serve_realtime_release_buf(
    loom_runtime_execution_t* execution, iree_hal_buffer_t** buffer) {
  if (!*buffer) return;
  if (execution) {
    uint64_t signal = 0;
    iree_status_ignore(
        loom_runtime_execution_dealloca(execution, *buffer, &signal));
  }
  iree_hal_buffer_release(*buffer);
  *buffer = NULL;
}

static void loom_serve_realtime_session_release_buffers(
    loom_serve_realtime_session_t* session) {
  loom_runtime_execution_t* exec =
      session->runtime ? session->runtime->execution : NULL;
  for (int i = 0; i < 2; ++i) {
    loom_serve_realtime_release_buf(exec, &session->gdn_state[i]);
    loom_serve_realtime_release_buf(exec, &session->gdn_conv[i]);
    loom_serve_realtime_release_buf(exec, &session->encoder_state[i]);
    loom_serve_realtime_release_buf(exec, &session->decoder_state[i]);
  }
  loom_serve_realtime_release_buf(exec, &session->k_cache);
  loom_serve_realtime_release_buf(exec, &session->v_cache);
  loom_serve_realtime_release_buf(exec, &session->pcm_in);
  loom_serve_realtime_release_buf(exec, &session->pcm_out);
  loom_serve_realtime_release_buf(exec, &session->user_latent);
  loom_serve_realtime_release_buf(exec, &session->model_latent);
  loom_serve_realtime_release_buf(exec, &session->next_latent);
  loom_serve_realtime_release_buf(exec, &session->hidden);
  loom_serve_realtime_release_buf(exec, &session->token_embed);
  loom_serve_realtime_wait_work(exec);
}

static iree_status_t loom_serve_realtime_session_reset(
    void* session_data, const int32_t* prompt_tokens,
    iree_host_size_t prompt_count) {
  loom_serve_realtime_session_t* s = session_data;
  loom_serve_realtime_runtime_t* rt = s->runtime;
  if (prompt_count + (iree_host_size_t)rt->ref_frame_count >
      rt->spec.context_capacity) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prompt_tokens (%" PRIhsz
                            ") + reference frames (%u) exceeds "
                            "context_capacity %u",
                            prompt_count, rt->ref_frame_count,
                            rt->spec.context_capacity);
  }
  for (iree_host_size_t k = 0; k < prompt_count; ++k) {
    if (prompt_tokens[k] < 0 ||
        (uint32_t)prompt_tokens[k] >= rt->spec.vocab_size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "prompt token %d out of vocab range [0, %u)",
                              prompt_tokens[k], rt->spec.vocab_size);
    }
  }

  s->frame_pos = 0;
  s->prev_token = rt->spec.pad_token_id;
  s->has_model = false;
  s->dry_len = 0;
  s->rng_state =
      0x9E3779B97F4A7C15ULL * (rt->next_rng_seed++ | 1ULL);

  uint64_t signal = 0;
  static const uint32_t kZeroPattern = 0u;
  const iree_hal_fill_region_t fill_regions[12] = {
      {.row_length = rt->spec.gdn_state_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.gdn_state_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.gdn_conv_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.gdn_conv_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.enc_state_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.enc_state_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.dec_state_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.dec_state_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.kv_cache_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->spec.kv_cache_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->latent_bytes, .row_count = 1, .slice_count = 1},
      {.row_length = rt->latent_bytes, .row_count = 1, .slice_count = 1},
  };
  iree_hal_buffer_t* const fill_targets[12] = {
      s->gdn_state[0],     s->gdn_state[1],     s->gdn_conv[0],
      s->gdn_conv[1],      s->encoder_state[0], s->encoder_state[1],
      s->decoder_state[0], s->decoder_state[1], s->k_cache,
      s->v_cache,          s->user_latent,      s->model_latent,
  };
  iree_hal_transfer_operation_t fill_ops[12];
  for (int i = 0; i < 12; ++i) {
    fill_ops[i] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill = {.target_buffer = fill_targets[i],
                 .target_offset = 0,
                 .region = &fill_regions[i],
                 .pattern = &kZeroPattern,
                 .pattern_length = sizeof(kZeroPattern)},
    };
  }
  iree_status_t status =
      loom_runtime_execution_transfer(rt->execution, 12, fill_ops, &signal);

  int32_t out_tok = rt->spec.pad_token_id;
  bool run_opening_flow = false;
  bool computed_silence_latent = false;
  const iree_host_size_t total_steps =
      prompt_count + (iree_host_size_t)rt->ref_frame_count;
  if (iree_status_is_ok(status) && total_steps > 0) {
    // Split prompt_tokens into [card (text only)] + [grid (trailing PAD/EOP)].
    iree_host_size_t grid_start = prompt_count;
    while (prompt_tokens && grid_start > 0 &&
           (prompt_tokens[grid_start - 1] == rt->spec.pad_token_id ||
            prompt_tokens[grid_start - 1] == rt->spec.eop_token_id)) {
      --grid_start;
    }
    const iree_host_size_t card_len = grid_start;
    const iree_host_size_t grid_len = prompt_count - grid_start;
    const uint32_t ref_len = rt->ref_frame_count;
    const iree_hal_transfer_region_t ci_region = {
        .row_length = 16, .row_count = 1, .slice_count = 1};
    const iree_hal_transfer_region_t cf_region = {
        .row_length = sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT,
        .row_count = 1,
        .slice_count = 1};
    const iree_hal_transfer_region_t lat_region = {
        .row_length = rt->latent_bytes, .row_count = 1, .slice_count = 1};

    if (total_steps > 1) {
      float cf_prefill[LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT] = {0};
      status = loom_serve_realtime_upload_buffer(
          rt->execution, rt->step_cfg_f32, cf_prefill, sizeof(cf_prefill),
          &signal);
    }

    // 1. System card tokens (no audio on either channel).
    // Note: each step currently invokes STAGE_LM (haru_lm_step), which also
    // runs lm_head (675 MB Q8-32) and unused audio_proj kernels on non-final
    // tokens. Eliminating that requires a dedicated LM prefill / batched GEMM
    // symbol from the model program; here we batch all per-step host updates
    // into a single queue transfer submission.
    for (iree_host_size_t k = 0; k < card_len && iree_status_is_ok(status);
         ++k) {
      const int p = (int)(s->frame_pos & 1u);
      const int q = 1 - p;
      const bool is_last = (k + 1 == card_len && ref_len == 0 && grid_len == 0);
      int32_t ci[4] = {(int32_t)s->frame_pos, (int32_t)(s->frame_pos + 1u), 0,
                       0};
      const uint8_t* tok_row =
          rt->embed_table + (uint64_t)prompt_tokens[k] * rt->row_bytes;
      float cf_last[LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT];
      iree_hal_transfer_operation_t up_ops[3];
      iree_host_size_t up_count = 0;
      up_ops[up_count++] = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
          .update = {.source_buffer = ci,
                     .target_buffer = rt->step_cfg_i32,
                     .region = &ci_region},
      };
      if (is_last) {
        loom_serve_realtime_dry_fill_cfg(
            s, rt->spec.eop_bias, rt->spec.temperature,
            loom_serve_realtime_rand_u01(&s->rng_state), 0.0f, cf_last);
        up_ops[up_count++] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
            .update = {.source_buffer = cf_last,
                       .target_buffer = rt->step_cfg_f32,
                       .region = &cf_region},
        };
      }
      status = loom_runtime_execution_transfer(rt->execution, up_count, up_ops,
                                               &signal);
      if (iree_status_is_ok(status)) {
        status = loom_serve_realtime_upload_buffer(
            rt->execution, s->token_embed, tok_row, rt->row_bytes, &signal);
      }
      if (iree_status_is_ok(status)) {
        iree_hal_buffer_binding_t lm_bindings[17] = {
            loom_serve_realtime_bind(rt->step_cfg_i32, 16),
            loom_serve_realtime_bind(
                rt->step_cfg_f32,
                sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT),
            loom_serve_realtime_bind(s->token_embed, rt->row_bytes),
            loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
            loom_serve_realtime_bind(s->user_latent, rt->latent_bytes),
            loom_serve_realtime_bind(rt->pad_embed, rt->row_bytes),
            loom_serve_realtime_bind(rt->eop_embed, rt->row_bytes),
            loom_serve_realtime_bind(s->gdn_state[p], rt->spec.gdn_state_bytes),
            loom_serve_realtime_bind(s->gdn_state[q], rt->spec.gdn_state_bytes),
            loom_serve_realtime_bind(s->gdn_conv[p], rt->spec.gdn_conv_bytes),
            loom_serve_realtime_bind(s->gdn_conv[q], rt->spec.gdn_conv_bytes),
            loom_serve_realtime_bind(s->k_cache, rt->spec.kv_cache_bytes),
            loom_serve_realtime_bind(s->v_cache, rt->spec.kv_cache_bytes),
            loom_serve_realtime_bind(s->hidden, rt->hidden_bytes),
            loom_serve_realtime_bind(rt->output_token, 4),
            loom_serve_realtime_bind(rt->output_stream_logits, 8),
            loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
        };
        iree_hal_buffer_binding_table_t bt = {17, lm_bindings};
        status = loom_runtime_execution_execute(
            rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_LM], bt,
            &signal);
      }
      if (iree_status_is_ok(status)) s->frame_pos++;
    }

    // 2. Reference voice frames on the model channel (PAD ... PAD EOP).
    // Bind pre-uploaded rt->pad_embed / rt->eop_embed directly instead of
    // re-uploading 5120 B per reference frame, and batch remaining updates.
    for (uint32_t r = 0; r < ref_len && iree_status_is_ok(status); ++r) {
      const int p = (int)(s->frame_pos & 1u);
      const int q = 1 - p;
      const bool is_last = (r + 1 == ref_len && grid_len == 0);
      iree_hal_buffer_t* tok_buf =
          (r + 1 == ref_len) ? rt->eop_embed : rt->pad_embed;
      int32_t ci[4] = {(int32_t)s->frame_pos, (int32_t)(s->frame_pos + 1u), 1,
                       0};
      float cf_last[LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT];
      iree_hal_transfer_operation_t up_ops[3];
      iree_host_size_t up_count = 0;
      up_ops[up_count++] = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
          .update = {.source_buffer = ci,
                     .target_buffer = rt->step_cfg_i32,
                     .region = &ci_region},
      };
      if (is_last) {
        loom_serve_realtime_dry_fill_cfg(
            s, rt->spec.eop_bias, rt->spec.temperature,
            loom_serve_realtime_rand_u01(&s->rng_state), 0.0f, cf_last);
        up_ops[up_count++] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
            .update = {.source_buffer = cf_last,
                       .target_buffer = rt->step_cfg_f32,
                       .region = &cf_region},
        };
      }
      up_ops[up_count++] = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
          .update = {.source_buffer =
                         rt->ref_latents + (size_t)r * rt->spec.latent_size,
                     .target_buffer = s->model_latent,
                     .region = &lat_region},
      };
      status = loom_runtime_execution_transfer(rt->execution, up_count, up_ops,
                                               &signal);
      if (iree_status_is_ok(status)) {
        iree_hal_buffer_binding_t lm_bindings[17] = {
            loom_serve_realtime_bind(rt->step_cfg_i32, 16),
            loom_serve_realtime_bind(
                rt->step_cfg_f32,
                sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT),
            loom_serve_realtime_bind(tok_buf, rt->row_bytes),
            loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
            loom_serve_realtime_bind(s->user_latent, rt->latent_bytes),
            loom_serve_realtime_bind(rt->pad_embed, rt->row_bytes),
            loom_serve_realtime_bind(rt->eop_embed, rt->row_bytes),
            loom_serve_realtime_bind(s->gdn_state[p], rt->spec.gdn_state_bytes),
            loom_serve_realtime_bind(s->gdn_state[q], rt->spec.gdn_state_bytes),
            loom_serve_realtime_bind(s->gdn_conv[p], rt->spec.gdn_conv_bytes),
            loom_serve_realtime_bind(s->gdn_conv[q], rt->spec.gdn_conv_bytes),
            loom_serve_realtime_bind(s->k_cache, rt->spec.kv_cache_bytes),
            loom_serve_realtime_bind(s->v_cache, rt->spec.kv_cache_bytes),
            loom_serve_realtime_bind(s->hidden, rt->hidden_bytes),
            loom_serve_realtime_bind(rt->output_token, 4),
            loom_serve_realtime_bind(rt->output_stream_logits, 8),
            loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
        };
        iree_hal_buffer_binding_table_t bt = {17, lm_bindings};
        status = loom_runtime_execution_execute(
            rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_LM], bt,
            &signal);
      }
      if (iree_status_is_ok(status)) s->frame_pos++;
    }

    // 3. Optional trailing [PAD, EOP] grid: room tone on model, silence on user.
    // Cache the constant 16-frame silence_latent on device after the first
    // grid_len > 0 reset so subsequent sessions skip all 16 encode dispatches.
    if (iree_status_is_ok(status) && grid_len > 0) {
      if (!rt->has_silence_latent) {
        if (!rt->silence_latent) {
          status = loom_serve_realtime_alloc_buffer(
              rt->execution, rt->latent_bytes, 256, &rt->silence_latent);
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_realtime_fill_zero(rt->execution, s->pcm_in,
                                                 rt->pcm_bytes, &signal);
        }
        for (int sf = 0; sf < 16 && iree_status_is_ok(status); ++sf) {
          const int ep = sf & 1;
          const int eq = 1 - ep;
          iree_hal_buffer_binding_t enc_bindings[5] = {
              loom_serve_realtime_bind(s->pcm_in, rt->pcm_bytes),
              loom_serve_realtime_bind(s->encoder_state[ep],
                                       rt->spec.enc_state_bytes),
              loom_serve_realtime_bind(s->encoder_state[eq],
                                       rt->spec.enc_state_bytes),
              loom_serve_realtime_bind(s->user_latent, rt->latent_bytes),
              loom_serve_realtime_bind(rt->transient_buffer,
                                       rt->transient_bytes),
          };
          iree_hal_buffer_binding_table_t enc_bt = {5, enc_bindings};
          status = loom_runtime_execution_execute(
              rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_ENCODE],
              enc_bt, &signal);
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_realtime_copy_buffer(
              rt->execution, s->user_latent, rt->silence_latent,
              rt->latent_bytes, &signal);
        }
        for (int i = 0; i < 2 && iree_status_is_ok(status); ++i) {
          status = loom_serve_realtime_fill_zero(
              rt->execution, s->encoder_state[i], rt->spec.enc_state_bytes,
              &signal);
        }
        if (iree_status_is_ok(status)) computed_silence_latent = true;
      } else {
        status = loom_serve_realtime_copy_buffer(
            rt->execution, rt->silence_latent, s->user_latent, rt->latent_bytes,
            &signal);
      }
      if (iree_status_is_ok(status)) {
        if (ref_len > 0) {
          status = loom_serve_realtime_upload_buffer(
              rt->execution, s->model_latent,
              rt->ref_latents +
                  (size_t)rt->room_tone_index * rt->spec.latent_size,
              rt->latent_bytes, &signal);
        } else {
          status = loom_serve_realtime_copy_buffer(
              rt->execution, s->user_latent, s->model_latent, rt->latent_bytes,
              &signal);
        }
      }
    }
    for (iree_host_size_t g = 0; g < grid_len && iree_status_is_ok(status);
         ++g) {
      const iree_host_size_t k = grid_start + g;
      const int p = (int)(s->frame_pos & 1u);
      const int q = 1 - p;
      const bool is_last = (g + 1 == grid_len);
      int32_t ci[4] = {(int32_t)s->frame_pos, (int32_t)(s->frame_pos + 1u), 1,
                       1};
      iree_hal_buffer_t* tok_buf = s->token_embed;
      if (prompt_tokens[k] == rt->spec.pad_token_id) {
        tok_buf = rt->pad_embed;
      } else if (prompt_tokens[k] == rt->spec.eop_token_id) {
        tok_buf = rt->eop_embed;
      }
      float cf_last[LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT];
      iree_hal_transfer_operation_t up_ops[2];
      iree_host_size_t up_count = 0;
      up_ops[up_count++] = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
          .update = {.source_buffer = ci,
                     .target_buffer = rt->step_cfg_i32,
                     .region = &ci_region},
      };
      if (is_last) {
        const bool force_text = (prompt_tokens[k] == rt->spec.eop_token_id);
        loom_serve_realtime_dry_fill_cfg(
            s, rt->spec.eop_bias, rt->spec.temperature,
            loom_serve_realtime_rand_u01(&s->rng_state),
            force_text ? 1.0f : 0.0f, cf_last);
        up_ops[up_count++] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
            .update = {.source_buffer = cf_last,
                       .target_buffer = rt->step_cfg_f32,
                       .region = &cf_region},
        };
      }
      status = loom_runtime_execution_transfer(rt->execution, up_count, up_ops,
                                               &signal);
      if (iree_status_is_ok(status)) {
        iree_hal_buffer_binding_t lm_bindings[17] = {
            loom_serve_realtime_bind(rt->step_cfg_i32, 16),
            loom_serve_realtime_bind(
                rt->step_cfg_f32,
                sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT),
            loom_serve_realtime_bind(tok_buf, rt->row_bytes),
            loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
            loom_serve_realtime_bind(s->user_latent, rt->latent_bytes),
            loom_serve_realtime_bind(rt->pad_embed, rt->row_bytes),
            loom_serve_realtime_bind(rt->eop_embed, rt->row_bytes),
            loom_serve_realtime_bind(s->gdn_state[p], rt->spec.gdn_state_bytes),
            loom_serve_realtime_bind(s->gdn_state[q], rt->spec.gdn_state_bytes),
            loom_serve_realtime_bind(s->gdn_conv[p], rt->spec.gdn_conv_bytes),
            loom_serve_realtime_bind(s->gdn_conv[q], rt->spec.gdn_conv_bytes),
            loom_serve_realtime_bind(s->k_cache, rt->spec.kv_cache_bytes),
            loom_serve_realtime_bind(s->v_cache, rt->spec.kv_cache_bytes),
            loom_serve_realtime_bind(s->hidden, rt->hidden_bytes),
            loom_serve_realtime_bind(rt->output_token, 4),
            loom_serve_realtime_bind(rt->output_stream_logits, 8),
            loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
        };
        iree_hal_buffer_binding_table_t bt = {17, lm_bindings};
        status = loom_runtime_execution_execute(
            rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_LM], bt,
            &signal);
      }
      if (iree_status_is_ok(status)) s->frame_pos++;
    }

    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_download_buffer(
          rt->execution, rt->output_token, &out_tok, sizeof(out_tok), &signal);
    }
    if (iree_status_is_ok(status)) {
      float flow[4] = {rt->spec.flow_conditioning[0],
                       rt->spec.flow_conditioning[1],
                       rt->spec.flow_conditioning[2],
                       rt->spec.flow_conditioning[3]};
      for (uint32_t i = 0; i < rt->spec.latent_size; ++i) {
        rt->noise_scratch[i] = loom_serve_realtime_rand_normal(&s->rng_state);
      }
      status = loom_serve_realtime_upload_buffer(
          rt->execution, rt->flow_cfg, flow, sizeof(flow), &signal);
      if (iree_status_is_ok(status)) {
        status = loom_serve_realtime_upload_buffer(
            rt->execution, rt->noise_buffer, rt->noise_scratch,
            rt->latent_bytes, &signal);
      }
      if (iree_status_is_ok(status)) {
        iree_hal_buffer_binding_t flow_bindings[6] = {
            loom_serve_realtime_bind(rt->flow_cfg, 16),
            loom_serve_realtime_bind(s->hidden, rt->hidden_bytes),
            loom_serve_realtime_bind(rt->noise_buffer, rt->latent_bytes),
            loom_serve_realtime_bind(s->next_latent, rt->latent_bytes),
            loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
            loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
        };
        iree_hal_buffer_binding_table_t flow_bt = {6, flow_bindings};
        status = loom_runtime_execution_execute(
            rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_FLOW],
            flow_bt, &signal);
      }
      if (iree_status_is_ok(status)) {
        const int dp = (int)(s->frame_pos & 1u);
        const int dq = 1 - dp;
        iree_hal_buffer_binding_t dec_bindings[5] = {
            loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
            loom_serve_realtime_bind(s->decoder_state[dq],
                                     rt->spec.dec_state_bytes),
            loom_serve_realtime_bind(s->decoder_state[dp],
                                     rt->spec.dec_state_bytes),
            loom_serve_realtime_bind(s->pcm_out, rt->pcm_bytes),
            loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
        };
        iree_hal_buffer_binding_table_t dec_bt = {5, dec_bindings};
        status = loom_runtime_execution_execute(
            rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_DECODE],
            dec_bt, &signal);
      }
      if (iree_status_is_ok(status)) run_opening_flow = true;
    }
  }
  if (iree_status_is_ok(status) && signal != 0) {
    status = loom_runtime_execution_wait(rt->execution, signal);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_realtime_wait_work(rt->execution);
    return status;
  }
  if (total_steps > 0 && out_tok >= 0 &&
      (uint32_t)out_tok < rt->spec.vocab_size) {
    s->prev_token = out_tok;
    loom_serve_realtime_dry_push(s, out_tok);
  }
  if (computed_silence_latent) rt->has_silence_latent = true;
  if (run_opening_flow) s->has_model = true;
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_session_create(void* user_data,
                                                        void** out_session) {
  *out_session = NULL;
  loom_serve_realtime_runtime_t* rt = user_data;
  loom_serve_realtime_session_t* s = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(rt->host_allocator, sizeof(*s), (void**)&s));
  memset(s, 0, sizeof(*s));
  s->runtime = rt;

  iree_status_t status = iree_ok_status();
  for (int i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    status = loom_serve_realtime_alloc_buffer(
        rt->execution, rt->spec.gdn_state_bytes, 256, &s->gdn_state[i]);
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_alloc_buffer(
          rt->execution, rt->spec.gdn_conv_bytes, 256, &s->gdn_conv[i]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_alloc_buffer(
          rt->execution, rt->spec.enc_state_bytes, 256, &s->encoder_state[i]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_alloc_buffer(
          rt->execution, rt->spec.dec_state_bytes, 256, &s->decoder_state[i]);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(
        rt->execution, rt->spec.kv_cache_bytes, 256, &s->k_cache);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(
        rt->execution, rt->spec.kv_cache_bytes, 256, &s->v_cache);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->pcm_bytes, 256,
                                              &s->pcm_in);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->pcm_bytes, 256,
                                              &s->pcm_out);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->latent_bytes,
                                              256, &s->user_latent);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->latent_bytes,
                                              256, &s->model_latent);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->latent_bytes,
                                              256, &s->next_latent);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->hidden_bytes,
                                              256, &s->hidden);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_alloc_buffer(rt->execution, rt->row_bytes, 256,
                                              &s->token_embed);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_realtime_session_release_buffers(s);
    iree_allocator_free(rt->host_allocator, s);
    return status;
  }
  *out_session = s;
  return iree_ok_status();
}

static void loom_serve_realtime_session_destroy(void* user_data,
                                                void* session_data) {
  loom_serve_realtime_runtime_t* rt = user_data;
  loom_serve_realtime_session_t* s = session_data;
  if (!rt || !s) return;
  loom_serve_realtime_wait_work(rt->execution);
  loom_serve_realtime_session_release_buffers(s);
  iree_allocator_free(rt->host_allocator, s);
}

static iree_status_t loom_serve_realtime_session_step(
    void* session_data, const float* pcm_in, iree_host_size_t sample_count,
    bool barge_in, float* pcm_out,
    loom_serve_realtime_frame_result_t* out_result) {
  loom_serve_realtime_session_t* s = session_data;
  loom_serve_realtime_runtime_t* rt = s->runtime;
  if (sample_count != rt->spec.frame_samples) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected %u audio samples, got %" PRIhsz,
                            rt->spec.frame_samples, sample_count);
  }
  if (s->frame_pos >= rt->spec.context_capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "realtime session reached context_capacity (%u)",
                            rt->spec.context_capacity);
  }

  const int p = (int)(s->frame_pos & 1u);
  const int q = 1 - p;
  int32_t ci[4] = {(int32_t)s->frame_pos, (int32_t)(s->frame_pos + 1u),
                   s->has_model ? 1 : 0, 1};
  float cf[LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT];
  loom_serve_realtime_dry_fill_cfg(
      s, rt->spec.eop_bias, rt->spec.temperature,
      loom_serve_realtime_rand_u01(&s->rng_state), 0.0f, cf);
  float flow[4] = {rt->spec.flow_conditioning[0], rt->spec.flow_conditioning[1],
                   rt->spec.flow_conditioning[2], rt->spec.flow_conditioning[3]};
  for (uint32_t i = 0; i < rt->spec.latent_size; ++i) {
    rt->noise_scratch[i] = loom_serve_realtime_rand_normal(&s->rng_state);
  }
  const int32_t tok_id =
      (barge_in || s->prev_token < 0 ||
       (uint32_t)s->prev_token >= rt->spec.vocab_size)
          ? rt->spec.pad_token_id
          : s->prev_token;
  const uint8_t* tok_row = rt->embed_table + (uint64_t)tok_id * rt->row_bytes;

  uint64_t signal = 0;
  iree_status_t status = loom_serve_realtime_upload_buffer(
      rt->execution, s->pcm_in, pcm_in, rt->pcm_bytes, &signal);
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_upload_buffer(rt->execution, rt->step_cfg_i32,
                                               ci, sizeof(ci), &signal);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_upload_buffer(rt->execution, rt->step_cfg_f32,
                                               cf, sizeof(cf), &signal);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_realtime_upload_buffer(rt->execution, s->token_embed,
                                               tok_row, rt->row_bytes, &signal);
  }
  if (iree_status_is_ok(status) && !barge_in) {
    status = loom_serve_realtime_upload_buffer(rt->execution, rt->flow_cfg,
                                               flow, sizeof(flow), &signal);
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_upload_buffer(
          rt->execution, rt->noise_buffer, rt->noise_scratch, rt->latent_bytes,
          &signal);
    }
  }

  iree_hal_buffer_binding_t enc_bindings[5] = {
      loom_serve_realtime_bind(s->pcm_in, rt->pcm_bytes),
      loom_serve_realtime_bind(s->encoder_state[p], rt->spec.enc_state_bytes),
      loom_serve_realtime_bind(s->encoder_state[q], rt->spec.enc_state_bytes),
      loom_serve_realtime_bind(s->user_latent, rt->latent_bytes),
      loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
  };
  iree_hal_buffer_binding_t lm_bindings[17] = {
      loom_serve_realtime_bind(rt->step_cfg_i32, 16),
      loom_serve_realtime_bind(
          rt->step_cfg_f32,
          sizeof(float) * LOOM_SERVE_REALTIME_STEP_CFG_F32_COUNT),
      loom_serve_realtime_bind(s->token_embed, rt->row_bytes),
      loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
      loom_serve_realtime_bind(s->user_latent, rt->latent_bytes),
      loom_serve_realtime_bind(rt->pad_embed, rt->row_bytes),
      loom_serve_realtime_bind(rt->eop_embed, rt->row_bytes),
      loom_serve_realtime_bind(s->gdn_state[p], rt->spec.gdn_state_bytes),
      loom_serve_realtime_bind(s->gdn_state[q], rt->spec.gdn_state_bytes),
      loom_serve_realtime_bind(s->gdn_conv[p], rt->spec.gdn_conv_bytes),
      loom_serve_realtime_bind(s->gdn_conv[q], rt->spec.gdn_conv_bytes),
      loom_serve_realtime_bind(s->k_cache, rt->spec.kv_cache_bytes),
      loom_serve_realtime_bind(s->v_cache, rt->spec.kv_cache_bytes),
      loom_serve_realtime_bind(s->hidden, rt->hidden_bytes),
      loom_serve_realtime_bind(rt->output_token, 4),
      loom_serve_realtime_bind(rt->output_stream_logits, 8),
      loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
  };
  iree_hal_buffer_binding_t flow_bindings[6] = {
      loom_serve_realtime_bind(rt->flow_cfg, 16),
      loom_serve_realtime_bind(s->hidden, rt->hidden_bytes),
      loom_serve_realtime_bind(rt->noise_buffer, rt->latent_bytes),
      loom_serve_realtime_bind(s->next_latent, rt->latent_bytes),
      loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
      loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
  };
  iree_hal_buffer_binding_t dec_bindings[5] = {
      loom_serve_realtime_bind(s->model_latent, rt->latent_bytes),
      loom_serve_realtime_bind(s->decoder_state[p], rt->spec.dec_state_bytes),
      loom_serve_realtime_bind(s->decoder_state[q], rt->spec.dec_state_bytes),
      loom_serve_realtime_bind(s->pcm_out, rt->pcm_bytes),
      loom_serve_realtime_bind(rt->transient_buffer, rt->transient_bytes),
  };

  if (iree_status_is_ok(status)) {
    iree_hal_buffer_binding_table_t enc_bt = {5, enc_bindings};
    status = loom_runtime_execution_execute(
        rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_ENCODE], enc_bt,
        &signal);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_buffer_binding_table_t lm_bt = {17, lm_bindings};
    status = loom_runtime_execution_execute(
        rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_LM], lm_bt,
        &signal);
  }

  int32_t out_tok = rt->spec.pad_token_id;
  if (barge_in) {
    // Skip flow and decode stages so discarded output never pollutes decoder
    // recurrent state; zero model_latent and decoder_state[q] cleanly.
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_fill_zero(rt->execution, s->model_latent,
                                             rt->latent_bytes, &signal);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_fill_zero(
          rt->execution, s->decoder_state[q], rt->spec.dec_state_bytes,
          &signal);
    }
  } else {
    if (iree_status_is_ok(status)) {
      iree_hal_buffer_binding_table_t flow_bt = {6, flow_bindings};
      status = loom_runtime_execution_execute(
          rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_FLOW], flow_bt,
          &signal);
    }
    if (iree_status_is_ok(status)) {
      iree_hal_buffer_binding_table_t dec_bt = {5, dec_bindings};
      status = loom_runtime_execution_execute(
          rt->execution, rt->commands[LOOM_SERVE_REALTIME_STAGE_DECODE], dec_bt,
          &signal);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_download_buffer(
          rt->execution, s->pcm_out, pcm_out, rt->pcm_bytes, &signal);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_realtime_download_buffer(
          rt->execution, rt->output_token, &out_tok, sizeof(out_tok), &signal);
    }
  }

  if (iree_status_is_ok(status)) {
    status = loom_runtime_execution_wait(rt->execution, signal);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_realtime_wait_work(rt->execution);
    return status;
  }

  s->frame_pos++;
  if (barge_in) {
    memset(pcm_out, 0, (size_t)rt->pcm_bytes);
    s->prev_token = rt->spec.pad_token_id;
    s->has_model = false;
    s->dry_len = 0;
    out_result->token_id = rt->spec.pad_token_id;
    out_result->pad = true;
    out_result->eop = false;
    out_result->out_rms = 0.0f;
    return iree_ok_status();
  }

  double sum_sq = 0.0;
  for (uint32_t i = 0; i < rt->spec.frame_samples; ++i) {
    float v = pcm_out[i];
    if (!isfinite(v)) v = 0.0f;
    if (v > 1.0f) {
      v = 1.0f;
    } else if (v < -1.0f) {
      v = -1.0f;
    }
    pcm_out[i] = v;
    sum_sq += (double)v * (double)v;
  }
  s->prev_token = out_tok;
  s->has_model = true;
  loom_serve_realtime_dry_push(s, out_tok);
  out_result->token_id = out_tok;
  out_result->pad = (out_tok == rt->spec.pad_token_id);
  out_result->eop = (out_tok == rt->spec.eop_token_id);
  out_result->out_rms = (float)sqrt(sum_sq / (double)rt->spec.frame_samples);
  return iree_ok_status();
}

loom_serve_realtime_backend_t loom_serve_realtime_runtime_backend(
    loom_serve_realtime_runtime_t* runtime) {
  return (loom_serve_realtime_backend_t){
      .self = runtime,
      .create_session = loom_serve_realtime_session_create,
      .destroy_session = loom_serve_realtime_session_destroy,
      .reset_session = loom_serve_realtime_session_reset,
      .step_session = loom_serve_realtime_session_step,
  };
}
