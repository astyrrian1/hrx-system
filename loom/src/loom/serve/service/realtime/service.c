// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/realtime/service.h"

#include <limits.h>
#include <math.h>
#include <string.h>
#include <unistd.h>

#include "iree/base/internal/json.h"
#include "loom/runtime/host/timer.h"
#include "loom/serve/http/json_error.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/transport/http/request.h"
#include "loom/serve/transport/http/server.h"
#include "loom/serve/transport/websocket/connection.h"
#include "loom/serve/transport/websocket/handshake.h"
#include "loom/service/kind.h"
#include "loom/util/json.h"

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
               "realtime F32LE wire framing requires a little-endian host");
#endif

typedef struct loom_serve_realtime_slot_t {
  // Owned WebSocket transport handle while occupied; NULL when free.
  loom_serve_websocket_t* socket;
  // Optional backend-owned per-session state, released before slot reuse.
  void* session_handle;
  // Monotonic service-local identifier ("rt-<seq>").
  char session_id[32];
  // True once the client has completed session.start.
  bool session_started;
  // True once the client explicitly ended the session via session.end.
  bool session_completed;
  // True after a terminal per-session error so teardown counts as failed.
  bool session_failed;
  // Latched by session.barge_in and consumed by the next audio frame step.
  bool barge_in_pending;
  // True once this side has transmitted a WebSocket Close frame.
  bool local_closing;
  // True once STOPPING has initiated a Close(1001) transition on this slot.
  bool stopping_initiated;
  // Deadline after which an unresponsive peer is aborted during STOPPING.
  iree_time_t stopping_deadline_ns;
  // Monotonic processed audio frame counter within the current session.
  uint64_t frame_index;
  // Deferred binary PCM frame retained on transient send backpressure so audio
  // and its paired frame.meta are never reordered or dropped.
  uint8_t* pending_binary;
  iree_host_size_t pending_binary_size;
  bool has_pending_binary;
  // Deferred text frame retained when a two-frame reply hits backpressure.
  iree_string_builder_t pending_text;
  bool has_pending_text;
  // Deferred PONG control reply retained if a concurrent send exhausts credit.
  bool has_pending_pong;
  uint8_t pending_pong[125];
  iree_host_size_t pending_pong_len;
  // Deferred local Close frame retained when backpressured after text send.
  bool has_pending_close;
  uint16_t pending_close_code;
  char pending_close_reason[32];
  // Per-session incremental UTF-8 tokenizer decode state and backing bytes.
  uint8_t* decode_storage;
  iree_host_size_t decode_storage_size;
  iree_tokenizer_decode_state_t* decode_state;
} loom_serve_realtime_slot_t;

struct loom_serve_realtime_service_t {
  iree_allocator_t host_allocator;
  iree_string_view_t name;
  uint32_t sample_rate;
  uint32_t frame_samples;
  uint32_t max_sessions;
  uint32_t next_slot;
  uint64_t next_session_seq;
  int32_t pad_token_id;
  int32_t eop_token_id;
  const iree_tokenizer_t* tokenizer;
  loom_serve_realtime_backend_t backend;
  loom_runtime_wake_callback_t observer;
  iree_async_proactor_t* proactor;
  loom_runtime_timer_t stop_timer;
  bool stop_timer_initialized;
  loom_serve_realtime_slot_t* slots;
  float* pcm_in_scratch;
  float* pcm_out_scratch;
  iree_string_builder_t text_scratch;
  iree_string_builder_t decode_scratch;
  loom_service_telemetry_counters_t counters;
};

loom_serve_realtime_service_options_t
loom_serve_realtime_service_options_default(void) {
  return (loom_serve_realtime_service_options_t){
      .name = iree_string_view_empty(),
      .sample_rate = LOOM_SERVE_REALTIME_DEFAULT_SAMPLE_RATE,
      .frame_samples = LOOM_SERVE_REALTIME_DEFAULT_FRAME_SAMPLES,
      .max_sessions = LOOM_SERVE_REALTIME_DEFAULT_MAX_SESSIONS,
      .pad_token_id = -1,
      .eop_token_id = -1,
      .tokenizer = NULL,
      .backend = {0},
  };
}

static void loom_serve_realtime_http_reject(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t http_status,
    iree_string_view_t code, iree_string_view_t message,
    iree_allocator_t allocator) {
  iree_string_builder_t body_builder;
  iree_string_builder_initialize(allocator, &body_builder);
  iree_status_t status = loom_serve_http_json_error_format(
      IREE_SV("realtime_request_error"), code, message, &body_builder);
  if (iree_status_is_ok(status)) {
    const loom_serve_http_response_head_t head = {
        .status = http_status,
        .content_type = IREE_SV("application/json"),
    };
    const loom_serve_http_packet_t body = loom_serve_http_packet_from_bytes(
        iree_string_builder_view(&body_builder));
    bool delivered = false;
    iree_status_ignore(
        loom_serve_http_claim_reply(claim, &head, &body, &delivered));
  } else {
    iree_status_ignore(status);
    loom_serve_http_claim_abort(claim);
  }
  iree_string_builder_deinitialize(&body_builder);
}

static iree_status_t loom_serve_realtime_reset_decoder(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot) {
  if (slot->decode_state) {
    iree_tokenizer_decode_state_deinitialize(slot->decode_state);
    slot->decode_state = NULL;
  }
  if (!service->tokenizer) return iree_ok_status();
  if (!slot->decode_storage) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "missing tokenizer decode storage");
  }
  return iree_tokenizer_decode_state_initialize(
      service->tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_byte_span(slot->decode_storage, slot->decode_storage_size),
      &slot->decode_state);
}

static void loom_serve_realtime_decode_token_text(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot,
    int32_t token_id, iree_string_builder_t* out) {
  iree_string_builder_reset(out);
  if (!service->tokenizer || !slot->decode_state || token_id < 0) return;
  int32_t tok = token_id;
  iree_host_size_t consumed = 0;
  iree_host_size_t min_cap = IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  iree_status_t st = iree_ok_status();
  for (int guard = 0; guard < 4 && !consumed && iree_status_is_ok(st);
       ++guard) {
    char* dst = NULL;
    iree_host_size_t cap = 0;
    st = iree_string_builder_reserve_for_append(out, min_cap, &dst, &cap);
    iree_host_size_t len = 0;
    if (iree_status_is_ok(st)) {
      st = iree_tokenizer_decode_state_feed(
          slot->decode_state, iree_tokenizer_make_token_id_list(&tok, 1),
          iree_make_mutable_string_view(dst, cap), &consumed, &len);
    }
    if (iree_status_is_ok(st)) {
      iree_string_builder_commit_append(out, len);
      if (!consumed && !len) min_cap = cap + 1;
    }
  }
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
    iree_string_builder_reset(out);
  }
}

static void loom_serve_realtime_finalize_decoder(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot,
    iree_string_builder_t* out) {
  iree_string_builder_reset(out);
  if (!service->tokenizer || !slot->decode_state) {
    return;
  }
  iree_host_size_t request_cap = IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  const iree_host_size_t max_cap = 64u * 1024u;
  iree_status_t st = iree_ok_status();
  bool committed_any = false;
  while (request_cap <= max_cap) {
    char* dst = NULL;
    iree_host_size_t cap = 0;
    st = iree_string_builder_reserve_for_append(out, request_cap, &dst, &cap);
    if (!iree_status_is_ok(st)) {
      break;
    }
    iree_host_size_t len = 0;
    st = iree_tokenizer_decode_state_finalize(
        slot->decode_state, iree_make_mutable_string_view(dst, cap), &len);
    if (len > 0 && (iree_status_is_ok(st) ||
                    iree_status_is_resource_exhausted(st))) {
      iree_string_builder_commit_append(out, len);
      committed_any = true;
    }
    if (iree_status_is_ok(st)) {
      break;
    }
    if (iree_status_is_resource_exhausted(st) && request_cap < max_cap) {
      iree_status_ignore(st);
      st = iree_ok_status();
      request_cap = iree_min(max_cap, request_cap * 2u);
      continue;
    }
    break;
  }
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
    if (!committed_any) {
      iree_string_builder_reset(out);
    }
  }
  iree_status_ignore(loom_serve_realtime_reset_decoder(service, slot));
}

static iree_status_t loom_serve_realtime_try_send_text(
    loom_serve_realtime_slot_t* slot, iree_string_view_t text,
    bool* out_closed) {
  *out_closed = false;
  if (!slot->socket || !loom_serve_websocket_is_open(slot->socket)) {
    *out_closed = true;
    return iree_ok_status();
  }
  if (slot->has_pending_binary) {
    iree_string_builder_reset(&slot->pending_text);
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(&slot->pending_text, text));
    slot->has_pending_text = true;
    return iree_ok_status();
  }
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
  iree_status_t status = loom_serve_websocket_send(
      slot->socket, LOOM_SERVE_WEBSOCKET_TEXT,
      iree_make_const_byte_span(text.data, text.size), &delivery);
  if (!iree_status_is_ok(status)) {
    *out_closed = true;
    return status;
  }
  if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
    *out_closed = true;
  } else if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
    iree_string_builder_reset(&slot->pending_text);
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(&slot->pending_text, text));
    slot->has_pending_text = true;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_try_send_close(
    loom_serve_realtime_slot_t* slot, uint16_t code, iree_string_view_t reason,
    bool* out_closed) {
  *out_closed = false;
  if (slot->local_closing) return iree_ok_status();
  if (!slot->socket || !loom_serve_websocket_is_open(slot->socket)) {
    *out_closed = true;
    return iree_ok_status();
  }
  if (slot->has_pending_binary || slot->has_pending_text) {
    slot->has_pending_close = true;
    slot->pending_close_code = code;
    iree_host_size_t n = reason.size < sizeof(slot->pending_close_reason) - 1
                             ? reason.size
                             : sizeof(slot->pending_close_reason) - 1;
    if (n > 0) memcpy(slot->pending_close_reason, reason.data, n);
    slot->pending_close_reason[n] = '\0';
    return iree_ok_status();
  }
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
  iree_status_t status =
      loom_serve_websocket_close(slot->socket, code, reason, &delivery);
  if (!iree_status_is_ok(status)) {
    *out_closed = true;
    return status;
  }
  if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    slot->local_closing = true;
  } else if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
    *out_closed = true;
  } else {
    slot->has_pending_close = true;
    slot->pending_close_code = code;
    iree_host_size_t n = reason.size < sizeof(slot->pending_close_reason) - 1
                             ? reason.size
                             : sizeof(slot->pending_close_reason) - 1;
    if (n > 0) memcpy(slot->pending_close_reason, reason.data, n);
    slot->pending_close_reason[n] = '\0';
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_flush_pending(
    loom_serve_realtime_slot_t* slot, bool* out_progress, bool* out_closed) {
  *out_closed = false;
  if (slot->has_pending_pong) {
    if (!loom_serve_websocket_can_send(slot->socket, slot->pending_pong_len)) {
      return iree_ok_status();
    }
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
    iree_status_t status = loom_serve_websocket_send(
        slot->socket, LOOM_SERVE_WEBSOCKET_PONG,
        iree_make_const_byte_span(slot->pending_pong, slot->pending_pong_len),
        &delivery);
    if (!iree_status_is_ok(status)) {
      *out_closed = true;
      return status;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      *out_closed = true;
      return iree_ok_status();
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      return iree_ok_status();
    }
    slot->has_pending_pong = false;
    slot->pending_pong_len = 0;
    *out_progress = true;
  }
  if (slot->has_pending_binary) {
    if (!loom_serve_websocket_can_send(slot->socket,
                                       slot->pending_binary_size)) {
      return iree_ok_status();
    }
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
    iree_status_t status = loom_serve_websocket_send(
        slot->socket, LOOM_SERVE_WEBSOCKET_BINARY,
        iree_make_const_byte_span(slot->pending_binary,
                                  slot->pending_binary_size),
        &delivery);
    if (!iree_status_is_ok(status)) {
      *out_closed = true;
      return status;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      *out_closed = true;
      return iree_ok_status();
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      return iree_ok_status();
    }
    slot->has_pending_binary = false;
    *out_progress = true;
  }
  if (slot->has_pending_text) {
    iree_string_view_t text = iree_string_builder_view(&slot->pending_text);
    if (!loom_serve_websocket_can_send(slot->socket, text.size)) {
      return iree_ok_status();
    }
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
    iree_status_t status = loom_serve_websocket_send(
        slot->socket, LOOM_SERVE_WEBSOCKET_TEXT,
        iree_make_const_byte_span(text.data, text.size), &delivery);
    if (!iree_status_is_ok(status)) {
      *out_closed = true;
      return status;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      *out_closed = true;
      return iree_ok_status();
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      return iree_ok_status();
    }
    slot->has_pending_text = false;
    iree_string_builder_reset(&slot->pending_text);
    *out_progress = true;
  }
  if (slot->has_pending_close && !slot->local_closing) {
    iree_string_view_t reason =
        iree_make_cstring_view(slot->pending_close_reason);
    if (!loom_serve_websocket_can_send(slot->socket, reason.size + 2)) {
      return iree_ok_status();
    }
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
    iree_status_t status = loom_serve_websocket_close(
        slot->socket, slot->pending_close_code, reason, &delivery);
    if (!iree_status_is_ok(status)) {
      *out_closed = true;
      return status;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      *out_closed = true;
      return iree_ok_status();
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
      slot->has_pending_close = false;
      slot->local_closing = true;
      *out_progress = true;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_realtime_send_error(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot,
    iree_string_view_t code, iree_string_view_t message, bool* out_closed) {
  iree_string_builder_reset(&service->text_scratch);
  loom_output_stream_t stream;
  loom_output_stream_for_builder(&service->text_scratch, &stream);
  loom_json_object_writer_t obj;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &obj));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &obj, IREE_SV("type"), IREE_SV("error")));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_string_field(&obj, IREE_SV("code"), code));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_string_field(&obj, IREE_SV("message"), message));
  IREE_RETURN_IF_ERROR(loom_json_object_end(&obj));
  return loom_serve_realtime_try_send_text(
      slot, iree_string_builder_view(&service->text_scratch), out_closed);
}

static void loom_serve_realtime_close_slot(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot,
    bool abort_now) {
  if (!slot->socket) return;
  if (slot->session_failed) {
    ++service->counters.failed;
  } else if (slot->session_completed) {
    ++service->counters.completed;
  } else {
    ++service->counters.cancelled;
  }
  if (abort_now) {
    loom_serve_websocket_abort(slot->socket);
  } else {
    loom_serve_websocket_finish(slot->socket);
  }
  slot->socket = NULL;
  if (slot->decode_state) {
    iree_tokenizer_decode_state_deinitialize(slot->decode_state);
    slot->decode_state = NULL;
  }
  if (slot->decode_storage) {
    iree_allocator_free(service->host_allocator, slot->decode_storage);
    slot->decode_storage = NULL;
    slot->decode_storage_size = 0;
  }
  if (slot->session_handle && service->backend.destroy_session) {
    service->backend.destroy_session(service->backend.self,
                                     slot->session_handle);
    slot->session_handle = NULL;
  }
  slot->has_pending_pong = false;
  slot->pending_pong_len = 0;
  slot->has_pending_binary = false;
  iree_string_builder_reset(&slot->pending_text);
  slot->has_pending_text = false;
  slot->has_pending_close = false;
  slot->pending_close_code = 0;
  slot->pending_close_reason[0] = '\0';
  slot->session_id[0] = '\0';
  slot->session_started = false;
  slot->session_completed = false;
  slot->session_failed = false;
  slot->barge_in_pending = false;
  slot->local_closing = false;
  slot->stopping_initiated = false;
  slot->stopping_deadline_ns = 0;
  slot->frame_index = 0;
}

static void* loom_serve_realtime_slot_ctx(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot) {
  return service->backend.create_session ? slot->session_handle
                                         : service->backend.self;
}

typedef struct loom_serve_realtime_control_fields_t {
  bool has_type;
  iree_json_value_type_t type_kind;
  iree_string_view_t type_value;
  bool has_prompt_tokens;
  iree_json_value_type_t prompt_kind;
  iree_string_view_t prompt_value;
} loom_serve_realtime_control_fields_t;

static iree_status_t loom_serve_realtime_control_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_realtime_control_fields_t* fields = user_data;
  if (iree_string_view_equal(key, IREE_SV("type"))) {
    fields->has_type = true;
    fields->type_kind = type;
    fields->type_value = value;
  } else if (iree_string_view_equal(key, IREE_SV("prompt_tokens"))) {
    fields->has_prompt_tokens = true;
    fields->prompt_kind = type;
    fields->prompt_value = value;
  }
  return iree_ok_status();
}

typedef struct loom_serve_realtime_prompt_collect_t {
  int32_t* tokens;
  iree_host_size_t capacity;
  iree_host_size_t count;
} loom_serve_realtime_prompt_collect_t;

static iree_status_t loom_serve_realtime_prompt_token_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  (void)index;
  loom_serve_realtime_prompt_collect_t* collect = user_data;
  if (collect->count >= collect->capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "prompt_tokens exceeds maximum length (%u)",
                            (unsigned)collect->capacity);
  }
  if (type != IREE_JSON_VALUE_TYPE_NUMBER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prompt_tokens elements must be integers");
  }
  int64_t parsed = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_int64(value, &parsed));
  if (parsed < INT32_MIN || parsed > INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "prompt_tokens element out of int32 range");
  }
  collect->tokens[collect->count++] = (int32_t)parsed;
  return iree_ok_status();
}

static void loom_serve_realtime_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_realtime_service_t* service = self;
  service->observer = observer;
  if (service->stop_timer_initialized) {
    loom_runtime_timer_set_observer(&service->stop_timer, observer);
  }
}

static bool loom_serve_realtime_has_requests(void* self) {
  loom_serve_realtime_service_t* service = self;
  for (uint32_t i = 0; i < service->max_sessions; ++i) {
    if (service->slots[i].socket != NULL) return true;
  }
  return false;
}

static bool loom_serve_realtime_is_pending(void* self) {
  loom_serve_realtime_service_t* service = self;
  return service->stop_timer_initialized &&
         loom_runtime_timer_is_pending(&service->stop_timer);
}

static bool loom_serve_realtime_is_active(void* self) {
  loom_serve_realtime_service_t* service = self;
  for (uint32_t i = 0; i < service->max_sessions; ++i) {
    if (service->slots[i].socket != NULL && service->slots[i].session_started) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_serve_realtime_handle_text(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot,
    iree_string_view_t text, bool* out_progress, bool* out_closed,
    bool* out_ran_model, bool* out_backend_error) {
  *out_closed = false;
  *out_ran_model = false;
  *out_backend_error = false;
  iree_string_view_t trimmed = iree_string_view_trim(text);
  if (!trimmed.size || trimmed.data[0] != '{') {
    *out_progress = true;
    return loom_serve_realtime_send_error(
        service, slot, IREE_SV("invalid_json"),
        IREE_SV("control frame must be a JSON object"), out_closed);
  }
  loom_serve_realtime_control_fields_t fields = {0};
  iree_status_t status = iree_json_enumerate_object_typed(
      trimmed, loom_serve_realtime_control_visit, &fields);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    *out_progress = true;
    return loom_serve_realtime_send_error(
        service, slot, IREE_SV("invalid_json"),
        IREE_SV("malformed control frame JSON"), out_closed);
  }
  if (!fields.has_type || fields.type_kind != IREE_JSON_VALUE_TYPE_STRING) {
    *out_progress = true;
    return loom_serve_realtime_send_error(
        service, slot, IREE_SV("invalid_request"),
        IREE_SV("control frame requires a string 'type' field"), out_closed);
  }

  if (iree_string_view_equal(fields.type_value, IREE_SV("session.start"))) {
    int32_t* prompt_tokens = NULL;
    iree_host_size_t prompt_count = 0;
    if (fields.has_prompt_tokens &&
        fields.prompt_kind != IREE_JSON_VALUE_TYPE_NULL) {
      if (fields.prompt_kind != IREE_JSON_VALUE_TYPE_ARRAY) {
        *out_progress = true;
        return loom_serve_realtime_send_error(
            service, slot, IREE_SV("invalid_request"),
            IREE_SV("prompt_tokens must be a JSON array of integers or null"),
            out_closed);
      }
      IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
          service->host_allocator, LOOM_SERVE_REALTIME_MAX_PROMPT_TOKENS,
          sizeof(int32_t), (void**)&prompt_tokens));
      loom_serve_realtime_prompt_collect_t collect = {
          .tokens = prompt_tokens,
          .capacity = LOOM_SERVE_REALTIME_MAX_PROMPT_TOKENS,
          .count = 0,
      };
      status = iree_json_enumerate_array_typed(
          fields.prompt_value, loom_serve_realtime_prompt_token_visit,
          &collect);
      if (!iree_status_is_ok(status)) {
        const bool too_long = iree_status_is_out_of_range(status);
        iree_status_ignore(status);
        iree_allocator_free(service->host_allocator, prompt_tokens);
        *out_progress = true;
        return loom_serve_realtime_send_error(
            service, slot,
            too_long ? IREE_SV("prompt_too_long") : IREE_SV("invalid_request"),
            too_long ? IREE_SV("prompt_tokens exceeds maximum length")
                     : IREE_SV("prompt_tokens must contain int32 values"),
            out_closed);
      }
      prompt_count = collect.count;
    }
    if (service->backend.reset_session) {
      *out_ran_model = true;
      status = service->backend.reset_session(
          loom_serve_realtime_slot_ctx(service, slot), prompt_tokens,
          prompt_count);
    }
    iree_allocator_free(service->host_allocator, prompt_tokens);
    if (!iree_status_is_ok(status)) {
      if (iree_status_is_invalid_argument(status)) {
        iree_status_ignore(status);
        *out_progress = true;
        return loom_serve_realtime_send_error(
            service, slot, IREE_SV("invalid_request"),
            IREE_SV("prompt_tokens rejected by model"), out_closed);
      }
      *out_backend_error = true;
      return status;
    }

    IREE_RETURN_IF_ERROR(loom_serve_realtime_reset_decoder(service, slot));
    slot->session_started = true;
    slot->session_completed = false;
    slot->barge_in_pending = false;
    slot->frame_index = 0;

    iree_string_builder_reset(&service->text_scratch);
    loom_output_stream_t stream;
    loom_output_stream_for_builder(&service->text_scratch, &stream);
    loom_json_object_writer_t obj;
    IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &obj));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("type"), IREE_SV("session.ready")));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("session_id"), iree_make_cstring_view(slot->session_id)));
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
        &obj, IREE_SV("sample_rate"), service->sample_rate));
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
        &obj, IREE_SV("frame_samples"), service->frame_samples));
    IREE_RETURN_IF_ERROR(
        loom_json_object_begin_field(&obj, IREE_SV("frame_rate_hz")));
    const double hz =
        (double)service->sample_rate / (double)service->frame_samples;
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_format(&service->text_scratch, "%.3f", hz));
    IREE_RETURN_IF_ERROR(
        loom_json_object_write_uint32_field(&obj, IREE_SV("channels"), 1u));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("pcm_dtype"), IREE_SV("f32le")));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("mode"),
        service->backend.step_session ? IREE_SV("compiled")
                                      : IREE_SV("loopback-stub")));
    IREE_RETURN_IF_ERROR(loom_json_object_end(&obj));
    *out_progress = true;
    return loom_serve_realtime_try_send_text(
        slot, iree_string_builder_view(&service->text_scratch), out_closed);
  }

  if (iree_string_view_equal(fields.type_value, IREE_SV("session.barge_in"))) {
    if (!slot->session_started) {
      *out_progress = true;
      return loom_serve_realtime_send_error(
          service, slot, IREE_SV("session_not_started"),
          IREE_SV("send session.start before session.barge_in"), out_closed);
    }
    slot->barge_in_pending = true;
    IREE_RETURN_IF_ERROR(loom_serve_realtime_reset_decoder(service, slot));
    iree_string_builder_reset(&service->text_scratch);
    loom_output_stream_t stream;
    loom_output_stream_for_builder(&service->text_scratch, &stream);
    loom_json_object_writer_t obj;
    IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &obj));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("type"), IREE_SV("turn.interrupted")));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("session_id"), iree_make_cstring_view(slot->session_id)));
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint64_field(
        &obj, IREE_SV("frame_index"), slot->frame_index));
    IREE_RETURN_IF_ERROR(loom_json_object_end(&obj));
    *out_progress = true;
    return loom_serve_realtime_try_send_text(
        slot, iree_string_builder_view(&service->text_scratch), out_closed);
  }

  if (iree_string_view_equal(fields.type_value, IREE_SV("session.end"))) {
    if (!slot->session_started) {
      *out_progress = true;
      return loom_serve_realtime_send_error(
          service, slot, IREE_SV("session_not_started"),
          IREE_SV("send session.start before session.end"), out_closed);
    }
    slot->session_completed = true;
    iree_string_builder_reset(&service->text_scratch);
    loom_output_stream_t stream;
    loom_output_stream_for_builder(&service->text_scratch, &stream);
    loom_json_object_writer_t obj;
    IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &obj));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("type"), IREE_SV("session.ended")));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("session_id"), iree_make_cstring_view(slot->session_id)));
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint64_field(
        &obj, IREE_SV("frames"), slot->frame_index));
    IREE_RETURN_IF_ERROR(loom_json_object_end(&obj));
    *out_progress = true;
    IREE_RETURN_IF_ERROR(loom_serve_realtime_try_send_text(
        slot, iree_string_builder_view(&service->text_scratch), out_closed));
    if (!*out_closed) {
      IREE_RETURN_IF_ERROR(loom_serve_realtime_try_send_close(
          slot, 1000, IREE_SV("session ended"), out_closed));
    }
    return iree_ok_status();
  }

  *out_progress = true;
  return loom_serve_realtime_send_error(
      service, slot, IREE_SV("unknown_event"),
      IREE_SV("unsupported control event type"), out_closed);
}

static iree_status_t loom_serve_realtime_handle_binary(
    loom_serve_realtime_service_t* service, loom_serve_realtime_slot_t* slot,
    iree_const_byte_span_t payload, bool* out_progress, bool* out_closed,
    bool* out_ran_model, bool* out_backend_error) {
  *out_closed = false;
  *out_ran_model = false;
  *out_backend_error = false;
  if (!slot->session_started) {
    *out_progress = true;
    return loom_serve_realtime_send_error(
        service, slot, IREE_SV("session_not_started"),
        IREE_SV("send session.start before binary audio frames"), out_closed);
  }
  const iree_host_size_t expected_bytes =
      (iree_host_size_t)service->frame_samples * sizeof(float);
  if (payload.data_length != expected_bytes) {
    iree_string_builder_reset(&service->text_scratch);
    loom_output_stream_t stream;
    loom_output_stream_for_builder(&service->text_scratch, &stream);
    loom_json_object_writer_t obj;
    IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &obj));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("type"), IREE_SV("error")));
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &obj, IREE_SV("code"), IREE_SV("bad_frame_size")));
    IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
        &obj, IREE_SV("expected_bytes"), expected_bytes));
    IREE_RETURN_IF_ERROR(loom_json_object_write_host_size_field(
        &obj, IREE_SV("actual_bytes"), payload.data_length));
    IREE_RETURN_IF_ERROR(loom_json_object_end(&obj));
    *out_progress = true;
    return loom_serve_realtime_try_send_text(
        slot, iree_string_builder_view(&service->text_scratch), out_closed);
  }

  // Copy into aligned scratch and validate finite F32LE input samples.
  memcpy(service->pcm_in_scratch, payload.data, expected_bytes);
  double in_sum_sq = 0.0;
  for (uint32_t i = 0; i < service->frame_samples; ++i) {
    const float v = service->pcm_in_scratch[i];
    if (!isfinite(v)) {
      *out_progress = true;
      return loom_serve_realtime_send_error(
          service, slot, IREE_SV("invalid_pcm"),
          IREE_SV("PCM frame contains non-finite samples"), out_closed);
    }
    in_sum_sq += (double)v * (double)v;
  }
  const double in_rms = sqrt(in_sum_sq / (double)service->frame_samples);

  const int64_t t0 = iree_time_now();
  float* pcm_out = service->pcm_out_scratch;
  loom_serve_realtime_frame_result_t result = {
      .token_id = service->pad_token_id,
      .pad = true,
      .eop = false,
      .out_rms = 0.0f,
  };
  const bool barge_in = slot->barge_in_pending;
  slot->barge_in_pending = false;
  *out_ran_model = true;
  if (service->backend.step_session) {
    iree_status_t st = service->backend.step_session(
        loom_serve_realtime_slot_ctx(service, slot), service->pcm_in_scratch,
        service->frame_samples, barge_in, pcm_out, &result);
    if (!iree_status_is_ok(st)) {
      *out_backend_error = true;
      return st;
    }
  } else {
    double out_sum_sq = 0.0;
    for (uint32_t i = 0; i < service->frame_samples; ++i) {
      const float v = barge_in ? 0.0f : (service->pcm_in_scratch[i] * 0.25f);
      pcm_out[i] = v;
      out_sum_sq += (double)v * (double)v;
    }
    result.out_rms = (float)sqrt(out_sum_sq / (double)service->frame_samples);
    result.pad = barge_in || (in_rms < 1e-4);
    result.token_id = result.pad ? service->pad_token_id : 1;
  }
  const int64_t elapsed_us = (iree_time_now() - t0) / 1000;
  const uint64_t idx = slot->frame_index++;
  ++service->counters.batches;
  *out_progress = true;

  iree_string_builder_reset(&service->decode_scratch);
  if (result.eop) {
    loom_serve_realtime_finalize_decoder(service, slot,
                                         &service->decode_scratch);
  } else if (!result.pad && result.token_id >= 0) {
    ++service->counters.output_tokens;
    if (service->tokenizer) {
      loom_serve_realtime_decode_token_text(service, slot, result.token_id,
                                            &service->decode_scratch);
    }
  }

  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
  iree_status_t send_st = loom_serve_websocket_send(
      slot->socket, LOOM_SERVE_WEBSOCKET_BINARY,
      iree_make_const_byte_span(pcm_out, expected_bytes), &delivery);
  if (!iree_status_is_ok(send_st)) {
    *out_closed = true;
    return send_st;
  }
  if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
    *out_closed = true;
    return iree_ok_status();
  }
  if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
    memcpy(slot->pending_binary, pcm_out, expected_bytes);
    slot->pending_binary_size = expected_bytes;
    slot->has_pending_binary = true;
  }

  iree_string_builder_reset(&service->text_scratch);
  loom_output_stream_t stream;
  loom_output_stream_for_builder(&service->text_scratch, &stream);
  loom_json_object_writer_t obj;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &obj));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &obj, IREE_SV("type"), IREE_SV("frame.meta")));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &obj, IREE_SV("session_id"), iree_make_cstring_view(slot->session_id)));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_uint64_field(&obj, IREE_SV("frame_index"), idx));
  IREE_RETURN_IF_ERROR(loom_json_object_write_int32_field(
      &obj, IREE_SV("token_id"), result.token_id));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_bool_field(&obj, IREE_SV("pad"), result.pad));
  IREE_RETURN_IF_ERROR(
      loom_json_object_write_bool_field(&obj, IREE_SV("eop"), result.eop));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &obj, IREE_SV("text"),
      iree_string_builder_view(&service->decode_scratch)));
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(&obj, IREE_SV("in_rms")));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      &service->text_scratch, "%.6f", isfinite(in_rms) ? in_rms : 0.0));
  IREE_RETURN_IF_ERROR(loom_json_object_begin_field(&obj, IREE_SV("out_rms")));
  const double out_rms =
      isfinite(result.out_rms) ? (double)result.out_rms : 0.0;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(&service->text_scratch,
                                                         "%.6f", out_rms));
  IREE_RETURN_IF_ERROR(loom_json_object_write_int64_field(
      &obj, IREE_SV("server_step_us"), elapsed_us));
  IREE_RETURN_IF_ERROR(loom_json_object_end(&obj));
  return loom_serve_realtime_try_send_text(
      slot, iree_string_builder_view(&service->text_scratch), out_closed);
}

static iree_status_t loom_serve_realtime_advance(
    void* self, loom_runtime_service_flags_t flags, bool* out_progress) {
  loom_serve_realtime_service_t* service = self;
  *out_progress = false;
  const bool stopping =
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  const iree_host_size_t frame_bytes =
      (iree_host_size_t)service->frame_samples * sizeof(float);

  iree_status_t advance_status = iree_ok_status();
  bool ran_model = false;
  const uint32_t start = service->next_slot % service->max_sessions;
  for (uint32_t offset = 0; offset < service->max_sessions; ++offset) {
    const uint32_t idx = (start + offset) % service->max_sessions;
    loom_serve_realtime_slot_t* slot = &service->slots[idx];
    if (!slot->socket) continue;

    // 1. Flush any deferred control/close reply before consuming new input.
    bool closed = false;
    iree_status_t flush_st =
        loom_serve_realtime_flush_pending(slot, out_progress, &closed);
    if (!iree_status_is_ok(flush_st) || closed) {
      if (!iree_status_is_ok(flush_st)) {
        iree_status_ignore(flush_st);
        slot->session_failed = true;
      }
      loom_serve_realtime_close_slot(service, slot, /*abort_now=*/true);
      *out_progress = true;
      continue;
    }

    // 2. Under STOPPING, issue Close(1001) once without launching model work
    //    and let the peer's Close echo complete orderly finish(), with a
    //    bounded 2s deadline so an unresponsive peer cannot wedge shutdown.
    if (stopping && !slot->stopping_initiated) {
      slot->stopping_initiated = true;
      slot->stopping_deadline_ns = iree_time_now() + 2000000000LL;
      iree_status_t close_st = loom_serve_realtime_try_send_close(
          slot, 1001, IREE_SV("service stopping"), &closed);
      if (!iree_status_is_ok(close_st) || closed) {
        iree_status_ignore(close_st);
        loom_serve_realtime_close_slot(service, slot, /*abort_now=*/true);
        *out_progress = true;
        continue;
      }
      *out_progress = true;
    } else if (stopping && slot->stopping_deadline_ns > 0 &&
               iree_time_now() >= slot->stopping_deadline_ns) {
      loom_serve_realtime_close_slot(service, slot, /*abort_now=*/true);
      *out_progress = true;
      continue;
    }

    // 3. Drain queued messages before checking !is_open so a peer's final
    //    Close frame is always observed for orderly finish().
    const uint32_t kMaxControlFramesPerTurn = 8u;
    uint32_t control_frames = 0;
    bool slot_closed = false;
    while (!slot->has_pending_close) {
      const bool closing_only = stopping || slot->local_closing;
      const bool can_send_pcm =
          !slot->has_pending_binary && !slot->has_pending_text &&
          !closing_only &&
          loom_serve_websocket_can_send(slot->socket, frame_bytes);
      const bool allow_ping =
          !closing_only && !slot->has_pending_pong &&
          control_frames < kMaxControlFramesPerTurn &&
          loom_serve_websocket_can_send(slot->socket, 125u);
      loom_serve_websocket_message_type_t type = LOOM_SERVE_WEBSOCKET_TEXT;
      iree_const_byte_span_t payload = iree_const_byte_span_empty();
      loom_serve_websocket_message_t* msg = NULL;
      // CLOSE always bypasses backpressure; PING is deferred when send credit
      // cannot guarantee a PONG or once the per-turn control cap is reached.
      msg = loom_serve_websocket_take_control_filtered(slot->socket, allow_ping,
                                                       &type, &payload);
      if (msg && (type == LOOM_SERVE_WEBSOCKET_PING ||
                  type == LOOM_SERVE_WEBSOCKET_CLOSE)) {
        ++control_frames;
      }
      if (!msg) {
        if (control_frames >= kMaxControlFramesPerTurn) {
          break;
        }
        loom_serve_websocket_message_type_t next_type =
            LOOM_SERVE_WEBSOCKET_TEXT;
        if (!loom_serve_websocket_peek_type(slot->socket, &next_type)) {
          break;
        }
        if (next_type == LOOM_SERVE_WEBSOCKET_BINARY &&
            (!can_send_pcm || ran_model)) {
          break;
        }
        if (next_type == LOOM_SERVE_WEBSOCKET_TEXT && !closing_only &&
            (ran_model || slot->has_pending_binary || slot->has_pending_text)) {
          break;
        }
        msg = loom_serve_websocket_take(slot->socket, &type, &payload);
        if (!msg) {
          break;
        }
      }

      iree_status_t status = iree_ok_status();
      bool msg_ran_model = false;
      bool backend_error = false;
      if (type == LOOM_SERVE_WEBSOCKET_CLOSE) {
        bool orderly = slot->local_closing;
        if (!slot->local_closing) {
          loom_serve_transport_delivery_t delivery =
              LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
          iree_status_t reply_st =
              loom_serve_websocket_reply_close(slot->socket, msg, &delivery);
          orderly = iree_status_is_ok(reply_st) &&
                    delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
          iree_status_ignore(reply_st);
          slot->local_closing = true;
        }
        loom_serve_websocket_message_release(msg);
        loom_serve_realtime_close_slot(service, slot, /*abort_now=*/!orderly);
        *out_progress = true;
        slot_closed = true;
        break;
      } else if (type == LOOM_SERVE_WEBSOCKET_PING && !closing_only) {
        loom_serve_transport_delivery_t delivery =
            LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
        status = loom_serve_websocket_send(
            slot->socket, LOOM_SERVE_WEBSOCKET_PONG, payload, &delivery);
        if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
          closed = true;
        } else if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED &&
                   payload.data_length <= sizeof(slot->pending_pong)) {
          if (payload.data_length > 0) {
            memcpy(slot->pending_pong, payload.data, payload.data_length);
          }
          slot->pending_pong_len = payload.data_length;
          slot->has_pending_pong = true;
        }
        *out_progress = true;
      } else if (type == LOOM_SERVE_WEBSOCKET_TEXT && !closing_only) {
        status = loom_serve_realtime_handle_text(
            service, slot,
            iree_make_string_view((const char*)payload.data,
                                  payload.data_length),
            out_progress, &closed, &msg_ran_model, &backend_error);
      } else if (type == LOOM_SERVE_WEBSOCKET_BINARY && !closing_only) {
        status = loom_serve_realtime_handle_binary(
            service, slot, payload, out_progress, &closed, &msg_ran_model,
            &backend_error);
      }
      loom_serve_websocket_message_release(msg);

      if (!iree_status_is_ok(status)) {
        slot->session_failed = true;
        loom_serve_realtime_close_slot(service, slot, /*abort_now=*/true);
        *out_progress = true;
        slot_closed = true;
        if (backend_error) {
          service->next_slot = (idx + 1u) % service->max_sessions;
          advance_status = iree_status_join(advance_status, status);
          break;
        }
        iree_status_ignore(status);
        break;
      }
      if (closed) {
        loom_serve_realtime_close_slot(service, slot, /*abort_now=*/true);
        *out_progress = true;
        slot_closed = true;
        break;
      }
      if (msg_ran_model) {
        ran_model = true;
        service->next_slot = (idx + 1u) % service->max_sessions;
        break;
      }
    }

    if (!slot_closed && slot->socket &&
        !loom_serve_websocket_is_open(slot->socket)) {
      loom_serve_realtime_close_slot(service, slot, /*abort_now=*/true);
      *out_progress = true;
    }
    if (!iree_status_is_ok(advance_status)) {
      break;
    }
  }
  if (service->stop_timer_initialized) {
    bool has_stopping_socket = false;
    for (uint32_t i = 0; i < service->max_sessions; ++i) {
      if (service->slots[i].socket && service->slots[i].stopping_initiated) {
        has_stopping_socket = true;
        break;
      }
    }
    const bool timer_fatal = !iree_status_is_ok(advance_status);
    bool timer_progress = false;
    bool timer_tick = false;
    iree_status_t timer_status = iree_ok_status();
    if (has_stopping_socket && !timer_fatal) {
      timer_status = loom_runtime_timer_advance(
          &service->stop_timer, /*stopping=*/false, /*enabled=*/true,
          &timer_progress, &timer_tick);
    } else if (stopping || timer_fatal ||
               loom_runtime_timer_is_pending(&service->stop_timer)) {
      timer_status = loom_runtime_timer_advance(
          &service->stop_timer, /*stopping=*/stopping || timer_fatal,
          /*enabled=*/false, &timer_progress, &timer_tick);
    }
    if (!iree_status_is_ok(timer_status)) {
      // Abort stopping slots rather than leaving shutdown wedged on a failed
      // timer arm/stop operation.
      for (uint32_t i = 0; i < service->max_sessions; ++i) {
        if (service->slots[i].socket && service->slots[i].stopping_initiated) {
          loom_serve_realtime_close_slot(service, &service->slots[i],
                                         /*abort_now=*/true);
          *out_progress = true;
        }
      }
      advance_status = iree_status_join(advance_status, timer_status);
    }
    *out_progress |= timer_progress;
  }
  return advance_status;
}

static void loom_serve_realtime_http_accept(
    void* self, loom_serve_http_claim_t* claim,
    loom_runtime_service_flags_t flags) {
  loom_serve_realtime_service_t* service = self;
  ++service->counters.requests;
  if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
    ++service->counters.rejected;
    loom_serve_realtime_http_reject(
        claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
        IREE_SV("service_stopping"), IREE_SV("realtime service is stopping"),
        service->host_allocator);
    return;
  }

  loom_serve_realtime_slot_t* free_slot = NULL;
  for (uint32_t i = 0; i < service->max_sessions; ++i) {
    if (!service->slots[i].socket) {
      free_slot = &service->slots[i];
      break;
    }
  }
  if (!free_slot) {
    ++service->counters.rejected;
    loom_serve_realtime_http_reject(
        claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
        IREE_SV("capacity_exhausted"),
        IREE_SV("realtime service session capacity reached"),
        service->host_allocator);
    return;
  }

  loom_serve_websocket_handshake_t handshake;
  iree_status_t status = loom_serve_websocket_handshake_prepare(
      claim, IREE_SV("loom.realtime.v1"), &handshake);
  if (!iree_status_is_ok(status)) {
    const bool forbidden = iree_status_is_permission_denied(status);
    iree_status_ignore(status);
    ++service->counters.rejected;
    loom_serve_realtime_http_reject(
        claim,
        forbidden ? LOOM_SERVE_HTTP_STATUS_FORBIDDEN
                  : LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        forbidden ? IREE_SV("origin_forbidden") : IREE_SV("invalid_upgrade"),
        forbidden ? IREE_SV("websocket origin rejected")
                  : IREE_SV("invalid websocket upgrade for /v1/realtime"),
        service->host_allocator);
    return;
  }

  uint8_t* decode_storage = NULL;
  iree_host_size_t decode_storage_size = 0;
  if (service->tokenizer) {
    status = iree_tokenizer_decode_state_calculate_size(service->tokenizer,
                                                        &decode_storage_size);
    if (iree_status_is_ok(status) && decode_storage_size > 0) {
      status = iree_allocator_malloc(service->host_allocator,
                                     decode_storage_size,
                                     (void**)&decode_storage);
    }
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      ++service->counters.failed;
      loom_serve_realtime_http_reject(
          claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
          IREE_SV("decoder_allocation_failed"),
          IREE_SV("failed to allocate realtime tokenizer decoder state"),
          service->host_allocator);
      return;
    }
  }

  void* session_handle = NULL;
  if (service->backend.create_session) {
    status = service->backend.create_session(service->backend.self,
                                             &session_handle);
    if (!iree_status_is_ok(status) || !session_handle) {
      iree_status_ignore(status);
      if (decode_storage) {
        iree_allocator_free(service->host_allocator, decode_storage);
      }
      ++service->counters.failed;
      loom_serve_realtime_http_reject(
          claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
          IREE_SV("session_allocation_failed"),
          IREE_SV("failed to allocate realtime session state"),
          service->host_allocator);
      return;
    }
  }

  loom_serve_websocket_limits_t limits = loom_serve_websocket_limits_default();
  loom_serve_websocket_t* socket = NULL;
  status = loom_serve_websocket_accept(claim, &handshake, limits,
                                       service->host_allocator, &socket);
  if (!iree_status_is_ok(status) || !socket) {
    if (!iree_status_is_ok(status)) {
      ++service->counters.failed;
      iree_status_ignore(status);
    } else {
      ++service->counters.cancelled;
    }
    if (decode_storage) {
      iree_allocator_free(service->host_allocator, decode_storage);
    }
    if (session_handle && service->backend.destroy_session) {
      service->backend.destroy_session(service->backend.self, session_handle);
    }
    return;
  }

  free_slot->socket = socket;
  free_slot->session_handle = session_handle;
  free_slot->decode_storage = decode_storage;
  free_slot->decode_storage_size = decode_storage_size;
  free_slot->decode_state = NULL;
  free_slot->session_started = false;
  free_slot->session_completed = false;
  free_slot->session_failed = false;
  free_slot->barge_in_pending = false;
  free_slot->local_closing = false;
  free_slot->stopping_initiated = false;
  free_slot->has_pending_binary = false;
  free_slot->has_pending_text = false;
  free_slot->stopping_deadline_ns = 0;
  free_slot->has_pending_close = false;
  free_slot->frame_index = 0;
  iree_snprintf(free_slot->session_id, sizeof(free_slot->session_id),
                "rt-%" PRIu64, ++service->next_session_seq);
  if (service->observer.wake) {
    service->observer.wake(service->observer.user_data);
  }
}

iree_status_t loom_serve_realtime_service_allocate(
    const loom_serve_realtime_service_options_t* options,
    iree_allocator_t host_allocator,
    loom_serve_realtime_service_t** out_service) {
  *out_service = NULL;
  if (!options || !options->name.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime service requires a nonempty name");
  }
  const uint32_t sample_rate =
      options->sample_rate ? options->sample_rate
                           : LOOM_SERVE_REALTIME_DEFAULT_SAMPLE_RATE;
  if (sample_rate < LOOM_SERVE_REALTIME_MIN_SAMPLE_RATE ||
      sample_rate > LOOM_SERVE_REALTIME_MAX_SAMPLE_RATE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime sample_rate %u out of range [%u, %u]",
                            sample_rate,
                            (unsigned)LOOM_SERVE_REALTIME_MIN_SAMPLE_RATE,
                            (unsigned)LOOM_SERVE_REALTIME_MAX_SAMPLE_RATE);
  }
  const uint32_t frame_samples =
      options->frame_samples ? options->frame_samples
                             : LOOM_SERVE_REALTIME_DEFAULT_FRAME_SAMPLES;
  if (frame_samples > LOOM_SERVE_REALTIME_MAX_FRAME_SAMPLES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime frame_samples %u exceeds limit (%u)",
                            frame_samples,
                            (unsigned)LOOM_SERVE_REALTIME_MAX_FRAME_SAMPLES);
  }
  const uint32_t max_sessions =
      options->max_sessions ? options->max_sessions
                            : LOOM_SERVE_REALTIME_DEFAULT_MAX_SESSIONS;
  if (max_sessions > LOOM_SERVE_REALTIME_HARD_MAX_SESSIONS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "realtime max_sessions %u exceeds limit (%u)",
                            max_sessions,
                            (unsigned)LOOM_SERVE_REALTIME_HARD_MAX_SESSIONS);
  }
  if (options->pad_token_id < -1 || options->eop_token_id < -1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pad_token_id and eop_token_id must be >= -1");
  }

  loom_serve_realtime_service_t* service = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*service),
                                             (void**)&service));
  memset(service, 0, sizeof(*service));
  service->host_allocator = host_allocator;
  service->name = options->name;
  service->sample_rate = sample_rate;
  service->frame_samples = frame_samples;
  service->max_sessions = max_sessions;
  service->pad_token_id = options->pad_token_id;
  service->eop_token_id = options->eop_token_id;
  service->tokenizer = options->tokenizer;
  service->backend = options->backend;
  iree_string_builder_initialize(host_allocator, &service->text_scratch);
  iree_string_builder_initialize(host_allocator, &service->decode_scratch);

  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, max_sessions, sizeof(*service->slots),
      (void**)&service->slots);
  if (iree_status_is_ok(status)) {
    memset(service->slots, 0, max_sessions * sizeof(*service->slots));
    const iree_host_size_t frame_bytes =
        (iree_host_size_t)frame_samples * sizeof(float);
    for (uint32_t i = 0; i < max_sessions; ++i) {
      iree_string_builder_initialize(host_allocator,
                                     &service->slots[i].pending_text);
      if (iree_status_is_ok(status)) {
        status = iree_allocator_malloc(
            host_allocator, frame_bytes,
            (void**)&service->slots[i].pending_binary);
      }
    }
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc_array(
          host_allocator, frame_samples, sizeof(float),
          (void**)&service->pcm_in_scratch);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        host_allocator, frame_samples, sizeof(float),
        (void**)&service->pcm_out_scratch);
  }
  if (iree_status_is_ok(status) && options->proactor) {
    service->proactor = options->proactor;
    loom_runtime_timer_initialize(&service->stop_timer);
    loom_runtime_timer_configure(&service->stop_timer, service->proactor,
                                 250000000LL);
    service->stop_timer_initialized = true;
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_realtime_service_free(service);
    return status;
  }
  *out_service = service;
  return iree_ok_status();
}

void loom_serve_realtime_service_free(loom_serve_realtime_service_t* service) {
  if (!service) return;
  if (service->slots) {
    for (uint32_t i = 0; i < service->max_sessions; ++i) {
      loom_serve_realtime_close_slot(service, &service->slots[i],
                                     /*abort_now=*/true);
      iree_allocator_free(service->host_allocator,
                          service->slots[i].pending_binary);
      service->slots[i].pending_binary = NULL;
      iree_string_builder_deinitialize(&service->slots[i].pending_text);
    }
    iree_allocator_free(service->host_allocator, service->slots);
    service->slots = NULL;
  }
  iree_string_builder_deinitialize(&service->decode_scratch);
  iree_string_builder_deinitialize(&service->text_scratch);
  iree_allocator_free(service->host_allocator, service->pcm_in_scratch);
  iree_allocator_free(service->host_allocator, service->pcm_out_scratch);
  if (service->stop_timer_initialized) {
    if (loom_runtime_timer_is_pending(&service->stop_timer)) {
      bool timer_progress = false;
      bool timer_tick = false;
      iree_status_ignore(loom_runtime_timer_advance(
          &service->stop_timer, /*stopping=*/true, /*enabled=*/false,
          &timer_progress, &timer_tick));
      for (int i = 0;
           i < 500 && loom_runtime_timer_is_pending(&service->stop_timer);
           ++i) {
        usleep(1000);
        iree_status_ignore(loom_runtime_timer_advance(
            &service->stop_timer, /*stopping=*/true, /*enabled=*/false,
            &timer_progress, &timer_tick));
      }
    }
    loom_runtime_timer_deinitialize(&service->stop_timer);
    service->stop_timer_initialized = false;
  }
  iree_allocator_free(service->host_allocator, service);
}

static loom_service_snapshot_t loom_serve_realtime_snapshot(void* self) {
  loom_serve_realtime_service_t* service = self;
  loom_service_snapshot_t snapshot = {.phase = "idle"};
  for (uint32_t i = 0; i < service->max_sessions; ++i) {
    if (service->slots[i].socket == NULL) continue;
    if (service->slots[i].session_started) {
      ++snapshot.active_requests;
    } else {
      ++snapshot.queued_requests;
    }
  }
  snapshot.phase = snapshot.active_requests   ? "streaming"
                   : snapshot.queued_requests ? "connected"
                                              : "idle";
  return snapshot;
}

loom_serve_service_t loom_serve_realtime_service_interface(
    loom_serve_realtime_service_t* service) {
  static const loom_runtime_service_vtable_t vtable = {
      .set_observer = loom_serve_realtime_set_observer,
      .has_requests = loom_serve_realtime_has_requests,
      .is_pending = loom_serve_realtime_is_pending,
      .is_active = loom_serve_realtime_is_active,
      .advance = loom_serve_realtime_advance,
  };
  static const iree_string_view_t io_audio[] = {IREE_SVL("audio")};
  static const iree_string_view_t out_audio_text[] = {IREE_SVL("audio"),
                                                      IREE_SVL("text")};
  return (loom_serve_service_t){
      .name = service->name,
      .runtime = {.self = service, .vtable = &vtable},
      .http = {.self = service,
               .endpoint =
                   loom_serve_service_endpoint(LOOM_SERVICE_KIND_REALTIME),
               .accept = loom_serve_realtime_http_accept},
      .kind = LOOM_SERVICE_KIND_REALTIME,
      .snapshot = loom_serve_realtime_snapshot,
      .telemetry = {.counters = &service->counters, .latency = NULL},
      .capabilities = {
          .input_modalities = {IREE_ARRAYSIZE(io_audio), io_audio},
          .output_modalities = {IREE_ARRAYSIZE(out_audio_text), out_audio_text},
      }};
}
