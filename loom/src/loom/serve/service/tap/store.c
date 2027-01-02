// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/tap/store.h"

#include <string.h>

#include "iree/base/internal/csprng.h"
#include "iree/base/threading/mutex.h"

typedef struct loom_serve_tap_entry_t {
  char id[LOOM_SERVE_TAP_ID_MAX_BYTES];
  iree_host_size_t id_length;
  loom_serve_text_capture_t* capture;
  iree_host_size_t span_index;
  iree_device_size_t byte_length;
  loom_serve_tap_metadata_t metadata;
  iree_time_t created_at_ns;
  uint64_t last_access_serial;
} loom_serve_tap_entry_t;

struct loom_serve_tap_store_t {
  iree_allocator_t host_allocator;
  iree_slim_mutex_t mutex;
  iree_host_size_t max_entries;
  iree_duration_t ttl_ns;
  iree_device_size_t max_total_bytes;
  iree_device_size_t total_bytes;
  uint64_t access_serial;
  iree_host_size_t count;
  loom_serve_tap_entry_t* entries;
};

static void loom_serve_tap_entry_release(loom_serve_tap_entry_t* entry) {
  loom_serve_text_capture_release(entry->capture);
  memset(entry, 0, sizeof(*entry));
}

static void loom_serve_tap_store_remove_at_locked(loom_serve_tap_store_t* store,
                                                  iree_host_size_t index) {
  loom_serve_tap_entry_t* entry = &store->entries[index];
  store->total_bytes -= entry->byte_length;
  loom_serve_tap_entry_release(entry);
  if (index + 1 < store->count) {
    memmove(&store->entries[index], &store->entries[index + 1],
            (store->count - index - 1) * sizeof(*entry));
  }
  --store->count;
}

static void loom_serve_tap_store_evict_expired_locked(
    loom_serve_tap_store_t* store, iree_time_t now_ns) {
  iree_host_size_t i = 0;
  while (i < store->count) {
    const iree_time_t created_at_ns = store->entries[i].created_at_ns;
    if (now_ns >= created_at_ns &&
        ((uint64_t)now_ns - (uint64_t)created_at_ns) >=
            (uint64_t)store->ttl_ns) {
      loom_serve_tap_store_remove_at_locked(store, i);
    } else {
      ++i;
    }
  }
}

static void loom_serve_tap_store_evict_lru_locked(
    loom_serve_tap_store_t* store) {
  if (!store->count) {
    return;
  }
  iree_host_size_t oldest = 0;
  for (iree_host_size_t i = 1; i < store->count; ++i) {
    if (store->entries[i].last_access_serial <
        store->entries[oldest].last_access_serial) {
      oldest = i;
    }
  }
  loom_serve_tap_store_remove_at_locked(store, oldest);
}

static void loom_serve_tap_format_hex_id(
    const uint8_t random_bytes[LOOM_SERVE_TAP_ID_RANDOM_BYTES],
    char out_id[LOOM_SERVE_TAP_ID_MAX_BYTES]) {
  static const char kHex[] = "0123456789abcdef";
  out_id[0] = 't';
  out_id[1] = 'a';
  out_id[2] = 'p';
  out_id[3] = '_';
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TAP_ID_RANDOM_BYTES; ++i) {
    out_id[4 + i * 2] = kHex[(random_bytes[i] >> 4) & 0x0Fu];
    out_id[4 + i * 2 + 1] = kHex[random_bytes[i] & 0x0Fu];
  }
  out_id[LOOM_SERVE_TAP_ID_LENGTH] = '\0';
}

iree_host_size_t loom_serve_tap_dtype_element_size(uint32_t dtype) {
  switch (dtype) {
    case LOOM_SERVE_TAP_DTYPE_F32:
      return sizeof(float);
    default:
      return 0;
  }
}

static bool loom_serve_tap_id_equal_constant_time(const char* stored,
                                                  iree_host_size_t stored_len,
                                                  iree_string_view_t query) {
  const iree_host_size_t len = LOOM_SERVE_TAP_ID_LENGTH;
  uint8_t diff = (uint8_t)((stored_len != len) | (query.size != len) |
                           (query.data == NULL));
  for (iree_host_size_t i = 0; i < len; ++i) {
    const uint8_t a = i < stored_len ? (uint8_t)stored[i] : 0u;
    const uint8_t b =
        (query.data && i < query.size) ? (uint8_t)query.data[i] : 0u;
    diff |= (uint8_t)(a ^ b);
  }
  return diff == 0u;
}

iree_status_t loom_serve_tap_store_create(
    const loom_serve_tap_store_options_t* options,
    iree_allocator_t host_allocator, loom_serve_tap_store_t** out_store) {
  if (!out_store) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_store must not be null");
  }
  *out_store = NULL;
  if (options && options->ttl_ns < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tap store ttl_ns must not be negative");
  }
  const iree_host_size_t max_entries =
      (options && options->max_entries)
          ? options->max_entries
          : LOOM_SERVE_TAP_STORE_DEFAULT_MAX_ENTRIES;
  const iree_duration_t ttl_ns =
      (options && options->ttl_ns > 0)
          ? options->ttl_ns
          : (iree_duration_t)LOOM_SERVE_TAP_STORE_DEFAULT_TTL_NS;
  const iree_device_size_t max_total_bytes =
      (options && options->max_total_bytes)
          ? options->max_total_bytes
          : LOOM_SERVE_TAP_STORE_DEFAULT_MAX_TOTAL_BYTES;
  if (ttl_ns <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tap store ttl_ns must be positive");
  }

  loom_serve_tap_store_t* store = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*store), (void**)&store));
  memset(store, 0, sizeof(*store));
  store->host_allocator = host_allocator;
  store->max_entries = max_entries;
  store->ttl_ns = ttl_ns;
  store->max_total_bytes = max_total_bytes;
  iree_slim_mutex_initialize(&store->mutex);

  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, max_entries, sizeof(*store->entries),
      (void**)&store->entries);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_deinitialize(&store->mutex);
    iree_allocator_free(host_allocator, store);
    return status;
  }
  memset(store->entries, 0, max_entries * sizeof(*store->entries));
  *out_store = store;
  return iree_ok_status();
}

void loom_serve_tap_store_destroy(loom_serve_tap_store_t* store) {
  if (!store) {
    return;
  }
  loom_serve_tap_store_trim(store);
  iree_slim_mutex_deinitialize(&store->mutex);
  iree_allocator_t allocator = store->host_allocator;
  iree_allocator_free(allocator, store->entries);
  iree_allocator_free(allocator, store);
}

iree_status_t loom_serve_tap_store_put(
    loom_serve_tap_store_t* store, iree_time_t now_ns,
    loom_serve_text_capture_t* capture, iree_host_size_t span_index,
    const loom_serve_tap_metadata_t* metadata, char* out_id_buf,
    iree_host_size_t out_id_cap) {
  if (!store || !capture || !metadata || !out_id_buf ||
      out_id_cap < LOOM_SERVE_TAP_ID_MAX_BYTES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid arguments for tap_store_put");
  }
  if (!metadata->device || !metadata->dim || !metadata->token_count ||
      !metadata->producer_model[0] ||
      memchr(metadata->producer_model, '\0',
             sizeof(metadata->producer_model)) == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tap capture metadata is incomplete or invalid");
  }
  if (span_index >= loom_serve_text_capture_span_count(capture)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "tap span %" PRIhsz " exceeds capture span count %" PRIhsz, span_index,
        loom_serve_text_capture_span_count(capture));
  }
  const iree_hal_buffer_ref_t span_ref =
      loom_serve_text_capture_span(capture, span_index);
  const iree_device_size_t byte_length = span_ref.length;
  if (!byte_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tap capture span must be nonempty");
  }
  const iree_host_size_t element_size =
      loom_serve_tap_dtype_element_size(metadata->dtype);
  if (element_size > 0) {
    const uint64_t dim = (uint64_t)metadata->dim;
    const uint64_t tokens = (uint64_t)metadata->token_count;
    if (dim > UINT64_MAX / (uint64_t)element_size ||
        tokens > UINT64_MAX / (dim * (uint64_t)element_size) ||
        (uint64_t)byte_length != tokens * dim * (uint64_t)element_size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tap capture byte length %" PRIdsz
          " does not match token_count=%" PRIu32 " dim=%" PRIu32
          " dtype=%" PRIu32,
          byte_length, metadata->token_count, metadata->dim, metadata->dtype);
    }
  }
  if (byte_length > store->max_total_bytes) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "tap capture size %" PRIdsz
                            " exceeds store budget %" PRIdsz,
                            byte_length, store->max_total_bytes);
  }

  uint8_t random_bytes[LOOM_SERVE_TAP_ID_RANDOM_BYTES];
  IREE_RETURN_IF_ERROR(iree_csprng_fill(
      iree_make_byte_span(random_bytes, sizeof(random_bytes))));
  char id_buf[LOOM_SERVE_TAP_ID_MAX_BYTES];
  loom_serve_tap_format_hex_id(random_bytes, id_buf);

  iree_slim_mutex_lock(&store->mutex);
  loom_serve_tap_store_evict_expired_locked(store, now_ns);
  while (store->count > 0 &&
         (store->count >= store->max_entries ||
          byte_length > store->max_total_bytes - store->total_bytes)) {
    loom_serve_tap_store_evict_lru_locked(store);
  }
  const uint64_t serial = store->access_serial++;
  loom_serve_text_capture_retain(capture);
  loom_serve_tap_entry_t* slot = &store->entries[store->count++];
  memset(slot, 0, sizeof(*slot));
  memcpy(slot->id, id_buf, LOOM_SERVE_TAP_ID_LENGTH + 1);
  slot->id_length = LOOM_SERVE_TAP_ID_LENGTH;
  slot->capture = capture;
  slot->span_index = span_index;
  slot->byte_length = byte_length;
  slot->metadata = *metadata;
  slot->created_at_ns = now_ns;
  slot->last_access_serial = serial;
  store->total_bytes += byte_length;
  iree_slim_mutex_unlock(&store->mutex);

  memcpy(out_id_buf, id_buf, LOOM_SERVE_TAP_ID_LENGTH + 1);
  return iree_ok_status();
}

iree_status_t loom_serve_tap_store_acquire(
    loom_serve_tap_store_t* store, iree_time_t now_ns,
    iree_string_view_t tap_id, const void* expected_device,
    uint32_t expected_layer, uint32_t expected_dim, uint32_t expected_dtype,
    loom_serve_text_capture_t** out_capture, iree_host_size_t* out_span_index,
    loom_serve_tap_metadata_t* out_metadata) {
  if (out_capture) {
    *out_capture = NULL;
  }
  if (out_span_index) {
    *out_span_index = 0;
  }
  if (out_metadata) {
    memset(out_metadata, 0, sizeof(*out_metadata));
  }
  if (!store || !out_capture || !out_span_index) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid arguments for tap_store_acquire");
  }
  if (!tap_id.size || !tap_id.data) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "empty tap_id");
  }

  loom_serve_text_capture_t* capture = NULL;
  iree_host_size_t span_index = 0;
  loom_serve_tap_metadata_t metadata = {0};
  iree_status_t status = iree_ok_status();

  iree_slim_mutex_lock(&store->mutex);
  loom_serve_tap_store_evict_expired_locked(store, now_ns);
  iree_host_size_t found = store->count;
  // Scan every live slot with constant-time byte compare to avoid early-exit
  // timing leaks across handles.
  for (iree_host_size_t i = 0; i < store->count; ++i) {
    if (loom_serve_tap_id_equal_constant_time(
            store->entries[i].id, store->entries[i].id_length, tap_id)) {
      found = i;
    }
  }
  if (found == store->count) {
    status =
        iree_make_status(IREE_STATUS_NOT_FOUND, "tap_id not found or expired");
  } else {
    loom_serve_tap_entry_t* entry = &store->entries[found];
    if (entry->metadata.device != expected_device ||
        entry->metadata.layer != expected_layer ||
        entry->metadata.dim != expected_dim ||
        entry->metadata.dtype != expected_dtype) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tap metadata mismatch (got layer=%" PRIu32 " dim=%" PRIu32
          " dtype=%" PRIu32 ", expected layer=%" PRIu32 " dim=%" PRIu32
          " dtype=%" PRIu32 ")",
          entry->metadata.layer, entry->metadata.dim, entry->metadata.dtype,
          expected_layer, expected_dim, expected_dtype);
    } else {
      entry->last_access_serial = store->access_serial++;
      loom_serve_text_capture_retain(entry->capture);
      capture = entry->capture;
      span_index = entry->span_index;
      metadata = entry->metadata;
    }
  }
  iree_slim_mutex_unlock(&store->mutex);

  if (iree_status_is_ok(status)) {
    *out_capture = capture;
    *out_span_index = span_index;
    if (out_metadata) {
      *out_metadata = metadata;
    }
  }
  return status;
}

void loom_serve_tap_store_trim(loom_serve_tap_store_t* store) {
  if (!store) {
    return;
  }
  iree_slim_mutex_lock(&store->mutex);
  for (iree_host_size_t i = 0; i < store->count; ++i) {
    loom_serve_tap_entry_release(&store->entries[i]);
  }
  store->count = 0;
  store->total_bytes = 0;
  iree_slim_mutex_unlock(&store->mutex);
}

void loom_serve_tap_store_trim_device(loom_serve_tap_store_t* store,
                                      const void* device) {
  if (!store || !device) {
    return;
  }
  iree_slim_mutex_lock(&store->mutex);
  iree_host_size_t i = 0;
  while (i < store->count) {
    if (store->entries[i].metadata.device == device) {
      loom_serve_tap_store_remove_at_locked(store, i);
    } else {
      ++i;
    }
  }
  iree_slim_mutex_unlock(&store->mutex);
}

void loom_serve_tap_store_invalidate_model(loom_serve_tap_store_t* store,
                                           iree_string_view_t model_name) {
  if (!store || !model_name.size || !model_name.data) {
    return;
  }
  iree_slim_mutex_lock(&store->mutex);
  iree_host_size_t i = 0;
  while (i < store->count) {
    const iree_string_view_t entry_model =
        iree_make_cstring_view(store->entries[i].metadata.producer_model);
    if (iree_string_view_equal(entry_model, model_name)) {
      loom_serve_tap_store_remove_at_locked(store, i);
    } else {
      ++i;
    }
  }
  iree_slim_mutex_unlock(&store->mutex);
}

iree_host_size_t loom_serve_tap_store_entry_count(
    loom_serve_tap_store_t* store) {
  if (!store) {
    return 0;
  }
  iree_slim_mutex_lock(&store->mutex);
  const iree_host_size_t count = store->count;
  iree_slim_mutex_unlock(&store->mutex);
  return count;
}

iree_device_size_t loom_serve_tap_store_total_bytes(
    loom_serve_tap_store_t* store) {
  if (!store) {
    return 0;
  }
  iree_slim_mutex_lock(&store->mutex);
  const iree_device_size_t bytes = store->total_bytes;
  iree_slim_mutex_unlock(&store->mutex);
  return bytes;
}
