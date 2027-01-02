// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TAP_STORE_H_
#define LOOM_SERVE_SERVICE_TAP_STORE_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "loom/serve/service/text/capture.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fixed buffer capacity for a server-minted opaque tap handle:
// "tap_" (4) + 32 lowercase hex digits (128-bit CSPRNG) + NUL (1) = 37 bytes.
#define LOOM_SERVE_TAP_ID_MAX_BYTES 40u
#define LOOM_SERVE_TAP_ID_RANDOM_BYTES 16u
#define LOOM_SERVE_TAP_ID_LENGTH (4u + LOOM_SERVE_TAP_ID_RANDOM_BYTES * 2u)
#define LOOM_SERVE_TAP_MODEL_NAME_MAX_BYTES 128u
#define LOOM_SERVE_TAP_STORE_DEFAULT_MAX_ENTRIES 8u
#define LOOM_SERVE_TAP_STORE_DEFAULT_TTL_NS (30ull * 1000000000ull)
#define LOOM_SERVE_TAP_STORE_DEFAULT_MAX_TOTAL_BYTES (64ull * 1024ull * 1024ull)
#define LOOM_SERVE_TAP_DTYPE_F32 0u

// Returns element size in bytes for a recognized tap dtype, or 0 if unknown.
iree_host_size_t loom_serve_tap_dtype_element_size(uint32_t dtype);

// Immutable producer metadata bound to every cached tap entry and validated on
// acquire to prevent cross-device or shape/layer confusion.
typedef struct loom_serve_tap_metadata_t {
  // NUL-terminated producer model name (used for model-scoped invalidation).
  char producer_model[LOOM_SERVE_TAP_MODEL_NAME_MAX_BYTES];
  // Opaque owning device identity (compared by pointer equality).
  const void* device;
  // Transformer layer index exported by the producer.
  uint32_t layer;
  // Feature dimension per token row.
  uint32_t dim;
  // Element dtype code (producer/consumer contract, e.g., 0 = F32).
  uint32_t dtype;
  // Number of token rows represented by the span.
  uint32_t token_count;
} loom_serve_tap_metadata_t;

typedef struct loom_serve_tap_store_options_t {
  // Maximum concurrent cached captures (0 uses DEFAULT_MAX_ENTRIES).
  iree_host_size_t max_entries;
  // Time-to-live in nanoseconds (0 uses DEFAULT_TTL_NS; negative is invalid).
  iree_duration_t ttl_ns;
  // Aggregate byte budget across retained capture spans (0 uses default).
  iree_device_size_t max_total_bytes;
} loom_serve_tap_store_options_t;

typedef struct loom_serve_tap_store_t loom_serve_tap_store_t;

// Allocates a thread-safe bounded cache of device-resident captures.
// Rejects negative ttl_ns with INVALID_ARGUMENT.
iree_status_t loom_serve_tap_store_create(
    const loom_serve_tap_store_options_t* options,
    iree_allocator_t host_allocator, loom_serve_tap_store_t** out_store);

// Releases every retained capture and frees the store. NULL is accepted.
void loom_serve_tap_store_destroy(loom_serve_tap_store_t* store);

// Retains |capture| (span |span_index|) together with |metadata| under a
// 128-bit CSPRNG "tap_<32-hex>" handle written into |out_id_buf|.
// Evicts expired and oldest-LRU entries to stay within entry and byte budgets.
// Returns RESOURCE_EXHAUSTED without evicting existing entries if this single
// capture exceeds max_total_bytes.
iree_status_t loom_serve_tap_store_put(
    loom_serve_tap_store_t* store, iree_time_t now_ns,
    loom_serve_text_capture_t* capture, iree_host_size_t span_index,
    const loom_serve_tap_metadata_t* metadata, char* out_id_buf,
    iree_host_size_t out_id_cap);

// Looks up |tap_id| in constant time after evicting expired entries. On hit,
// validates exact equality against (expected_device, expected_layer,
// expected_dim, expected_dtype), retains the capture, optionally copies
// metadata into |out_metadata|, and updates LRU order.
// Returns NOT_FOUND on missing/expired handles and INVALID_ARGUMENT on
// metadata mismatch.
iree_status_t loom_serve_tap_store_acquire(
    loom_serve_tap_store_t* store, iree_time_t now_ns,
    iree_string_view_t tap_id, const void* expected_device,
    uint32_t expected_layer, uint32_t expected_dim, uint32_t expected_dtype,
    loom_serve_text_capture_t** out_capture, iree_host_size_t* out_span_index,
    loom_serve_tap_metadata_t* out_metadata);

// Immediately releases all cached captures. NULL is accepted.
void loom_serve_tap_store_trim(loom_serve_tap_store_t* store);

// Immediately releases cached captures owned by |device|. NULL is accepted.
void loom_serve_tap_store_trim_device(loom_serve_tap_store_t* store,
                                      const void* device);

// Immediately releases cached captures produced by |model_name|.
// NULL store or empty model_name is a no-op.
void loom_serve_tap_store_invalidate_model(loom_serve_tap_store_t* store,
                                           iree_string_view_t model_name);

iree_host_size_t loom_serve_tap_store_entry_count(
    loom_serve_tap_store_t* store);
iree_device_size_t loom_serve_tap_store_total_bytes(
    loom_serve_tap_store_t* store);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TAP_STORE_H_
