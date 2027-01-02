// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/tap/store.h"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/text/capture.h"

namespace {

struct TrackingState {
  std::atomic<int64_t> live_allocs{0};
};

iree_status_t TrackingCtl(void* self, iree_allocator_command_t command,
                          const void* params, void** inout_ptr) {
  auto* state = static_cast<TrackingState*>(self);
  const iree_allocator_t sys = iree_allocator_system();
  if (command == IREE_ALLOCATOR_COMMAND_FREE) {
    if (inout_ptr && *inout_ptr) {
      state->live_allocs.fetch_sub(1);
    }
    return sys.ctl(sys.self, command, params, inout_ptr);
  }
  const bool was_null = (!inout_ptr || *inout_ptr == nullptr);
  iree_status_t status = sys.ctl(sys.self, command, params, inout_ptr);
  if (iree_status_is_ok(status) && inout_ptr) {
    if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
        command == IREE_ALLOCATOR_COMMAND_CALLOC ||
        (command == IREE_ALLOCATOR_COMMAND_REALLOC && was_null)) {
      if (*inout_ptr != nullptr) {
        state->live_allocs.fetch_add(1);
      }
    } else if (command == IREE_ALLOCATOR_COMMAND_REALLOC && !was_null &&
               *inout_ptr == nullptr) {
      state->live_allocs.fetch_sub(1);
    }
  }
  return status;
}

class TapStoreTest : public ::testing::Test {
 protected:
  void SetUp() override { alloc_ = iree_allocator_t{&state_, TrackingCtl}; }

  void TearDown() override {
    EXPECT_EQ(state_.live_allocs.load(), 0) << "Leaked host allocations!";
  }

  loom_serve_text_capture_t* MakeCapture(uint64_t byte_length) {
    iree_vm_buffer_t* plan = nullptr;
    IREE_EXPECT_OK(iree_vm_buffer_create(24, 8, alloc_, &plan));
    iree_byte_span_t span;
    IREE_EXPECT_OK(iree_vm_buffer_map_write(plan, 0, 24, &span));
    iree_unaligned_store_le_u64(span.data, 0);
    iree_unaligned_store_le_u64(span.data + 8, 0);
    iree_unaligned_store_le_u64(span.data + 16, byte_length);
    loom_serve_text_capture_t* capture = nullptr;
    IREE_EXPECT_OK(
        loom_serve_text_capture_create(plan, 1, byte_length, alloc_, &capture));
    iree_vm_buffer_release(plan);
    return capture;
  }

  loom_serve_tap_metadata_t MakeMeta(const char* model, const void* device,
                                     uint32_t layer = 24, uint32_t dim = 2048,
                                     uint32_t dtype = 0,
                                     uint32_t token_count = 1) {
    loom_serve_tap_metadata_t meta = {};
    strncpy(meta.producer_model, model, sizeof(meta.producer_model) - 1);
    meta.device = device;
    meta.layer = layer;
    meta.dim = dim;
    meta.dtype = dtype;
    meta.token_count = token_count;
    return meta;
  }

  TrackingState state_;
  iree_allocator_t alloc_;
  int dev_a_ = 1;
  int dev_b_ = 2;
};

TEST_F(TapStoreTest, CsprngHandleFormatAndUniqueness) {
  loom_serve_tap_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_tap_store_create(nullptr, alloc_, &store));
  loom_serve_text_capture_t* cap = MakeCapture(8192);
  auto meta = MakeMeta("thinker-a", &dev_a_);
  std::set<std::string> ids;
  for (int i = 0; i < 64; ++i) {
    char id[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
    IREE_ASSERT_OK(loom_serve_tap_store_put(store, 1000 + i, cap, 0, &meta, id,
                                            sizeof(id)));
    const std::string s(id);
    ASSERT_EQ(s.size(), LOOM_SERVE_TAP_ID_LENGTH);
    EXPECT_EQ(s.substr(0, 4), "tap_");
    for (size_t j = 4; j < s.size(); ++j) {
      EXPECT_TRUE(std::isxdigit(static_cast<unsigned char>(s[j])));
      EXPECT_FALSE(std::isupper(static_cast<unsigned char>(s[j])));
    }
    EXPECT_TRUE(ids.insert(s).second) << "Duplicate tap id: " << s;
  }
  loom_serve_text_capture_release(cap);
  loom_serve_tap_store_destroy(store);
}

TEST_F(TapStoreTest, RejectsNegativeTtl) {
  loom_serve_tap_store_options_t opts = {};
  opts.ttl_ns = -1;
  loom_serve_tap_store_t* store = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_create(&opts, alloc_, &store));
  EXPECT_EQ(store, nullptr);
}

TEST_F(TapStoreTest, HitMissAndMetadataValidation) {
  loom_serve_tap_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_tap_store_create(nullptr, alloc_, &store));
  loom_serve_text_capture_t* cap = MakeCapture(16384);
  auto meta = MakeMeta("thinker-a", &dev_a_, 24, 2048, 0, 2);
  char id[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 100, cap, 0, &meta, id, sizeof(id)));
  loom_serve_text_capture_release(cap);

  loom_serve_text_capture_t* got = nullptr;
  iree_host_size_t span_index = 99;
  loom_serve_tap_metadata_t got_meta = {};
  // Wrong device.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_acquire(
                            store, 101, iree_make_cstring_view(id), &dev_b_, 24,
                            2048, 0, &got, &span_index, &got_meta));
  // Wrong layer.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_acquire(
                            store, 101, iree_make_cstring_view(id), &dev_a_, 12,
                            2048, 0, &got, &span_index, &got_meta));
  // Wrong dim.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_acquire(
                            store, 101, iree_make_cstring_view(id), &dev_a_, 24,
                            1024, 0, &got, &span_index, &got_meta));
  // Wrong dtype.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_acquire(
                            store, 101, iree_make_cstring_view(id), &dev_a_, 24,
                            2048, 1, &got, &span_index, &got_meta));
  // Wrong handle (same length).
  std::string wrong(id);
  wrong.back() = (wrong.back() == '0') ? '1' : '0';
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_tap_store_acquire(
          store, 101, iree_make_cstring_view(wrong.c_str()), &dev_a_, 24, 2048,
          0, &got, &span_index, &got_meta));
  // Exact match.
  IREE_ASSERT_OK(loom_serve_tap_store_acquire(
      store, 101, iree_make_cstring_view(id), &dev_a_, 24, 2048, 0, &got,
      &span_index, &got_meta));
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(span_index, 0u);
  EXPECT_STREQ(got_meta.producer_model, "thinker-a");
  EXPECT_EQ(got_meta.device, &dev_a_);
  EXPECT_EQ(got_meta.token_count, 2u);
  loom_serve_text_capture_release(got);
  loom_serve_tap_store_destroy(store);
}

TEST_F(TapStoreTest, DeviceScopedTrimAndModelInvalidation) {
  loom_serve_tap_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_tap_store_create(nullptr, alloc_, &store));
  loom_serve_text_capture_t* cap = MakeCapture(8192);
  char id_a1[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  char id_a2[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  char id_b1[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  auto m_a1 = MakeMeta("model-1", &dev_a_);
  auto m_a2 = MakeMeta("model-2", &dev_a_);
  auto m_b1 = MakeMeta("model-1", &dev_b_);
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 10, cap, 0, &m_a1, id_a1, sizeof(id_a1)));
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 11, cap, 0, &m_a2, id_a2, sizeof(id_a2)));
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 12, cap, 0, &m_b1, id_b1, sizeof(id_b1)));
  loom_serve_text_capture_release(cap);
  EXPECT_EQ(loom_serve_tap_store_entry_count(store), 3u);

  // Invalidate model-1 removes id_a1 and id_b1, preserves id_a2.
  loom_serve_tap_store_invalidate_model(store, IREE_SV("model-1"));
  EXPECT_EQ(loom_serve_tap_store_entry_count(store), 1u);
  EXPECT_EQ(loom_serve_tap_store_total_bytes(store), 8192u);
  loom_serve_text_capture_t* got = nullptr;
  iree_host_size_t span_index = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_serve_tap_store_acquire(
                            store, 13, iree_make_cstring_view(id_a1), &dev_a_,
                            24, 2048, 0, &got, &span_index, nullptr));
  IREE_ASSERT_OK(loom_serve_tap_store_acquire(
      store, 13, iree_make_cstring_view(id_a2), &dev_a_, 24, 2048, 0, &got,
      &span_index, nullptr));
  loom_serve_text_capture_release(got);

  // Trim device B leaves device A intact; trim device A clears it.
  loom_serve_tap_store_trim_device(store, &dev_b_);
  EXPECT_EQ(loom_serve_tap_store_entry_count(store), 1u);
  loom_serve_tap_store_trim_device(store, &dev_a_);
  EXPECT_EQ(loom_serve_tap_store_entry_count(store), 0u);
  EXPECT_EQ(loom_serve_tap_store_total_bytes(store), 0u);
  loom_serve_tap_store_destroy(store);
}

TEST_F(TapStoreTest, TtlExpiryOverflowAndLruBudgetSafety) {
  loom_serve_tap_store_options_t opts = {};
  opts.max_entries = 2;
  opts.ttl_ns = 1000;
  opts.max_total_bytes = 20000;
  loom_serve_tap_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_tap_store_create(&opts, alloc_, &store));
  loom_serve_text_capture_t* cap = MakeCapture(8192);
  auto meta = MakeMeta("model", &dev_a_);

  // Put near INT64_MAX must not trigger signed now_ns + ttl_ns overflow.
  const iree_time_t near_max = std::numeric_limits<iree_time_t>::max() - 10;
  char id1[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  IREE_ASSERT_OK(loom_serve_tap_store_put(store, near_max, cap, 0, &meta, id1,
                                          sizeof(id1)));
  loom_serve_text_capture_t* got = nullptr;
  iree_host_size_t span_index = 0;
  IREE_ASSERT_OK(loom_serve_tap_store_acquire(
      store, near_max + 5, iree_make_cstring_view(id1), &dev_a_, 24, 2048, 0,
      &got, &span_index, nullptr));
  loom_serve_text_capture_release(got);
  loom_serve_tap_store_trim(store);

  // Expiry + LRU + oversize rejection without evicting live entries.
  char id_a[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  char id_b[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  char id_c[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 100, cap, 0, &meta, id_a, sizeof(id_a)));
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 101, cap, 0, &meta, id_b, sizeof(id_b)));
  // Touch id_a so id_b becomes LRU.
  IREE_ASSERT_OK(loom_serve_tap_store_acquire(
      store, 102, iree_make_cstring_view(id_a), &dev_a_, 24, 2048, 0, &got,
      &span_index, nullptr));
  loom_serve_text_capture_release(got);
  // Adding id_c evicts id_b.
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, 103, cap, 0, &meta, id_c, sizeof(id_c)));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_serve_tap_store_acquire(
                            store, 104, iree_make_cstring_view(id_b), &dev_a_,
                            24, 2048, 0, &got, &span_index, nullptr));
  // Oversize capture fails without evicting id_a or id_c.
  loom_serve_text_capture_t* big = MakeCapture(24576);
  auto big_meta = MakeMeta("model", &dev_a_, 24, 2048, 0, 3);
  char id_big[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_serve_tap_store_put(store, 105, big, 0, &big_meta,
                                                 id_big, sizeof(id_big)));
  EXPECT_EQ(loom_serve_tap_store_entry_count(store), 2u);
  loom_serve_text_capture_release(big);
  // Advance past TTL: both expire.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_serve_tap_store_acquire(
                            store, 1105, iree_make_cstring_view(id_a), &dev_a_,
                            24, 2048, 0, &got, &span_index, nullptr));
  EXPECT_EQ(loom_serve_tap_store_entry_count(store), 0u);
  EXPECT_EQ(loom_serve_tap_store_total_bytes(store), 0u);

  loom_serve_text_capture_release(cap);
  loom_serve_tap_store_destroy(store);
}

TEST_F(TapStoreTest, ValidatesByteLengthAgainstMetadataAndHandlesExtremeTime) {
  loom_serve_tap_store_options_t opts = {};
  opts.ttl_ns = 100;
  loom_serve_tap_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_serve_tap_store_create(&opts, alloc_, &store));

  // Byte length mismatch for F32 metadata.
  loom_serve_text_capture_t* bad_cap = MakeCapture(8192);
  auto bad_meta = MakeMeta("thinker-a", &dev_a_, 24, 2048,
                           LOOM_SERVE_TAP_DTYPE_F32, 2);
  char id[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_put(store, 0, bad_cap, 0,
                                                 &bad_meta, id, sizeof(id)));

  // Overflowing token_count * dim * sizeof(float).
  auto ovf_meta = MakeMeta("thinker-a", &dev_a_, 24, UINT32_MAX,
                           LOOM_SERVE_TAP_DTYPE_F32, UINT32_MAX);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_tap_store_put(store, 0, bad_cap, 0,
                                                 &ovf_meta, id, sizeof(id)));
  loom_serve_text_capture_release(bad_cap);

  // Extreme signed timestamp subtraction must not trigger signed overflow.
  loom_serve_text_capture_t* cap = MakeCapture(8192);
  auto meta = MakeMeta("thinker-a", &dev_a_, 24, 2048,
                       LOOM_SERVE_TAP_DTYPE_F32, 1);
  const iree_time_t min_t = std::numeric_limits<iree_time_t>::min();
  IREE_ASSERT_OK(
      loom_serve_tap_store_put(store, min_t, cap, 0, &meta, id, sizeof(id)));
  loom_serve_text_capture_release(cap);
  loom_serve_text_capture_t* got = nullptr;
  iree_host_size_t span_index = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_tap_store_acquire(
          store, std::numeric_limits<iree_time_t>::max(),
          iree_make_cstring_view(id), &dev_a_, 24, 2048,
          LOOM_SERVE_TAP_DTYPE_F32, &got, &span_index, nullptr));

  // TrackingCtl accounts for realloc(size=0) returning null.
  void* ptr = nullptr;
  IREE_ASSERT_OK(iree_allocator_malloc(alloc_, 32, &ptr));
  ASSERT_NE(ptr, nullptr);
  const int64_t before = state_.live_allocs.load();
  iree_status_t st = iree_allocator_realloc(alloc_, 0, &ptr);
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
  }
  if (ptr != nullptr) {
    EXPECT_EQ(state_.live_allocs.load(), before);
    iree_allocator_free(alloc_, ptr);
  } else {
    EXPECT_EQ(state_.live_allocs.load(), before - 1);
  }

  loom_serve_tap_store_destroy(store);
}

}  // namespace
