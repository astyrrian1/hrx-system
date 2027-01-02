// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <cstdint>
#include <cstring>

#include "iree/base/api.h"
#include "iree/async/semaphore.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/host/host.h"
#include "loom/serve/service/service.h"
#include "loom/serve/service/speech/generator.h"
#include "loom/serve/service/speech/request.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/stream.h"
#include "loom/serve/service/text/capture.h"

namespace {

struct TrackingAllocatorState {
  std::mutex mutex;
  std::unordered_map<void*, iree_host_size_t> sizes;
  std::atomic<int64_t> live_allocs{0};
  std::atomic<int64_t> live_bytes{0};
};

iree_status_t TrackingAllocatorCtl(void* self,
                                   iree_allocator_command_t command,
                                   const void* params, void** inout_ptr) {
  auto* state = static_cast<TrackingAllocatorState*>(self);
  const iree_allocator_t system_allocator = iree_allocator_system();
  if (command == IREE_ALLOCATOR_COMMAND_FREE) {
    std::lock_guard<std::mutex> lock(state->mutex);
    void* old_ptr = inout_ptr ? *inout_ptr : nullptr;
    iree_status_t status =
        system_allocator.ctl(system_allocator.self, command, params, inout_ptr);
    if (iree_status_is_ok(status) && old_ptr) {
      auto it = state->sizes.find(old_ptr);
      EXPECT_NE(it, state->sizes.end()) << "Untracked or double FREE";
      if (it != state->sizes.end()) {
        const iree_host_size_t size = it->second;
        state->sizes.erase(it);
        state->live_allocs.fetch_sub(1);
        state->live_bytes.fetch_sub(static_cast<int64_t>(size));
      }
    }
    return status;
  }
  if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
      command == IREE_ALLOCATOR_COMMAND_CALLOC ||
      command == IREE_ALLOCATOR_COMMAND_REALLOC) {
    std::lock_guard<std::mutex> lock(state->mutex);
    const auto* alloc_params =
        static_cast<const iree_allocator_alloc_params_t*>(params);
    void* old_ptr = inout_ptr ? *inout_ptr : nullptr;
    const iree_host_size_t new_size = alloc_params->byte_length;
    iree_status_t status =
        system_allocator.ctl(system_allocator.self, command, params, inout_ptr);
    if (iree_status_is_ok(status)) {
      void* new_ptr = inout_ptr ? *inout_ptr : nullptr;
      const bool was_present =
          (command == IREE_ALLOCATOR_COMMAND_REALLOC && old_ptr != nullptr);
      iree_host_size_t old_size = 0;
      bool removed = false;
      if (was_present) {
        auto it = state->sizes.find(old_ptr);
        EXPECT_NE(it, state->sizes.end()) << "Untracked REALLOC source pointer";
        if (it != state->sizes.end()) {
          old_size = it->second;
          state->sizes.erase(it);
          removed = true;
        }
      }
      if (new_ptr != nullptr) {
        state->sizes[new_ptr] = new_size;
      }
      if (new_ptr != nullptr && !removed) {
        state->live_allocs.fetch_add(1);
      } else if (new_ptr == nullptr && removed) {
        state->live_allocs.fetch_sub(1);
      }
      const int64_t delta =
          (new_ptr != nullptr ? static_cast<int64_t>(new_size) : 0) -
          static_cast<int64_t>(old_size);
      state->live_bytes.fetch_add(delta);
    }
    return status;
  }
  return system_allocator.ctl(system_allocator.self, command, params, inout_ptr);
}

iree_allocator_t MakeTrackingAllocator(TrackingAllocatorState* state) {
  return iree_allocator_t{state, TrackingAllocatorCtl};
}

iree_status_t MakeTestCapture(uint32_t tokens, uint32_t dim,
                              iree_allocator_t allocator,
                              loom_serve_text_capture_t** out_capture) {
  const uint64_t bytes =
      static_cast<uint64_t>(tokens) * static_cast<uint64_t>(dim) * 4u;
  iree_vm_buffer_t* plan = nullptr;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(24, 8, allocator, &plan));
  iree_byte_span_t span;
  iree_status_t status = iree_vm_buffer_map_write(plan, 0, 24, &span);
  if (iree_status_is_ok(status)) {
    iree_unaligned_store_le_u64(span.data + 0, 0);
    iree_unaligned_store_le_u64(span.data + 8, 0);
    iree_unaligned_store_le_u64(span.data + 16, bytes);
    status =
        loom_serve_text_capture_create(plan, 1, bytes, allocator, out_capture);
  }
  iree_vm_buffer_release(plan);
  return status;
}

iree_status_t MakeTwoSpanCapture(uint64_t span0_bytes, uint64_t span1_bytes,
                                 iree_allocator_t allocator,
                                 loom_serve_text_capture_t** out_capture) {
  iree_vm_buffer_t* plan = nullptr;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(48, 8, allocator, &plan));
  iree_byte_span_t span;
  iree_status_t status = iree_vm_buffer_map_write(plan, 0, 48, &span);
  if (iree_status_is_ok(status)) {
    iree_unaligned_store_le_u64(span.data + 0, 0);
    iree_unaligned_store_le_u64(span.data + 8, 0);
    iree_unaligned_store_le_u64(span.data + 16, span0_bytes);
    iree_unaligned_store_le_u64(span.data + 24, 1);
    iree_unaligned_store_le_u64(span.data + 32, span0_bytes);
    iree_unaligned_store_le_u64(span.data + 40, span1_bytes);
    status = loom_serve_text_capture_create(
        plan, 2, span0_bytes + span1_bytes, allocator, out_capture);
  }
  iree_vm_buffer_release(plan);
  return status;
}

struct MockInvocation {
  loom_serve_text_capture_t* tap_capture = nullptr;
  bool tap_uploaded = false;
  int chunks_emitted = 0;
};

struct MockGeneratorState {
  TrackingAllocatorState* cap_tracker = nullptr;
  bool decline_prepare = false;
  bool fail_submit = false;
  bool fail_frontier = false;
  int max_chunks = 2;
  int prepare_calls = 0;
  int discard_calls = 0;
  int submit_calls = 0;
  int release_batch_calls = 0;
  int release_calls = 0;
  bool capture_alive_at_chunk2_submit = false;
  bool saw_tap_in_prepare = false;
  loom_serve_text_capture_t* batch_tap_capture = nullptr;
  MockInvocation* batch_inv = nullptr;
  MockInvocation* live_inv = nullptr;
  std::array<float, 4> sample_data = {0.1f, -0.1f, 0.2f, -0.2f};
  iree_async_semaphore_t* sems[2] = {nullptr, nullptr};
  uint64_t next_value = 1;

  iree_status_t InitSemaphores(loom_runtime_host_t* host) {
    iree_async_proactor_t* proactor = nullptr;
    IREE_RETURN_IF_ERROR(iree_async_proactor_pool_get(
        loom_runtime_host_proactor_pool(host), 0, &proactor));
    for (int i = 0; i < 2; ++i) {
      IREE_RETURN_IF_ERROR(iree_async_semaphore_create(
          proactor, 0, 0, iree_allocator_system(), &sems[i]));
    }
    return iree_ok_status();
  }
  ~MockGeneratorState() {
    loom_serve_text_capture_release(batch_tap_capture);
    if (live_inv) {
      loom_serve_text_capture_release(live_inv->tap_capture);
      delete live_inv;
    }
    for (int i = 0; i < 2; ++i) {
      iree_async_semaphore_release(sems[i]);
    }
  }
};

static iree_status_t MockPrepare(void* self, iree_host_size_t row_index,
                                 const loom_serve_speech_request_t* request,
                                 const void* voice, void** out_invocation,
                                 loom_service_input_rejection_t* out_rejection) {
  auto* st = static_cast<MockGeneratorState*>(self);
  st->prepare_calls++;
  *out_invocation = nullptr;
  *out_rejection = {};
  if (st->decline_prepare) {
    out_rejection->has_explanation = true;
    out_rejection->status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "mock decline");
    return iree_ok_status();
  }
  auto* inv = new MockInvocation();
  st->live_inv = inv;
  if (request->conditioning.tap_capture) {
    st->saw_tap_in_prepare = true;
    loom_serve_text_capture_retain(request->conditioning.tap_capture);
    inv->tap_capture = request->conditioning.tap_capture;
  }
  *out_invocation = inv;
  return iree_ok_status();
}

static void MockDiscard(void* self, void* opaque) {
  auto* st = static_cast<MockGeneratorState*>(self);
  auto* inv = static_cast<MockInvocation*>(opaque);
  st->discard_calls++;
  if (st->live_inv == inv) st->live_inv = nullptr;
  loom_serve_text_capture_release(inv->tap_capture);
  delete inv;
}

static iree_status_t MockTryAdmit(
    void* self, void* opaque, loom_runtime_residency_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED;
  *out_frontier = {};
  return iree_ok_status();
}

static void MockCompleteAdmit(void* self, void* opaque) {}

static iree_status_t MockPrepareWork(void* self, void* opaque,
                                     loom_serve_speech_work_t* out_work) {
  *out_work = {.units = 1, .tag = 1};
  return iree_ok_status();
}

static iree_status_t MockPrepareBatch(void* self, iree_host_size_t count,
                                      void* const* invocations) {
  auto* st = static_cast<MockGeneratorState*>(self);
  st->batch_inv = static_cast<MockInvocation*>(invocations[0]);
  return iree_ok_status();
}

static iree_status_t MockSubmit(
    void* self, loom_runtime_execution_frontier_t* out_frontier) {
  auto* st = static_cast<MockGeneratorState*>(self);
  st->submit_calls++;
  *out_frontier = {};
  if (st->batch_inv && st->batch_inv->tap_capture &&
      !st->batch_inv->tap_uploaded) {
    // Move capture ownership into batch (mirrors speech/model.c).
    st->batch_tap_capture = st->batch_inv->tap_capture;
    st->batch_inv->tap_capture = nullptr;
    st->batch_inv->tap_uploaded = true;
  } else if (st->submit_calls >= 2 && st->cap_tracker) {
    // Confirm capture was NOT held across subsequent code2wav chunks.
    st->capture_alive_at_chunk2_submit =
        st->cap_tracker->live_allocs.load() > 0;
  }
  if (st->fail_submit) {
    return iree_make_status(IREE_STATUS_INTERNAL, "mock submit failure");
  }
  const uint64_t val = st->next_value++;
  *out_frontier = {
      .semaphores = {reinterpret_cast<iree_hal_semaphore_t*>(st->sems[0]),
                     reinterpret_cast<iree_hal_semaphore_t*>(st->sems[1])},
      .values = {val, val},
  };
  if (st->fail_frontier) {
    iree_async_semaphore_fail(
        st->sems[0],
        iree_make_status(IREE_STATUS_DATA_LOSS, "mock failed capture frontier"));
  } else {
    IREE_RETURN_IF_ERROR(iree_async_semaphore_signal(st->sems[0], val, nullptr));
    IREE_RETURN_IF_ERROR(iree_async_semaphore_signal(st->sems[1], val, nullptr));
  }
  return iree_ok_status();
}

static iree_status_t MockCollect(void* self, iree_host_size_t ordinal,
                                 loom_serve_speech_block_t* out_block) {
  auto* st = static_cast<MockGeneratorState*>(self);
  MockInvocation* inv = st->batch_inv;
  inv->chunks_emitted++;
  const bool done = inv->chunks_emitted >= st->max_chunks;
  *out_block = {
      .position = static_cast<uint64_t>((inv->chunks_emitted - 1) * 4),
      .frame_count = 4,
      .samples = iree_make_const_byte_span(st->sample_data.data(),
                                           sizeof(st->sample_data)),
      .complete = done,
  };
  return iree_ok_status();
}

static void MockReleaseBatch(void* self) {
  auto* st = static_cast<MockGeneratorState*>(self);
  st->release_batch_calls++;
  loom_serve_text_capture_release(st->batch_tap_capture);
  st->batch_tap_capture = nullptr;
  st->batch_inv = nullptr;
}

static iree_status_t MockRelease(
    void* self, void* opaque, bool* out_complete,
    loom_runtime_execution_frontier_t* out_frontier) {
  auto* st = static_cast<MockGeneratorState*>(self);
  auto* inv = static_cast<MockInvocation*>(opaque);
  st->release_calls++;
  if (st->live_inv == inv) st->live_inv = nullptr;
  loom_serve_text_capture_release(inv->tap_capture);
  delete inv;
  *out_complete = true;
  *out_frontier = {};
  return iree_ok_status();
}

loom_serve_speech_generator_t MakeMockGenerator(MockGeneratorState* st) {
  return loom_serve_speech_generator_t{
      .self = st,
      .format = {.sample_rate = 24000, .channels = 1},
      .block_capacity = 4,
      .request_capacity = 1,
      .batch_units = 1,
      .conditioning_capacity =
          LOOM_SERVE_SPEECH_TAP24_DATA_OFFSET +
          LOOM_SERVE_SPEECH_TAP24_DATA_BYTES,
      .prepare = MockPrepare,
      .discard = MockDiscard,
      .try_admit = MockTryAdmit,
      .complete_admit = MockCompleteAdmit,
      .prepare_work = MockPrepareWork,
      .prepare_batch = MockPrepareBatch,
      .submit = MockSubmit,
      .collect = MockCollect,
      .release_batch = MockReleaseBatch,
      .release = MockRelease,
  };
}

void NoopWake(void* user_data) {}

void InstallObserver(loom_serve_speech_service_t* service) {
  auto iface = loom_serve_speech_service_interface(service);
  iface.runtime.vtable->set_observer(iface.runtime.self,
                                     {.wake = NoopWake, .user_data = nullptr});
}

void RunServiceUntil(loom_serve_speech_service_t* service,
                     loom_serve_speech_stream_t* stream,
                     bool expect_complete) {
  auto iface = loom_serve_speech_service_interface(service);
  for (int iter = 0; iter < 500; ++iter) {
    bool progress = false;
    iree_status_t status =
        iface.runtime.vtable->advance(iface.runtime.self, 0, &progress);
    if (!iree_status_is_ok(status)) {
      iree_status_free(status);
      break;
    }
    if (stream && loom_serve_speech_stream_peek(stream)) {
      loom_serve_speech_stream_consume(stream);
      progress = true;
    }
    if (stream && loom_serve_speech_stream_is_complete(stream)) {
      break;
    }
    if (stream) {
      iree_status_t st = loom_serve_speech_stream_status(stream);
      bool failed = !iree_status_is_ok(st);
      iree_status_free(st);
      if (failed) break;
    }
    if (!progress) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  if (expect_complete && stream) {
    EXPECT_TRUE(loom_serve_speech_stream_is_complete(stream));
  }
}

void StopService(loom_serve_speech_service_t* service) {
  auto iface = loom_serve_speech_service_interface(service);
  for (int iter = 0; iter < 200; ++iter) {
    bool progress = false;
    iree_status_t status = iface.runtime.vtable->advance(
        iface.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress);
    iree_status_free(status);
    if (!progress && iter > 20) break;
    if (!progress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

TEST(TapConditioningTest, ZeroInitAndTextOnlyBackwardCompat) {
  loom_serve_speech_request_t empty = {};
  EXPECT_EQ(empty.conditioning.tap_capture, nullptr);
  loom_serve_speech_request_deinitialize(&empty);

  TrackingAllocatorState tracker;
  iree_allocator_t alloc = MakeTrackingAllocator(&tracker);
  loom_serve_speech_request_t text_req = {};
  IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
      IREE_SV("hello"), IREE_SV("default"), IREE_SV(""), 0, 1.0f, alloc,
      &text_req));
  EXPECT_EQ(text_req.conditioning.tap_capture, nullptr);
  EXPECT_EQ(text_req.conditioning.tap_tokens, 0u);
  EXPECT_EQ(text_req.conditioning.tap_dim, 0u);
  loom_serve_speech_request_deinitialize(&text_req);
  EXPECT_EQ(tracker.live_allocs.load(), 0);
  EXPECT_EQ(tracker.live_bytes.load(), 0);
}

TEST(TapConditioningTest, EncodeTap2HeaderLayout) {
  uint8_t header[LOOM_SERVE_SPEECH_TAP24_HEADER_BYTES];
  memset(header, 0xAA, sizeof(header));
  loom_serve_speech_tap24_encode_header(24, 2048, 37, header);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 0), 0x54415032u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 4), 1u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 8), 24u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 12), 37u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 16), 2048u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 20), 0u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 24), 8192u);
  EXPECT_EQ(iree_unaligned_load_le_u32(header + 28), 1u);
  for (size_t i = 8; i < 16; ++i) {
    EXPECT_EQ(iree_unaligned_load_le_u32(header + i * 4), 0u);
  }
  EXPECT_EQ(LOOM_SERVE_SPEECH_TAP24_HEADER_OFFSET, 131072u);
  EXPECT_EQ(LOOM_SERVE_SPEECH_TAP24_DATA_OFFSET, 131136u);
  EXPECT_EQ(LOOM_SERVE_SPEECH_TAP24_DATA_BYTES, 4194304u);
}

TEST(TapConditioningTest, ValidateBufferBounds) {
  const iree_device_size_t full_cap =
      LOOM_SERVE_SPEECH_TAP24_DATA_OFFSET + LOOM_SERVE_SPEECH_TAP24_DATA_BYTES;
  iree_device_size_t data_bytes = 0;

  IREE_EXPECT_OK(loom_serve_speech_tap24_validate_buffer(
      LOOM_SERVE_SPEECH_TAP24_DATA_OFFSET + 2048u * 4u, 2048u, 1u,
      &data_bytes));
  EXPECT_EQ(data_bytes, 8192u);

  IREE_EXPECT_OK(loom_serve_speech_tap24_validate_buffer(
      full_cap, 2048u, 512u, &data_bytes));
  EXPECT_EQ(data_bytes, LOOM_SERVE_SPEECH_TAP24_DATA_BYTES);

  IREE_EXPECT_OK(loom_serve_speech_tap24_validate_buffer(
      full_cap + 65536u, 2048u, 512u, &data_bytes));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_tap24_validate_buffer(full_cap, 2048u, 0u, nullptr));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_tap24_validate_buffer(full_cap, 2048u, 513u, nullptr));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_tap24_validate_buffer(full_cap, 1024u, 16u, nullptr));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_serve_speech_tap24_validate_buffer(full_cap - 1u, 2048u, 512u,
                                              nullptr));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_serve_speech_tap24_validate_buffer(
          LOOM_SERVE_SPEECH_TAP24_DATA_OFFSET + 8191u, 2048u, 1u, nullptr));
}

TEST(TapConditioningTest, AttachRetainReleaseAndReattachZeroLeaks) {
  TrackingAllocatorState tracker;
  iree_allocator_t alloc = MakeTrackingAllocator(&tracker);

  loom_serve_text_capture_t* cap_a = nullptr;
  loom_serve_text_capture_t* cap_b = nullptr;
  IREE_ASSERT_OK(MakeTestCapture(4, 2048, alloc, &cap_a));
  IREE_ASSERT_OK(MakeTwoSpanCapture(4 * 2048 * 4, 2 * 2048 * 4, alloc, &cap_b));
  EXPECT_EQ(loom_serve_text_capture_span_count(nullptr), 0u);
  EXPECT_EQ(loom_serve_text_capture_span_count(cap_a), 1u);
  EXPECT_EQ(loom_serve_text_capture_span_count(cap_b), 2u);

  loom_serve_speech_request_t req = {};
  IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
      IREE_SV("hi"), IREE_SV("default"), IREE_SV(""), 0, 1.0f, alloc, &req));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_request_attach_tap_capture(&req, cap_a, 0, 24, 2048, 0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_request_attach_tap_capture(&req, cap_a, 0, 24, 2048,
                                                   513));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_request_attach_tap_capture(&req, cap_a, 0, 24, 1024, 4));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_serve_speech_request_attach_tap_capture(&req, cap_a, 1, 24, 2048, 4));
  EXPECT_EQ(req.conditioning.tap_capture, nullptr);

  IREE_ASSERT_OK(
      loom_serve_speech_request_attach_tap_capture(&req, cap_a, 0, 24, 2048, 4));
  loom_serve_text_capture_release(cap_a);
  EXPECT_GT(tracker.live_allocs.load(), 0);

  // Self re-attach.
  IREE_ASSERT_OK(
      loom_serve_speech_request_attach_tap_capture(&req, cap_a, 0, 24, 2048, 4));
  // Replace with cap_b span 1; cap_a freed, cap_b kept alive.
  IREE_ASSERT_OK(
      loom_serve_speech_request_attach_tap_capture(&req, cap_b, 1, 24, 2048, 2));
  loom_serve_text_capture_release(cap_b);
  EXPECT_GT(tracker.live_allocs.load(), 0);

  loom_serve_speech_request_deinitialize(&req);
  EXPECT_EQ(tracker.live_allocs.load(), 0);
  EXPECT_EQ(tracker.live_bytes.load(), 0);
}

TEST(TapConditioningTest, TryOpenConditionedRejectsNullAndInvalidWithoutMutating) {
  loom_serve_speech_request_t req = {};
  loom_serve_speech_stream_t* stream = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_service_try_open_conditioned(nullptr, &req, &stream));

  loom_runtime_host_t* host = nullptr;
  IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                          iree_allocator_system(), &host));
  MockGeneratorState gen_state;
  IREE_ASSERT_OK(gen_state.InitSemaphores(host));
  loom_serve_speech_service_options_t options = {
      .name = IREE_SV("omni-talker"),
      .pending_capacity = 2,
  };
  loom_serve_speech_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_speech_service_allocate(
      host, MakeMockGenerator(&gen_state), &options, nullptr,
      iree_allocator_system(), &service));
  InstallObserver(service);

  TrackingAllocatorState tracker;
  iree_allocator_t alloc = MakeTrackingAllocator(&tracker);
  IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
      IREE_SV("hi"), IREE_SV("default"), IREE_SV(""), 0, 1.0f, alloc, &req));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_service_try_open_conditioned(service, &req, &stream));
  EXPECT_EQ(stream, nullptr);

  loom_serve_text_capture_t* cap = nullptr;
  IREE_ASSERT_OK(MakeTestCapture(4, 2048, alloc, &cap));
  IREE_ASSERT_OK(
      loom_serve_speech_request_attach_tap_capture(&req, cap, 0, 24, 2048, 3));
  loom_serve_text_capture_release(cap);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_speech_service_try_open_conditioned(service, &req, &stream));
  EXPECT_EQ(req.conditioning.tap_capture, cap);
  EXPECT_EQ(stream, nullptr);

  loom_serve_speech_request_deinitialize(&req);
  EXPECT_EQ(tracker.live_allocs.load(), 0);
  EXPECT_EQ(tracker.live_bytes.load(), 0);

  StopService(service);
  loom_serve_speech_service_free(service);
  loom_runtime_host_release(host);
}

TEST(TapConditioningTest, ServiceNormalCompletionReleasesCaptureAfterChunk1) {
  loom_runtime_host_t* host = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_host_create(1, nullptr, nullptr, iree_allocator_system(), &host));
  TrackingAllocatorState cap_tracker;
  MockGeneratorState gen_state;
  gen_state.cap_tracker = &cap_tracker;
  gen_state.max_chunks = 2;
  IREE_ASSERT_OK(gen_state.InitSemaphores(host));

  loom_serve_speech_service_options_t options = {
      .name = IREE_SV("omni-talker"),
      .pending_capacity = 2,
  };
  loom_serve_speech_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_speech_service_allocate(
      host, MakeMockGenerator(&gen_state), &options, nullptr,
      iree_allocator_system(), &service));
  InstallObserver(service);

  loom_serve_text_capture_t* cap = nullptr;
  IREE_ASSERT_OK(MakeTestCapture(4, 2048, MakeTrackingAllocator(&cap_tracker), &cap));
  loom_serve_speech_request_t req = {};
  IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
      IREE_SV("hi"), IREE_SV("default"), IREE_SV(""), 1, 1.0f,
      iree_allocator_system(), &req));
  IREE_ASSERT_OK(
      loom_serve_speech_request_attach_tap_capture(&req, cap, 0, 24, 2048, 4));
  loom_serve_text_capture_release(cap);

  loom_serve_speech_stream_t* stream = nullptr;
  IREE_ASSERT_OK(
      loom_serve_speech_service_try_open_conditioned(service, &req, &stream));
  ASSERT_NE(stream, nullptr);
  EXPECT_EQ(req.conditioning.tap_capture, nullptr);  // Moved into service.

  RunServiceUntil(service, stream, /*expect_complete=*/true);
  EXPECT_TRUE(gen_state.saw_tap_in_prepare);
  EXPECT_EQ(gen_state.submit_calls, 2);
  EXPECT_EQ(gen_state.release_batch_calls, 2);
  EXPECT_FALSE(gen_state.capture_alive_at_chunk2_submit);
  EXPECT_EQ(cap_tracker.live_allocs.load(), 0);
  EXPECT_EQ(cap_tracker.live_bytes.load(), 0);

  loom_serve_speech_stream_close(stream);
  StopService(service);
  loom_serve_speech_service_free(service);
  loom_runtime_host_release(host);
}

TEST(TapConditioningTest, ServiceCancelDeclineAndFailedSubmitZeroLeaks) {
  for (int mode = 0; mode < 4; ++mode) {
    SCOPED_TRACE(mode);
    loom_runtime_host_t* host = nullptr;
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                            iree_allocator_system(), &host));
    TrackingAllocatorState cap_tracker;
    MockGeneratorState gen_state;
    gen_state.cap_tracker = &cap_tracker;
    gen_state.decline_prepare = (mode == 1);
    gen_state.fail_submit = (mode == 2);
    gen_state.fail_frontier = (mode == 3);
    IREE_ASSERT_OK(gen_state.InitSemaphores(host));

    loom_serve_speech_service_options_t options = {
        .name = IREE_SV("omni-talker"),
        .pending_capacity = 2,
    };
    loom_serve_speech_service_t* service = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_service_allocate(
        host, MakeMockGenerator(&gen_state), &options, nullptr,
        iree_allocator_system(), &service));
    InstallObserver(service);

    loom_serve_text_capture_t* cap = nullptr;
    IREE_ASSERT_OK(
        MakeTestCapture(4, 2048, MakeTrackingAllocator(&cap_tracker), &cap));
    loom_serve_speech_request_t req = {};
    IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
        IREE_SV("hi"), IREE_SV("default"), IREE_SV(""), 1, 1.0f,
        iree_allocator_system(), &req));
    IREE_ASSERT_OK(
        loom_serve_speech_request_attach_tap_capture(&req, cap, 0, 24, 2048, 4));
    loom_serve_text_capture_release(cap);

    loom_serve_speech_stream_t* stream = nullptr;
    IREE_ASSERT_OK(
        loom_serve_speech_service_try_open_conditioned(service, &req, &stream));
    ASSERT_NE(stream, nullptr);

    if (mode == 0) {
      // Cancel immediately before prepare runs.
      loom_serve_speech_stream_close(stream);
      stream = nullptr;
    } else {
      RunServiceUntil(service, stream, /*expect_complete=*/false);
    }

    StopService(service);
    loom_serve_speech_service_free(service);
    // Releasing batch explicitly after failed submit (mirroring model teardown).
    MockReleaseBatch(&gen_state);
    if (stream) {
      loom_serve_speech_stream_close(stream);
    }
    loom_runtime_host_release(host);
    EXPECT_EQ(cap_tracker.live_allocs.load(), 0);
    EXPECT_EQ(cap_tracker.live_bytes.load(), 0);
  }
}

}  // namespace
