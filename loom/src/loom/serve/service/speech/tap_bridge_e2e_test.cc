// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// End-to-end zero-copy TAP_LAYER=24 bridge integration test.
//
// Instantiates BOTH a real loom_serve_text_service_t
// (LOOM_SERVE_TEXT_MODE_ENCODE with capture_sink registered) AND a real
// loom_serve_speech_service_t sharing the SAME CPU HAL device and pool, runs
// real .loom programs on both services, hands the live device-resident
// loom_serve_text_capture_t* directly from capture_sink into
// loom_serve_speech_service_try_open_conditioned (zero host round-trip!), and
// verifies exact TAP2 header + payload bytes, wait-frontier safety, producer
// retirement while speech is executing, zero leaks, and negative/boundary
// rejections.

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/host/host.h"
#include "loom/serve/service/service.h"
#include "loom/serve/service/speech/model.h"
#include "loom/serve/service/speech/request.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/stream.h"
#include "loom/serve/service/tap/store.h"
#include "loom/serve/service/text/capture.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/testing/tcp_client.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"
#include "loomc/target/cpu/iree_hal.h"
#include "loomc/target/x86.h"

namespace {

constexpr uint32_t kTapDim = LOOM_SERVE_SPEECH_TAP24_DIM;       // 2048
constexpr uint32_t kTapLayer = LOOM_SERVE_SPEECH_TAP24_LAYER;   // 24
constexpr uint32_t kTapHeaderWords =
    LOOM_SERVE_SPEECH_TAP24_HEADER_BYTES / sizeof(uint32_t);    // 16

uint32_t ExpectedTapWord(int32_t token_id, uint32_t abs_pos, uint32_t dim) {
  return 0x3F800000u | ((static_cast<uint32_t>(token_id) & 0x7Fu) << 16) |
         ((abs_pos & 0x1Fu) << 11) | (dim & 0x7FFu);
}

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

void NoopWake(void*) {}

std::string FindTestDir(const char* env_name) {
  const char* path = std::getenv(env_name);
  if (!path) return {};
  return std::filesystem::path(path).parent_path().string();
}

void WriteDummySafetensors(const std::string& path, uint32_t bias) {
  std::string header =
      R"({"bias":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}})";
  header.append((8 - header.size() % 8) % 8, ' ');
  std::ofstream file(path, std::ios::binary);
  uint8_t bytes[8];
  iree_unaligned_store_le_u64(bytes, header.size());
  file.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
  file.write(header.data(), header.size());
  iree_unaligned_store_le_u32(bytes, bias);
  file.write(reinterpret_cast<const char*>(bytes), 4);
  file.close();
  ASSERT_TRUE(file.good());
}

struct BridgeSinkContext {
  loom_serve_speech_service_t* speech_service = nullptr;
  loom_serve_speech_stream_t* speech_stream = nullptr;
  loom_serve_text_capture_t* retained_capture = nullptr;
  bool keep_extra_capture_ref = false;
  bool forward_to_speech = true;
  bool called = false;
  size_t event_tokens = 0;
  size_t span_count = 0;
  size_t span_bytes = 0;
  bool event_final = false;
  std::vector<int32_t> event_token_ids;
  iree_status_t open_status = iree_ok_status();
  iree_allocator_t allocator = iree_allocator_system();
  bool run_negative_checks = false;
};

iree_status_t CaptureSinkCallback(
    void* user_data, const loom_serve_text_capture_event_t* event) {
  auto* ctx = static_cast<BridgeSinkContext*>(user_data);
  ctx->called = true;
  ctx->event_tokens = event->token_count;
  ctx->event_final = event->final;
  ctx->event_token_ids.assign(event->token_ids,
                              event->token_ids + event->token_count);
  if (!event->capture) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "capture_sink event missing device capture");
  }
  ctx->span_count = loom_serve_text_capture_span_count(event->capture);
  if (event->span_index >= ctx->span_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "capture_sink span out of range");
  }
  const iree_hal_buffer_ref_t span_ref =
      loom_serve_text_capture_span(event->capture, event->span_index);
  ctx->span_bytes = static_cast<size_t>(span_ref.length);

  if (ctx->keep_extra_capture_ref) {
    loom_serve_text_capture_retain(event->capture);
    ctx->retained_capture = event->capture;
  }

  if (ctx->run_negative_checks) {
    // 1. Mismatched dim.
    {
      loom_serve_speech_request_t bad = {};
      IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text(
          IREE_SV("bad"), IREE_SV("v"), iree_string_view_empty(), 1, 1.0f,
          ctx->allocator, &bad));
      iree_status_t st = loom_serve_speech_request_attach_tap_capture(
          &bad, event->capture, event->span_index, kTapLayer, 1024u,
          static_cast<uint32_t>(event->token_count));
      EXPECT_EQ(iree_status_code(st), IREE_STATUS_INVALID_ARGUMENT);
      iree_status_free(st);
      EXPECT_EQ(bad.conditioning.tap_capture, nullptr);
      loom_serve_speech_request_deinitialize(&bad);
    }
    // 2. Out-of-range span.
    {
      loom_serve_speech_request_t bad = {};
      IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text(
          IREE_SV("bad"), IREE_SV("v"), iree_string_view_empty(), 1, 1.0f,
          ctx->allocator, &bad));
      iree_status_t st = loom_serve_speech_request_attach_tap_capture(
          &bad, event->capture, ctx->span_count, kTapLayer, kTapDim,
          static_cast<uint32_t>(event->token_count));
      EXPECT_EQ(iree_status_code(st), IREE_STATUS_OUT_OF_RANGE);
      iree_status_free(st);
      EXPECT_EQ(bad.conditioning.tap_capture, nullptr);
      loom_serve_speech_request_deinitialize(&bad);
    }
    // 3. Truncated capture (declared token count > captured span bytes).
    {
      loom_serve_speech_request_t bad = {};
      IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text(
          IREE_SV("bad"), IREE_SV("v"), iree_string_view_empty(), 1, 1.0f,
          ctx->allocator, &bad));
      IREE_RETURN_IF_ERROR(loom_serve_speech_request_attach_tap_capture(
          &bad, event->capture, event->span_index, kTapLayer, kTapDim,
          static_cast<uint32_t>(event->token_count + 1)));
      loom_serve_speech_stream_t* should_be_null = nullptr;
      iree_status_t st = loom_serve_speech_service_try_open_conditioned(
          ctx->speech_service, &bad, &should_be_null);
      EXPECT_EQ(iree_status_code(st), IREE_STATUS_INVALID_ARGUMENT);
      EXPECT_EQ(should_be_null, nullptr);
      EXPECT_EQ(bad.conditioning.tap_capture, event->capture);
      iree_status_free(st);
      loom_serve_speech_request_deinitialize(&bad);
    }
    // 4. Null capture rejected cleanly.
    {
      loom_serve_speech_request_t bad = {};
      IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text(
          IREE_SV("bad"), IREE_SV("v"), iree_string_view_empty(), 1, 1.0f,
          ctx->allocator, &bad));
      loom_serve_speech_stream_t* should_be_null = nullptr;
      iree_status_t st = loom_serve_speech_service_try_open_conditioned(
          ctx->speech_service, &bad, &should_be_null);
      EXPECT_EQ(iree_status_code(st), IREE_STATUS_INVALID_ARGUMENT);
      EXPECT_EQ(should_be_null, nullptr);
      iree_status_free(st);
      loom_serve_speech_request_deinitialize(&bad);
    }
  }

  if (!ctx->forward_to_speech) {
    return iree_ok_status();
  }
  // Zero-copy handoff: empty instructions exercises speech/model.c TAP2 header
  // synthesis (including non-UTF-8 token counts such as N=128!).
  loom_serve_speech_request_t req = {};
  IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text(
      IREE_SV("tap24"), IREE_SV("default"), iree_string_view_empty(), 42, 1.0f,
      ctx->allocator, &req));
  iree_status_t status = loom_serve_speech_request_attach_tap_capture(
      &req, event->capture, event->span_index, kTapLayer, kTapDim,
      static_cast<uint32_t>(event->token_count));
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_service_try_open_conditioned(
        ctx->speech_service, &req, &ctx->speech_stream);
  }
  if (!iree_status_is_ok(status)) {
    ctx->open_status = iree_status_clone(status);
  }
  loom_serve_speech_request_deinitialize(&req);
  return status;
}

class TapBridgeE2ETest : public ::testing::Test {
 protected:
  void SetUp() override {
    bridge_dir_ = FindTestDir("LOOM_TAP_BRIDGE_SPEECH_PREPARE");
    text_base_dir_ = FindTestDir("LOOM_TAP_BRIDGE_TEXT_PREPARE");
    ASSERT_FALSE(bridge_dir_.empty());
    ASSERT_FALSE(text_base_dir_.empty());

    // Copy text prepare/sequence/weights + bridge overrides into one temp dir
    // so both models resolve explicit source files cleanly.
    text_dir_ = iree::testing::MakeTempFilePath("tap_bridge_text_dir");
    ASSERT_TRUE(std::filesystem::create_directory(text_dir_));
    ASSERT_TRUE(std::filesystem::copy_file(text_base_dir_ + "/prepare.loom",
                                           text_dir_ + "/prepare.loom"));
    ASSERT_TRUE(std::filesystem::copy_file(text_base_dir_ + "/sequence.loom",
                                           text_dir_ + "/sequence.loom"));
    ASSERT_TRUE(std::filesystem::copy_file(text_base_dir_ + "/weights.loom",
                                           text_dir_ + "/weights.loom"));
    ASSERT_TRUE(std::filesystem::copy_file(bridge_dir_ + "/text_advance.loom",
                                           text_dir_ + "/advance.loom"));
    ASSERT_TRUE(std::filesystem::copy_file(bridge_dir_ + "/text_control.loom",
                                           text_dir_ + "/control.loom"));
    ASSERT_TRUE(std::filesystem::copy_file(bridge_dir_ + "/text_storage.loom",
                                           text_dir_ + "/storage.loom"));
    weights_path_ = text_dir_ + "/weights.safetensors";
    ASSERT_NO_FATAL_FAILURE(WriteDummySafetensors(weights_path_, 2));

    const loomc_iree_hal_target_provider_t* providers[] = {
        loomc_cpu_iree_hal_target_provider(),
    };
    const loom_runtime_compiler_options_t compiler_options = {
        .target_environment_create = loomc_target_environment_create_x86,
        .target_providers = providers,
        .target_provider_count = 1,
    };
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, &compiler_options,
                                            allocator_, &host_));

    loom_runtime_device_options_t dev_opts = {};
    dev_opts.driver = loom_runtime_host_task_driver(host_);
    dev_opts.uri = IREE_SV("task");
    dev_opts.name = IREE_SV("cpu0");
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(host_, 1, &dev_opts,
                                                      allocator_, &group_));
    loom_runtime_pool_options_t pool_opts = {};
    pool_opts.elastic = false;
    loom_runtime_pool_binding_t binding = {
        .name = IREE_SV("shared"),
        .device_mask = 1u,
    };
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(group_, binding,
                                                         &pool_opts, &pool_));
    device_ = loom_runtime_device_group_at(group_, 0);

    // Load speech model on the shared device & pool.
    const iree_string_view_t speech_providers[] = {
        IREE_SVL("speech_generate.loom"),
    };
    const loom_serve_speech_model_options_t speech_model_opts = {
        .sources = {
            .base_directory = iree_make_cstring_view(bridge_dir_.c_str()),
            .prepare = IREE_SV("speech_prepare.loom"),
            .control = IREE_SV("speech_control.loom"),
            .count = 1,
            .values = speech_providers,
        },
    };
    IREE_ASSERT_OK(loom_serve_speech_model_allocate(
        device_, pool_, &speech_model_opts, allocator_, &speech_model_));
    IREE_ASSERT_OK(
        loom_serve_tap_store_create(nullptr, allocator_, &tap_store_));
    const loom_serve_speech_service_options_t speech_svc_opts = {
        .name = IREE_SV("tap-speech"),
        .pending_capacity = 4,
        .tap_store = tap_store_,
    };
    IREE_ASSERT_OK(loom_serve_speech_service_allocate(
        host_, loom_serve_speech_model_generator(speech_model_),
        &speech_svc_opts, nullptr, allocator_, &speech_service_));
    speech_iface_ = loom_serve_speech_service_interface(speech_service_);
    speech_iface_.runtime.vtable->set_observer(
        speech_iface_.runtime.self, {.wake = NoopWake, .user_data = nullptr});

    // Load encode-mode text model on the SAME device & pool.
    const iree_string_view_t text_providers[] = {
        IREE_SVL("advance.loom"),
        IREE_SVL("sequence.loom"),
        IREE_SVL("storage.loom"),
        IREE_SVL("weights.loom"),
    };
    const loom_serve_text_options_t text_model_opts = {
        .mode = LOOM_SERVE_TEXT_MODE_ENCODE,
        .sources = {
            .base_directory = iree_make_cstring_view(text_dir_.c_str()),
            .prepare = IREE_SV("prepare.loom"),
            .control = IREE_SV("control.loom"),
            .count = IREE_ARRAYSIZE(text_providers),
            .values = text_providers,
        },
        .prefill_capacity = 128,
        .context_capacity = 256,
        .pool_capacity = 256,
        .span_capacity = 2,
        .weights_path = iree_make_cstring_view(weights_path_.c_str()),
        .row_count = 2,
        .checkpoint_capacity = 1,
    };
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, pool_, &text_model_opts, allocator_, &text_model_));

    sink_ctx_.speech_service = speech_service_;
    sink_ctx_.allocator = allocator_;
    const loom_serve_text_service_options_t text_svc_opts = {
        .name = IREE_SV("tap-thinker"),
        .row_count = 2,
        .chunk_size = 128,
        .default_max_tokens = 1,
        .pending_capacity = 4,
        .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
        .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
        .continuation_epochs = 1,
        .capture_sink = {
            .callback = CaptureSinkCallback,
            .user_data = &sink_ctx_,
        },
    };
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        text_model_, &text_svc_opts, nullptr, allocator_, &text_service_));
    text_iface_ = loom_serve_text_service_interface(text_service_);
    text_iface_.runtime.vtable->set_observer(
        text_iface_.runtime.self, {.wake = NoopWake, .user_data = nullptr});

    auto server_opts = loom_serve_http_server_options_default();
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        loom_runtime_host_proactor_pool(host_), &server_opts, allocator_,
        &server_));
    auto listener_opts = loom_serve_http_listener_options_default();
    listener_opts.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(server_, &listener_opts,
                                                     allocator_, &listener_));
    loom_serve_http_server_set_observer(
        server_, {.wake = NoopWake, .user_data = nullptr});
  }

  void TearDown() override {
    if (sink_ctx_.speech_stream) {
      loom_serve_speech_stream_close(sink_ctx_.speech_stream);
      sink_ctx_.speech_stream = nullptr;
    }
    if (sink_ctx_.retained_capture) {
      loom_serve_text_capture_release(sink_ctx_.retained_capture);
      sink_ctx_.retained_capture = nullptr;
    }
    iree_status_free(sink_ctx_.open_status);
    sink_ctx_.open_status = iree_ok_status();
    StopAndFreeText();
    StopAndFreeSpeech();
    loom_serve_tap_store_destroy(tap_store_);
    tap_store_ = nullptr;
    if (server_) {
      loom_serve_http_server_request_stop(server_);
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    if (group_) {
      IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    }
    loom_runtime_host_release(host_);
    std::error_code ec;
    if (!text_dir_.empty()) {
      std::filesystem::remove_all(text_dir_, ec);
    }
  }

  void StopAndFreeText() {
    if (text_service_) {
      for (int i = 0; i < 200; ++i) {
        bool progress = false;
        iree_status_t st = text_iface_.runtime.vtable->advance(
            text_iface_.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING,
            &progress);
        IREE_EXPECT_OK(st);
        if (!text_iface_.runtime.vtable->is_pending(text_iface_.runtime.self)) {
          break;
        }
        if (!progress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      text_iface_.runtime.vtable->set_observer(text_iface_.runtime.self, {});
      loom_serve_text_service_free(text_service_, IREE_STATUS_OK);
      text_service_ = nullptr;
    }
    if (text_model_) {
      IREE_EXPECT_OK(loom_serve_text_model_free(text_model_));
      text_model_ = nullptr;
    }
  }

  void StopAndFreeSpeech() {
    if (speech_service_) {
      for (int i = 0; i < 200; ++i) {
        bool progress = false;
        iree_status_t st = speech_iface_.runtime.vtable->advance(
            speech_iface_.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING,
            &progress);
        IREE_EXPECT_OK(st);
        if (!speech_iface_.runtime.vtable->is_pending(
                speech_iface_.runtime.self)) {
          break;
        }
        if (!progress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      speech_iface_.runtime.vtable->set_observer(speech_iface_.runtime.self,
                                                 {});
      loom_serve_speech_service_free(speech_service_);
      speech_service_ = nullptr;
    }
    if (speech_model_) {
      IREE_EXPECT_OK(loom_serve_speech_model_free(speech_model_));
      speech_model_ = nullptr;
    }
  }

  std::string SubmitEncodeAndPump(const std::vector<int32_t>& tokens,
                                  bool pump_speech) {
    std::ostringstream body;
    body << "{\"model\":\"tap-thinker\",\"position\":0,\"token_ids\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (i) body << ",";
      body << tokens[i];
    }
    body << "]}";
    const std::string body_str = body.str();
    std::ostringstream req;
    req << "POST /v1/sequences HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body_str.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body_str;
    const std::string req_str = req.str();

    loom_serve::testing::TcpClient client;
    std::string response;
    std::atomic<bool> http_done{false};
    std::thread http_thread([&] {
      iree_status_t st =
          client.Connect(loom_serve_http_listener_address(listener_));
      if (iree_status_is_ok(st)) {
        st = client.Send(iree_make_string_view(req_str.data(), req_str.size()));
      }
      if (iree_status_is_ok(st)) {
        st = client.ReadToEnd(&response);
      }
      IREE_EXPECT_OK(st);
      http_done.store(true);
    });

    for (int iter = 0; iter < 5000; ++iter) {
      bool progress = false;
      if (auto* claim = loom_serve_http_server_take_request(server_)) {
        text_iface_.http.accept(text_iface_.http.self, claim, 0);
        progress = true;
      }
      if (text_service_) {
        bool p = false;
        IREE_EXPECT_OK(text_iface_.runtime.vtable->advance(
            text_iface_.runtime.self, 0, &p));
        progress |= p;
      }
      if (pump_speech && speech_service_) {
        bool p = false;
        IREE_EXPECT_OK(speech_iface_.runtime.vtable->advance(
            speech_iface_.runtime.self, 0, &p));
        progress |= p;
      }
      if (http_done.load() && (!pump_speech || !sink_ctx_.called)) {
        break;
      }
      if (http_done.load() && pump_speech && sink_ctx_.speech_stream &&
          (loom_serve_speech_stream_peek(sink_ctx_.speech_stream) ||
           loom_serve_speech_stream_is_complete(sink_ctx_.speech_stream))) {
        break;
      }
      if (!progress) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    http_thread.join();
    return response;
  }

  std::vector<uint32_t> CollectSpeechWords(loom_serve_speech_stream_t* stream) {
    std::vector<uint32_t> words;
    for (int iter = 0; iter < 5000; ++iter) {
      bool progress = false;
      IREE_EXPECT_OK(speech_iface_.runtime.vtable->advance(
          speech_iface_.runtime.self, 0, &progress));
      if (const auto* block = loom_serve_speech_stream_peek(stream)) {
        const size_t n = block->samples.data_length / sizeof(uint32_t);
        const auto* src = reinterpret_cast<const uint32_t*>(block->samples.data);
        words.insert(words.end(), src, src + n);
        loom_serve_speech_stream_consume(stream);
        progress = true;
      }
      if (loom_serve_speech_stream_is_complete(stream)) {
        break;
      }
      iree_status_t st = loom_serve_speech_stream_status(stream);
      IREE_EXPECT_OK(st);
      if (!iree_status_is_ok(st)) {
        break;
      }
      if (!progress) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    return words;
  }

  void VerifyTapOutput(const std::vector<uint32_t>& words,
                       const std::vector<int32_t>& tokens) {
    const size_t expected_words = kTapHeaderWords + tokens.size() * kTapDim;
    ASSERT_EQ(words.size(), expected_words);
    EXPECT_EQ(words[0], LOOM_SERVE_SPEECH_TAP24_MAGIC);
    EXPECT_EQ(words[1], LOOM_SERVE_SPEECH_TAP24_VERSION);
    EXPECT_EQ(words[2], kTapLayer);
    EXPECT_EQ(words[3], static_cast<uint32_t>(tokens.size()));
    EXPECT_EQ(words[4], kTapDim);
    EXPECT_EQ(words[5], LOOM_SERVE_SPEECH_TAP24_DTYPE_F32);
    EXPECT_EQ(words[6], LOOM_SERVE_SPEECH_TAP24_STRIDE_BYTES);
    EXPECT_EQ(words[7], LOOM_SERVE_SPEECH_TAP24_FLAGS_ACTIVE);
    for (size_t i = 8; i < kTapHeaderWords; ++i) {
      EXPECT_EQ(words[i], 0u) << "reserved header word " << i;
    }
    for (size_t t = 0; t < tokens.size(); ++t) {
      for (uint32_t d = 0; d < kTapDim; ++d) {
        const uint32_t got = words[kTapHeaderWords + t * kTapDim + d];
        const uint32_t exp =
            ExpectedTapWord(tokens[t], static_cast<uint32_t>(t), d);
        ASSERT_EQ(got, exp) << "mismatch at token=" << t << " dim=" << d;
      }
    }
  }

  TrackingAllocatorState alloc_state_;
  iree_allocator_t allocator_ = {&alloc_state_, TrackingAllocatorCtl};
  std::string bridge_dir_;
  std::string text_base_dir_;
  std::string text_dir_;
  std::string weights_path_;
  loom_runtime_host_t* host_ = nullptr;
  loom_runtime_device_group_t* group_ = nullptr;
  loom_runtime_pool_t* pool_ = nullptr;
  loom_runtime_device_t* device_ = nullptr;
  loom_serve_speech_model_t* speech_model_ = nullptr;
  loom_serve_tap_store_t* tap_store_ = nullptr;
  loom_serve_speech_service_t* speech_service_ = nullptr;
  loom_serve_service_t speech_iface_ = {};
  loom_serve_text_model_t* text_model_ = nullptr;
  loom_serve_text_service_t* text_service_ = nullptr;
  loom_serve_service_t text_iface_ = {};
  loom_serve_http_server_t* server_ = nullptr;
  loom_serve_http_listener_t* listener_ = nullptr;
  BridgeSinkContext sink_ctx_;
};

TEST_F(TapBridgeE2ETest, ZeroCopyEncodeToConditionedSpeechSingleAndMultiToken) {
  sink_ctx_.run_negative_checks = true;
  for (const std::vector<int32_t>& tokens :
       {std::vector<int32_t>{2}, std::vector<int32_t>{2, 1, 2, 0}}) {
    SCOPED_TRACE(tokens.size());
    sink_ctx_.called = false;
    sink_ctx_.speech_stream = nullptr;
    const std::string response = SubmitEncodeAndPump(tokens, /*pump_speech=*/true);
    EXPECT_NE(response.find("HTTP/1.1 200 "), std::string::npos) << response;
    // With capture_sink installed, /v1/sequences must NOT download a host copy.
    EXPECT_NE(response.find("\"data\":\"\""), std::string::npos) << response;
    ASSERT_TRUE(sink_ctx_.called);
    ASSERT_TRUE(sink_ctx_.event_final);
    EXPECT_EQ(sink_ctx_.event_tokens, tokens.size());
    EXPECT_EQ(sink_ctx_.span_count, 1u);
    EXPECT_EQ(sink_ctx_.span_bytes, tokens.size() * kTapDim * sizeof(float));
    IREE_ASSERT_OK(sink_ctx_.open_status);
    ASSERT_NE(sink_ctx_.speech_stream, nullptr);

    const auto words = CollectSpeechWords(sink_ctx_.speech_stream);
    ASSERT_TRUE(loom_serve_speech_stream_is_complete(sink_ctx_.speech_stream));
    ASSERT_NO_FATAL_FAILURE(VerifyTapOutput(words, tokens));
    loom_serve_speech_stream_close(sink_ctx_.speech_stream);
    sink_ctx_.speech_stream = nullptr;
    sink_ctx_.run_negative_checks = false;
  }
}

TEST_F(TapBridgeE2ETest, NonUtf8TokenCount128SynthesizesTap2Header) {
  std::vector<int32_t> tokens(128);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>(i % 3);
  }
  const std::string response = SubmitEncodeAndPump(tokens, /*pump_speech=*/true);
  EXPECT_NE(response.find("HTTP/1.1 200 "), std::string::npos) << response;
  ASSERT_TRUE(sink_ctx_.called);
  ASSERT_NE(sink_ctx_.speech_stream, nullptr);
  EXPECT_EQ(sink_ctx_.span_bytes, 128u * kTapDim * sizeof(float));

  const auto words = CollectSpeechWords(sink_ctx_.speech_stream);
  ASSERT_TRUE(loom_serve_speech_stream_is_complete(sink_ctx_.speech_stream));
  ASSERT_NO_FATAL_FAILURE(VerifyTapOutput(words, tokens));
}

TEST_F(TapBridgeE2ETest, TextProducerRetiresBeforeSpeechExecutesOnCapture) {
  const std::vector<int32_t> tokens = {1, 2, 0, 2};
  // Do NOT pump speech until the entire text service AND model are destroyed!
  const std::string response = SubmitEncodeAndPump(tokens, /*pump_speech=*/false);
  EXPECT_NE(response.find("HTTP/1.1 200 "), std::string::npos) << response;
  ASSERT_TRUE(sink_ctx_.called);
  ASSERT_NE(sink_ctx_.speech_stream, nullptr);

  // Completely retire and free the Thinker text service AND model while speech
  // has NOT yet run its prefill or emitted any output.
  StopAndFreeText();
  ASSERT_EQ(text_service_, nullptr);
  ASSERT_EQ(text_model_, nullptr);

  // Speech must still execute the D2D copy from the independently owned capture
  // buffer and return exact TAP2 header + payload bytes.
  const auto words = CollectSpeechWords(sink_ctx_.speech_stream);
  ASSERT_TRUE(loom_serve_speech_stream_is_complete(sink_ctx_.speech_stream));
  ASSERT_NO_FATAL_FAILURE(VerifyTapOutput(words, tokens));
}

TEST_F(TapBridgeE2ETest, ZeroLeaksAfterTeardown) {
  const std::vector<int32_t> tokens = {0, 1, 2, 1};
  const std::string response = SubmitEncodeAndPump(tokens, /*pump_speech=*/true);
  EXPECT_NE(response.find("HTTP/1.1 200 "), std::string::npos) << response;
  ASSERT_NE(sink_ctx_.speech_stream, nullptr);
  const auto words = CollectSpeechWords(sink_ctx_.speech_stream);
  ASSERT_NO_FATAL_FAILURE(VerifyTapOutput(words, tokens));
  loom_serve_speech_stream_close(sink_ctx_.speech_stream);
  sink_ctx_.speech_stream = nullptr;
  StopAndFreeText();
  StopAndFreeSpeech();
  loom_serve_http_server_request_stop(server_);
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
  listener_ = nullptr;
  loom_serve_http_server_free(server_);
  server_ = nullptr;
  loom_serve_tap_store_destroy(tap_store_);
  tap_store_ = nullptr;
  IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
  group_ = nullptr;
  loom_runtime_host_release(host_);
  host_ = nullptr;
  EXPECT_EQ(alloc_state_.live_allocs.load(), 0);
  EXPECT_EQ(alloc_state_.live_bytes.load(), 0);
}

namespace {

std::vector<int16_t> DecodeHttpPcmSamples(const std::string& response) {
  const size_t hdr_end = response.find("\r\n\r\n");
  if (hdr_end == std::string::npos) {
    return {};
  }
  std::string body = response.substr(hdr_end + 4);
  if (response.find("Transfer-Encoding: chunked") != std::string::npos ||
      response.find("transfer-encoding: chunked") != std::string::npos) {
    std::string decoded;
    size_t pos = 0;
    while (pos < body.size()) {
      const size_t line_end = body.find("\r\n", pos);
      if (line_end == std::string::npos) {
        break;
      }
      const size_t len =
          std::stoul(body.substr(pos, line_end - pos), nullptr, 16);
      pos = line_end + 2;
      if (len == 0) {
        break;
      }
      if (pos + len > body.size()) {
        break;
      }
      decoded.append(body, pos, len);
      pos += len + 2;
    }
    body.swap(decoded);
  }
  if ((body.size() % sizeof(int16_t)) != 0) {
    return {};
  }
  std::vector<int16_t> out(body.size() / sizeof(int16_t));
  if (!out.empty()) {
    memcpy(out.data(), body.data(), out.size() * sizeof(int16_t));
  }
  return out;
}

std::string BuildSpeechHttpRequest(const std::string& body) {
  std::ostringstream req;
  req << "POST /v1/audio/speech HTTP/1.1\r\n"
      << "Host: 127.0.0.1\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  return req.str();
}

}  // namespace

TEST_F(TapBridgeE2ETest, HttpSpeechTapStoreHitFallbackNotFoundAndConflict) {
  sink_ctx_.forward_to_speech = false;
  sink_ctx_.keep_extra_capture_ref = true;
  const std::vector<int32_t> tokens = {1, 2, 0, 2};
  const std::string enc_resp = SubmitEncodeAndPump(tokens, /*pump_speech=*/false);
  ASSERT_NE(enc_resp.find("HTTP/1.1 200 "), std::string::npos) << enc_resp;
  ASSERT_NE(sink_ctx_.retained_capture, nullptr);

  loom_serve_tap_metadata_t meta = {};
  strncpy(meta.producer_model, "tap-thinker", sizeof(meta.producer_model) - 1);
  meta.device = device_;
  meta.layer = kTapLayer;
  meta.dim = kTapDim;
  meta.dtype = LOOM_SERVE_SPEECH_TAP24_DTYPE_F32;
  meta.token_count = static_cast<uint32_t>(tokens.size());
  char tap_id[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
  IREE_ASSERT_OK(loom_serve_tap_store_put(
      tap_store_, iree_time_now(), sink_ctx_.retained_capture, 0, &meta, tap_id,
      sizeof(tap_id)));
  // Retained until metadata-mismatch test finishes.

  auto send_speech = [&](const std::vector<std::string>& bodies) {
    std::vector<std::string> responses(bodies.size());
    std::vector<std::thread> threads;
    std::atomic<size_t> done{0};
    for (size_t i = 0; i < bodies.size(); ++i) {
      threads.emplace_back([&, i] {
        const std::string req_str = BuildSpeechHttpRequest(bodies[i]);
        loom_serve::testing::TcpClient client;
        iree_status_t st =
            client.Connect(loom_serve_http_listener_address(listener_));
        if (iree_status_is_ok(st)) {
          st = client.Send(
              iree_make_string_view(req_str.data(), req_str.size()));
        }
        if (iree_status_is_ok(st)) {
          st = client.ReadToEnd(&responses[i]);
        }
        IREE_EXPECT_OK(st);
        done.fetch_add(1);
      });
    }
    for (int iter = 0; iter < 5000 && done.load() < bodies.size(); ++iter) {
      bool progress = false;
      if (auto* claim = loom_serve_http_server_take_request(server_)) {
        speech_iface_.http.accept(speech_iface_.http.self, claim, 0);
        progress = true;
      }
      bool p = false;
      IREE_EXPECT_OK(speech_iface_.runtime.vtable->advance(
          speech_iface_.runtime.self, 0, &p));
      progress |= p;
      if (!progress) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    for (auto& t : threads) {
      t.join();
    }
    return responses;
  };

  // 1. Standard request without tap_id omits X-Loom-Tap-Status.
  {
    const auto r = send_speech({
        R"({"model":"tap-speech","input":"hi","voice":"default","response_format":"pcm"})",
    });
    ASSERT_EQ(r[0].find("HTTP/1.1 200 "), 0u) << r[0];
    EXPECT_EQ(r[0].find("X-Loom-Tap-Status"), std::string::npos) << r[0];
  }
  // 2. Valid tap_id hits and emits X-Loom-Tap-Status: hit.
  {
    const std::string body =
        std::string(
            R"({"model":"tap-speech","input":"hi","voice":"default","response_format":"pcm","tap_id":")") +
        tap_id + R"("})";
    const auto r = send_speech({body});
    ASSERT_EQ(r[0].find("HTTP/1.1 200 "), 0u) << r[0];
    EXPECT_NE(r[0].find("X-Loom-Tap-Status: hit\r\n"), std::string::npos)
        << r[0];
    const std::vector<int16_t> pcm = DecodeHttpPcmSamples(r[0]);
    const size_t expected_samples = kTapHeaderWords + tokens.size() * kTapDim;
    ASSERT_EQ(pcm.size(), expected_samples);
    size_t nonzero = 0;
    for (int16_t sample : pcm) {
      if (sample != 0) {
        ++nonzero;
      }
    }
    EXPECT_GT(nonzero, tokens.size() * kTapDim / 2);
  }
  // 3. Unknown tap_id with tap_optional:true falls back cleanly.
  {
    const auto r = send_speech({
        R"({"model":"tap-speech","input":"hi","voice":"default","response_format":"pcm","tap_id":"tap_00000000000000000000000000000000","tap_optional":true})",
    });
    ASSERT_EQ(r[0].find("HTTP/1.1 200 "), 0u) << r[0];
    EXPECT_NE(r[0].find("X-Loom-Tap-Status: miss-fallback\r\n"),
              std::string::npos)
        << r[0];
  }
  // 4. Unknown tap_id with tap_optional:false returns 404 (not 410).
  {
    const auto r = send_speech({
        R"({"model":"tap-speech","input":"hi","voice":"default","response_format":"pcm","tap_id":"tap_00000000000000000000000000000000","tap_optional":false})",
    });
    ASSERT_EQ(r[0].find("HTTP/1.1 404 "), 0u) << r[0];
  }
  // 5. tap_id + non-empty instructions returns 400.
  {
    const std::string body =
        std::string(
            R"({"model":"tap-speech","input":"hi","voice":"default","instructions":"calm","response_format":"pcm","tap_id":")") +
        tap_id + R"("})";
    const auto r = send_speech({body});
    ASSERT_EQ(r[0].find("HTTP/1.1 400 "), 0u) << r[0];
  }
  // 6. Two concurrent tap_id requests both succeed without cohort collision.
  {
    const std::string body =
        std::string(
            R"({"model":"tap-speech","input":"hi","voice":"default","response_format":"pcm","tap_id":")") +
        tap_id + R"("})";
    const auto r = send_speech({body, body});
    ASSERT_EQ(r[0].find("HTTP/1.1 200 "), 0u) << r[0];
    ASSERT_EQ(r[1].find("HTTP/1.1 200 "), 0u) << r[1];
    EXPECT_NE(r[0].find("X-Loom-Tap-Status: hit\r\n"), std::string::npos);
    EXPECT_NE(r[1].find("X-Loom-Tap-Status: hit\r\n"), std::string::npos);
  }
  // 7. Metadata mismatch (wrong layer) with tap_optional:true returns 400
  //    instead of silently falling back to miss-fallback.
  {
    loom_serve_tap_metadata_t bad_meta = meta;
    bad_meta.layer = kTapLayer + 1u;
    char bad_tap_id[LOOM_SERVE_TAP_ID_MAX_BYTES] = {};
    IREE_ASSERT_OK(loom_serve_tap_store_put(
        tap_store_, iree_time_now(), sink_ctx_.retained_capture, 0, &bad_meta,
        bad_tap_id, sizeof(bad_tap_id)));
    loom_serve_text_capture_release(sink_ctx_.retained_capture);
    sink_ctx_.retained_capture = nullptr;
    const std::string body =
        std::string(
            R"({"model":"tap-speech","input":"hi","voice":"default","response_format":"pcm","tap_optional":true,"tap_id":")") +
        bad_tap_id + R"("})";
    const auto r = send_speech({body});
    ASSERT_EQ(r[0].find("HTTP/1.1 400 "), 0u) << r[0];
    EXPECT_EQ(r[0].find("X-Loom-Tap-Status: miss-fallback"), std::string::npos)
        << r[0];
  }
  // 8. Disabled tap store returns 501 even when tap_optional:true.
  {
    const loom_serve_speech_service_options_t no_tap_opts = {
        .name = IREE_SV("tap-speech-disabled"),
        .pending_capacity = 4,
        .tap_store = nullptr,
    };
    loom_serve_speech_service_t* disabled_svc = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_service_allocate(
        host_, loom_serve_speech_model_generator(speech_model_), &no_tap_opts,
        nullptr, allocator_, &disabled_svc));
    auto disabled_iface = loom_serve_speech_service_interface(disabled_svc);
    disabled_iface.runtime.vtable->set_observer(
        disabled_iface.runtime.self, {.wake = NoopWake, .user_data = nullptr});
    std::string resp;
    std::thread client_thread([&] {
      const std::string req_str = BuildSpeechHttpRequest(
          R"({"model":"tap-speech-disabled","input":"hi","voice":"default","response_format":"pcm","tap_optional":true,"tap_id":"tap_00000000000000000000000000000000"})");
      loom_serve::testing::TcpClient client;
      iree_status_t st =
          client.Connect(loom_serve_http_listener_address(listener_));
      if (iree_status_is_ok(st)) {
        st = client.Send(iree_make_string_view(req_str.data(), req_str.size()));
      }
      if (iree_status_is_ok(st)) {
        st = client.ReadToEnd(&resp);
      }
      IREE_EXPECT_OK(st);
    });
    for (int iter = 0; iter < 5000 && resp.empty(); ++iter) {
      if (auto* claim = loom_serve_http_server_take_request(server_)) {
        disabled_iface.http.accept(disabled_iface.http.self, claim, 0);
      }
      bool p = false;
      IREE_EXPECT_OK(disabled_iface.runtime.vtable->advance(
          disabled_iface.runtime.self, 0, &p));
      if (!p) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    client_thread.join();
    loom_serve_speech_service_free(disabled_svc);
    ASSERT_EQ(resp.find("HTTP/1.1 501 "), 0u) << resp;
  }
}

}  // namespace
