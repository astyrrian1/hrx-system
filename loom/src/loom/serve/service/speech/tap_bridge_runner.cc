// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Standalone live-card Qwen3-Omni TAP_LAYER=24 bridge proof binary.
//
// Loads BOTH a Thinker encode card (e.g. preset "encode-tap24") and a Speech
// Talker/Code2Wav card in one process on one shared HAL device and elastic
// pool, executes Thinker encode via the real loom_serve_text_service_t with
// capture_sink installed, hands the live device-resident
// loom_serve_text_capture_t* zero-copy into
// loom_serve_speech_service_try_open_conditioned, streams PCM out to a 24 kHz
// mono PCM16 WAV file, and emits JSON metrics.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "iree/async/address.h"
#include "iree/base/api.h"
#include "iree/base/threading/notification.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/driver_registry.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tooling/device_util.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/device/pool.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/host/host.h"
#include "loom/serve/server/configuration.h"
#include "loom/serve/service/service.h"
#include "loom/serve/service/speech/model.h"
#include "loom/serve/service/speech/request.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/stream.h"
#include "loom/serve/service/speech/voice_load.h"
#include "loom/serve/service/text/capture.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"
#include "loomc/target/configured.h"

#ifndef LOOM_SERVE_CONFIG_HAVE_X86
#define LOOM_SERVE_CONFIG_HAVE_X86 0
#endif
#ifndef LOOM_SERVE_CONFIG_HAVE_AMDGPU
#define LOOM_SERVE_CONFIG_HAVE_AMDGPU 0
#endif
#ifndef LOOM_SERVE_CONFIG_HAVE_SPIRV
#define LOOM_SERVE_CONFIG_HAVE_SPIRV 0
#endif
#ifndef LOOM_SERVE_CONFIG_HAVE_XDNA
#define LOOM_SERVE_CONFIG_HAVE_XDNA 0
#endif

#if LOOM_SERVE_CONFIG_HAVE_X86
#include "loomc/target/cpu/iree_hal.h"
#endif
#if LOOM_SERVE_CONFIG_HAVE_AMDGPU
#include "loomc/target/amdgpu/iree_hal.h"
#endif
#if LOOM_SERVE_CONFIG_HAVE_SPIRV
#include "loomc/target/spirv/iree_hal.h"
#endif
#if LOOM_SERVE_CONFIG_HAVE_XDNA
#include "loomc/target/amd/xdna/iree_hal.h"
#endif

IREE_FLAG(string, thinker_model, "",
          "Path to Thinker model.json card supporting encode mode.");
IREE_FLAG(string, thinker_preset, "encode-tap24",
          "Preset name for Thinker model card.");
IREE_FLAG(string, speech_model, "", "Path to Speech model.json card.");
IREE_FLAG(string, speech_preset, "", "Optional preset name for Speech card.");
IREE_FLAG(string, device,
          "amdgpu://0?maximum_queue_count=1&completion_spin_ns=4294967295",
          "HAL device URI.");
IREE_FLAG(int64_t, memory_bytes, 42949672960ll,
          "Elastic pool physical backing budget in bytes (default 40 GiB).");
IREE_FLAG(int32_t, workers, 8, "Host task executor worker count.");
IREE_FLAG(string, text, "Hello, someone is at the front door.",
          "Input text to synthesize in Speech Talker.");
IREE_FLAG(string, thinker_prompt, "",
          "Optional distinct prompt encoded by Thinker encode-tap24 "
          "(defaults to --text when empty).");
IREE_FLAG(string, voice, "chelsie", "Speech voice ID.");
IREE_FLAG(int64_t, seed, 0, "Optional synthesis RNG seed.");
IREE_FLAG(float, speed, 1.0f, "Synthesis speed in [0.25, 4.0].");
IREE_FLAG(string, out_wav, "", "Output 24 kHz mono PCM16 WAV file path.");
IREE_FLAG(string, out_json, "", "Output JSON metrics file path.");

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void NoopWake(void*) {}

void NotifyWake(void* user_data) {
  iree_notification_post(static_cast<iree_notification_t*>(user_data),
                         IREE_ALL_WAITERS);
}

std::string JsonEscape(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 2);
  for (unsigned char c : input) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

iree_status_t WriteWavPcm16(const std::string& path,
                            const std::vector<float>& samples,
                            uint32_t sample_rate, uint16_t channels,
                            double* out_rms, double* out_peak, double* out_dc,
                            double* out_clip_pct) {
  std::vector<int16_t> pcm(samples.size());
  double sum = 0.0;
  double sum_sq = 0.0;
  double peak = 0.0;
  size_t clipped = 0;
  for (size_t i = 0; i < samples.size(); ++i) {
    double v = static_cast<double>(samples[i]);
    if (!std::isfinite(v)) v = 0.0;
    sum += v;
    sum_sq += v * v;
    const double av = std::abs(v);
    if (av > peak) peak = av;
    if (av >= 1.0) ++clipped;
    double clamped = std::max(-1.0, std::min(1.0, v));
    pcm[i] = static_cast<int16_t>(std::llround(clamped * 32767.0));
  }
  const double n = samples.empty() ? 1.0 : static_cast<double>(samples.size());
  *out_rms = std::sqrt(sum_sq / n);
  *out_peak = peak;
  *out_dc = sum / n;
  *out_clip_pct = 100.0 * static_cast<double>(clipped) / n;

  const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
  const uint32_t riff_size = 36u + data_bytes;
  const uint32_t byte_rate = sample_rate * channels * sizeof(int16_t);
  const uint16_t block_align = static_cast<uint16_t>(channels * sizeof(int16_t));
  const uint16_t bits_per_sample = 16;
  const uint16_t audio_format = 1;
  const uint32_t fmt_size = 16;

  std::ofstream file(path, std::ios::binary);
  if (!file.good()) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "failed to open output WAV '%s'", path.c_str());
  }
  file.write("RIFF", 4);
  file.write(reinterpret_cast<const char*>(&riff_size), 4);
  file.write("WAVEfmt ", 8);
  file.write(reinterpret_cast<const char*>(&fmt_size), 4);
  file.write(reinterpret_cast<const char*>(&audio_format), 2);
  file.write(reinterpret_cast<const char*>(&channels), 2);
  file.write(reinterpret_cast<const char*>(&sample_rate), 4);
  file.write(reinterpret_cast<const char*>(&byte_rate), 4);
  file.write(reinterpret_cast<const char*>(&block_align), 2);
  file.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
  file.write("data", 4);
  file.write(reinterpret_cast<const char*>(&data_bytes), 4);
  if (data_bytes) {
    file.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
  }
  file.close();
  if (!file.good()) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "failed writing output WAV '%s'", path.c_str());
  }
  return iree_ok_status();
}

iree_status_t SendLoopbackHttp(const iree_async_address_t* address,
                               const std::string& request,
                               std::string* out_response) {
  char addr_buf[IREE_ASYNC_ADDRESS_MAX_FORMAT_LENGTH];
  iree_string_view_t formatted;
  IREE_RETURN_IF_ERROR(
      iree_async_address_format(address, sizeof(addr_buf), addr_buf, &formatted));
  const std::string host_port(formatted.data, formatted.size);
  const size_t colon = host_port.rfind(':');
  if (colon == std::string::npos) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "unexpected listener address '%s'",
                            host_port.c_str());
  }
  const int port = std::atoi(host_port.c_str() + colon + 1);
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return iree_make_status(IREE_STATUS_INTERNAL, "socket() failed");
  }
  sockaddr_in sin = {};
  sin.sin_family = AF_INET;
  sin.sin_port = htons(static_cast<uint16_t>(port));
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(fd, reinterpret_cast<sockaddr*>(&sin), sizeof(sin)) != 0) {
    close(fd);
    return iree_make_status(IREE_STATUS_INTERNAL, "connect() failed");
  }
  size_t sent = 0;
  while (sent < request.size()) {
    ssize_t n = send(fd, request.data() + sent, request.size() - sent, 0);
    if (n <= 0) {
      close(fd);
      return iree_make_status(IREE_STATUS_DATA_LOSS, "send() failed");
    }
    sent += static_cast<size_t>(n);
  }
  char buf[4096];
  while (true) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      out_response->append(buf, static_cast<size_t>(n));
    } else if (n == 0) {
      break;
    } else {
      close(fd);
      return iree_make_status(IREE_STATUS_DATA_LOSS, "recv() failed");
    }
  }
  close(fd);
  return iree_ok_status();
}

struct BridgeState {
  loom_serve_speech_service_t* speech_service = nullptr;
  loom_serve_speech_stream_t* speech_stream = nullptr;
  iree_allocator_t allocator = iree_allocator_system();
  std::string text;
  std::string voice;
  uint64_t seed = 0;
  float speed = 1.0f;

  Clock::time_point encode_start;
  Clock::time_point capture_time;
  bool capture_called = false;
  bool tap2_attached = false;
  size_t capture_bytes = 0;
  size_t capture_tokens = 0;
  size_t capture_span_count = 0;
  iree_status_t open_status = iree_ok_status();
};

iree_status_t BridgeCaptureSink(void* user_data,
                                const loom_serve_text_capture_event_t* event) {
  auto* st = static_cast<BridgeState*>(user_data);
  st->capture_time = Clock::now();
  st->capture_called = true;
  if (!event->capture) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "capture_sink received NULL capture");
  }
  if (!event->final) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "tap_bridge_runner requires single-chunk final encode capture");
  }
  if (!event->token_count ||
      event->token_count > LOOM_SERVE_SPEECH_TAP24_MAX_TOKENS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "captured token_count %zu out of range [1, %u]",
                            event->token_count,
                            LOOM_SERVE_SPEECH_TAP24_MAX_TOKENS);
  }
  st->capture_tokens = event->token_count;
  st->capture_span_count = loom_serve_text_capture_span_count(event->capture);
  if (event->span_index >= st->capture_span_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "capture span_index %zu >= span_count %zu",
                            event->span_index, st->capture_span_count);
  }
  const iree_hal_buffer_ref_t span_ref =
      loom_serve_text_capture_span(event->capture, event->span_index);
  st->capture_bytes = static_cast<size_t>(span_ref.length);

  // Leave instructions empty so speech/model.c synthesizes the 64-byte TAP2
  // header directly for prepare_request (safe even for token_count >= 128).
  loom_serve_speech_request_t req = {};
  iree_status_t status = loom_serve_speech_request_initialize_text(
      iree_make_cstring_view(st->text.c_str()),
      iree_make_cstring_view(st->voice.c_str()), iree_string_view_empty(),
      st->seed, st->speed, st->allocator, &req);
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_request_attach_tap_capture(
        &req, event->capture, event->span_index, LOOM_SERVE_SPEECH_TAP24_LAYER,
        LOOM_SERVE_SPEECH_TAP24_DIM,
        static_cast<uint32_t>(event->token_count));
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_service_try_open_conditioned(
        st->speech_service, &req, &st->speech_stream);
  }
  if (iree_status_is_ok(status) && !st->speech_stream) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "speech service rejected conditioned open (full)");
  }
  if (iree_status_is_ok(status)) {
    st->tap2_attached = true;
  } else {
    st->open_status = iree_status_clone(status);
  }
  loom_serve_speech_request_deinitialize(&req);
  return status;
}

iree_status_t Run(int* out_exit_code) {
  *out_exit_code = 1;
  if (!FLAG_thinker_model[0] || !FLAG_speech_model[0] || !FLAG_out_wav[0] ||
      !FLAG_out_json[0]) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "required flags: --thinker_model, --speech_model, --out_wav, --out_json");
  }
  if (FLAG_workers <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--workers must be positive");
  }

  const iree_allocator_t allocator = iree_allocator_system();
  const loomc_iree_hal_target_provider_t* target_providers[] = {
#if LOOM_SERVE_CONFIG_HAVE_X86
      loomc_cpu_iree_hal_target_provider(),
#endif
#if LOOM_SERVE_CONFIG_HAVE_AMDGPU
      loomc_amdgpu_iree_hal_target_provider(),
#endif
#if LOOM_SERVE_CONFIG_HAVE_SPIRV
      loomc_spirv_iree_hal_target_provider(),
#endif
#if LOOM_SERVE_CONFIG_HAVE_XDNA
      loomc_xdna_iree_hal_target_provider(),
#endif
  };
  const loom_runtime_compiler_options_t compiler_options = {
      .target_environment_create = loomc_target_environment_create_configured,
      .target_providers = target_providers,
      .target_provider_count = IREE_ARRAYSIZE(target_providers),
  };

  loom_runtime_host_t* host = nullptr;
  iree_hal_driver_t* driver = nullptr;
  loom_runtime_device_group_t* group = nullptr;
  loom_runtime_pool_t* pool = nullptr;
  loom_serve_model_configuration_t thinker_cfg = {};
  loom_serve_model_configuration_t speech_cfg = {};
  loom_serve_text_model_t* text_model = nullptr;
  loom_serve_text_service_t* text_service = nullptr;
  loom_serve_speech_model_t* speech_model = nullptr;
  loom_serve_speech_service_t* speech_service = nullptr;
  loom_serve_speech_voice_load_t* voice_load = nullptr;
  loom_serve_http_server_t* server = nullptr;
  loom_serve_http_listener_t* listener = nullptr;
  BridgeState bridge = {};
  bridge.allocator = allocator;
  bridge.text = FLAG_text;
  bridge.voice = FLAG_voice;
  bridge.seed = static_cast<uint64_t>(FLAG_seed);
  bridge.speed = FLAG_speed;

  iree_status_t status = loom_runtime_host_create(
      static_cast<iree_host_size_t>(FLAG_workers), nullptr, &compiler_options,
      allocator, &host);

  const iree_string_view_t device_uri = iree_make_cstring_view(FLAG_device);
  iree_string_view_t scheme = device_uri;
  const iree_host_size_t colon_slash = iree_string_view_find_first_of(device_uri, IREE_SV(":?"), 0);
  if (colon_slash != IREE_STRING_VIEW_NPOS) {
    scheme = iree_string_view_substr(device_uri, 0, colon_slash);
  }
  if (iree_status_is_ok(status)) {
    if (iree_string_view_equal(scheme, IREE_SV("task"))) {
      driver = loom_runtime_host_task_driver(host);
      iree_hal_driver_retain(driver);
    } else {
      status = iree_hal_driver_registry_acquire_driver(
          iree_hal_available_driver_registry(), scheme, &driver);
    }
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_device_options_t dev_opts = {};
    dev_opts.driver = driver;
    dev_opts.uri = device_uri;
    dev_opts.name = IREE_SV("device");
    dev_opts.completion_wait_flags = IREE_ASYNC_WAIT_FLAG_ACTIVE;
    status = loom_runtime_device_group_allocate(host, 1, &dev_opts, allocator,
                                                &group);
  }
  iree_hal_driver_release(driver);
  driver = nullptr;

  if (iree_status_is_ok(status)) {
    loom_runtime_pool_options_t pool_opts = {};
    pool_opts.elastic = true;
    pool_opts.weight_slab_size = 1024ull * 1024ull * 1024ull;
    pool_opts.state_slab_size = 64ull * 1024ull * 1024ull;
    pool_opts.memory_limit = static_cast<uint64_t>(FLAG_memory_bytes);
    loom_runtime_pool_binding_t binding = {
        .name = IREE_SV("shared"),
        .device_mask = 1u,
    };
    status = loom_runtime_device_group_create_pool(group, binding, &pool_opts,
                                                   &pool);
  }

  // Load Thinker & Speech model card configurations.
  if (iree_status_is_ok(status)) {
    status = loom_serve_model_configuration_load(
        iree_make_cstring_view(FLAG_thinker_model),
        iree_make_cstring_view(FLAG_thinker_preset), allocator, &thinker_cfg);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_model_configuration_load(
        iree_make_cstring_view(FLAG_speech_model),
        iree_make_cstring_view(FLAG_speech_preset), allocator, &speech_cfg);
  }
  if (iree_status_is_ok(status) &&
      thinker_cfg.kind != LOOM_SERVICE_KIND_SEQUENCE) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "thinker card/preset must select kind 'sequence' (got %d)",
        static_cast<int>(thinker_cfg.kind));
  }
  if (iree_status_is_ok(status) &&
      speech_cfg.kind != LOOM_SERVICE_KIND_SPEECH) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "speech card must select kind 'speech' (got %d)",
                              static_cast<int>(speech_cfg.kind));
  }

  loom_runtime_device_t* device =
      group ? loom_runtime_device_group_at(group, 0) : nullptr;

  // Load Speech model first so its built-in tokenizer is ready.
  if (iree_status_is_ok(status)) {
    const loom_serve_speech_model_options_t sm_opts = {
        .sources = speech_cfg.sources,
        .asset_directory = speech_cfg.assets,
        .options = speech_cfg.options,
    };
    fprintf(stderr, "[tap_bridge] loading speech model: %s\n",
            FLAG_speech_model);
    status = loom_serve_speech_model_allocate(device, pool, &sm_opts, allocator,
                                              &speech_model);
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_speech_service_options_t ss_opts = {
        .name = speech_cfg.name,
        .pending_capacity =
            speech_cfg.pending_requests ? speech_cfg.pending_requests : 4,
    };
    status = loom_serve_speech_service_allocate(
        host, loom_serve_speech_model_generator(speech_model), &ss_opts,
        nullptr, allocator, &speech_service);
  }
  loom_serve_service_t speech_iface = {};
  loom_serve_service_t text_iface = {};
  if (iree_status_is_ok(status)) {
    speech_iface = loom_serve_speech_service_interface(speech_service);
    speech_iface.runtime.vtable->set_observer(
        speech_iface.runtime.self, {.wake = NoopWake, .user_data = nullptr});
    fprintf(stderr, "[tap_bridge] loading built-in voices...\n");
    status = loom_serve_speech_voice_load_allocate(
        host, &speech_cfg.sources, speech_service,
        {.wake = NoopWake, .user_data = nullptr}, allocator, &voice_load);
  }
  const Clock::time_point voice_load_start = Clock::now();
  const Clock::time_point voice_load_deadline =
      voice_load_start + std::chrono::seconds(30);
  while (iree_status_is_ok(status) && voice_load) {
    if (Clock::now() >= voice_load_deadline) {
      status = iree_make_status(
          IREE_STATUS_DEADLINE_EXCEEDED,
          "timed out after 30s waiting for speech voice_load to complete");
      break;
    }
    status = iree_status_join(status, loom_runtime_device_group_advance(group));
    bool complete = false;
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_voice_load_advance(voice_load, false, &complete);
    }
    bool speech_progress = false;
    if (iree_status_is_ok(status) && !complete) {
      status = speech_iface.runtime.vtable->advance(
          speech_iface.runtime.self, 0, &speech_progress);
    }
    if (complete) break;
    if (!speech_progress) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  if (voice_load) {
    if (!iree_status_is_ok(status)) {
      bool cancel_done = false;
      for (int i = 0; i < 500 && !cancel_done; ++i) {
        iree_status_ignore(loom_runtime_device_group_advance(group));
        iree_status_ignore(
            loom_serve_speech_voice_load_advance(voice_load, true, &cancel_done));
        if (!cancel_done) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }
    }
    loom_serve_speech_voice_load_free(voice_load);
    voice_load = nullptr;
  }
  if (iree_status_is_ok(status) && speech_service) {
    speech_iface.runtime.vtable->set_observer(
        speech_iface.runtime.self, {.wake = NoopWake, .user_data = nullptr});
    fprintf(stderr, "[tap_bridge] built-in voices ready in %.1f ms\n",
            MsSince(voice_load_start, Clock::now()));
  }

  // Load Thinker encode model on the exact same device & elastic pool.
  if (iree_status_is_ok(status)) {
    const loom_serve_text_configuration_t* text_cfg =
        &thinker_cfg.text;
    loom_runtime_memory_pool_t* memory_pool = loom_runtime_pool_memory(pool);
    const uint64_t cache_limit_bytes =
        memory_pool ? loom_runtime_memory_pool_limit(memory_pool) : 0;
    const loom_runtime_memory_geometry_t state_geometry =
        memory_pool ? loom_runtime_pool_state_geometry(pool)
                    : loom_runtime_memory_geometry_t{};
    const uint64_t cache_reservation_limit_bytes =
        state_geometry.mapping_size
            ? state_geometry.maximum_reservation_size -
                  state_geometry.maximum_reservation_size %
                      state_geometry.mapping_size
            : 0;
    const loom_serve_text_options_t tm_opts = {
        .mode = LOOM_SERVE_TEXT_MODE_ENCODE,
        .sources = thinker_cfg.sources,
        .prefill_capacity = text_cfg->prefill_capacity,
        .context_capacity = text_cfg->context_capacity,
        .pool_capacity = memory_pool ? 0 : text_cfg->context_capacity,
        .cache_limit_bytes = cache_limit_bytes,
        .cache_reservation_limit_bytes = cache_reservation_limit_bytes,
        .span_capacity = text_cfg->max_sessions
                             ? std::min(text_cfg->max_sessions,
                                        text_cfg->prefill_capacity)
                             : text_cfg->prefill_capacity,
        .draft_depth = text_cfg->draft_depth,
        .weights_path = text_cfg->weights,
        .tokenizer_path = text_cfg->tokenizer,
        .row_count = text_cfg->rows ? text_cfg->rows : 1,
        .checkpoint_capacity = text_cfg->checkpoint_capacity,
        .options = thinker_cfg.options,
    };
    fprintf(stderr, "[tap_bridge] loading thinker encode model: %s (preset=%s)\n",
            FLAG_thinker_model, FLAG_thinker_preset);
    status = loom_serve_text_model_allocate(device, pool, &tm_opts, allocator,
                                            &text_model);
  }

  if (iree_status_is_ok(status)) {
    bridge.speech_service = speech_service;
    const loom_serve_text_configuration_t* text_cfg =
        &thinker_cfg.text;
    const loom_serve_text_service_options_t ts_opts = {
        .name = thinker_cfg.name,
        .row_count = text_cfg->rows ? text_cfg->rows : 1,
        .max_sessions = text_cfg->max_sessions,
        .chunk_size = text_cfg->prefill_capacity,
        .default_max_tokens = 1,
        .pending_capacity =
            thinker_cfg.pending_requests ? thinker_cfg.pending_requests : 4,
        .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
        .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
        .continuation_epochs = 1,
        .capture_sink = {
            .callback = BridgeCaptureSink,
            .user_data = &bridge,
        },
    };
    status = loom_serve_text_service_allocate(text_model, &ts_opts, nullptr,
                                              allocator, &text_service);
  }
  if (iree_status_is_ok(status)) {
    text_iface = loom_serve_text_service_interface(text_service);
    text_iface.runtime.vtable->set_observer(
        text_iface.runtime.self, {.wake = NoopWake, .user_data = nullptr});
  }

  // Tokenize input prompt using speech card tokenizer.
  std::vector<int32_t> token_ids;
  if (iree_status_is_ok(status)) {
    const iree_tokenizer_t* tokenizer =
        loom_serve_speech_model_generator(speech_model).tokenizer;
    if (!tokenizer) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "speech model does not expose a tokenizer");
    } else {
      token_ids.resize(LOOM_SERVE_SPEECH_TAP24_MAX_TOKENS);
      iree_host_size_t token_count = 0;
      const iree_tokenizer_token_output_t out =
          iree_tokenizer_make_token_output(token_ids.data(), nullptr, nullptr,
                                           token_ids.size());
      const char* thinker_input =
          FLAG_thinker_prompt[0] ? FLAG_thinker_prompt : FLAG_text;
      status = iree_tokenizer_encode(
          tokenizer, iree_make_cstring_view(thinker_input),
          IREE_TOKENIZER_ENCODE_FLAG_NONE, out, allocator, &token_count);
      if (iree_status_is_ok(status)) {
        token_ids.resize(token_count);
        fprintf(stderr,
                "[tap_bridge] tokenized %zu thinker tokens (distinct=%s)\n",
                token_count, FLAG_thinker_prompt[0] ? "true" : "false");
      }
    }
  }

  // Open loopback HTTP listener to feed /v1/sequences through the real text
  // service pipeline.
  if (iree_status_is_ok(status)) {
    auto server_opts = loom_serve_http_server_options_default();
    status = loom_serve_http_server_allocate(
        loom_runtime_host_proactor_pool(host), &server_opts, allocator,
        &server);
  }
  if (iree_status_is_ok(status)) {
    auto listener_opts = loom_serve_http_listener_options_default();
    listener_opts.address = IREE_SV("127.0.0.1:0");
    status = loom_serve_http_listener_allocate(server, &listener_opts,
                                               allocator, &listener);
  }

  std::vector<float> audio_samples;
  bool got_first_audio = false;
  Clock::time_point first_audio_time;
  Clock::time_point speech_done_time;
  uint32_t sample_rate = 24000;
  uint16_t channels = 1;

  if (iree_status_is_ok(status)) {
    loom_serve_http_server_set_observer(
        server, {.wake = NoopWake, .user_data = nullptr});
    const auto fmt = loom_serve_speech_model_generator(speech_model).format;
    sample_rate = fmt.sample_rate;
    channels = static_cast<uint16_t>(fmt.channels);

    std::ostringstream body;
    body << "{\"model\":\""
         << std::string(thinker_cfg.name.data, thinker_cfg.name.size)
         << "\",\"position\":0,\"token_ids\":[";
    for (size_t i = 0; i < token_ids.size(); ++i) {
      if (i) body << ",";
      body << token_ids[i];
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

    std::atomic<bool> http_done{false};
    iree_status_t http_status = iree_ok_status();
    std::string http_response;
    bridge.encode_start = Clock::now();
    std::thread http_thread([&] {
      http_status = SendLoopbackHttp(loom_serve_http_listener_address(listener),
                                     req_str, &http_response);
      http_done.store(true);
    });

    while (iree_status_is_ok(status)) {
      bool progress = false;
      status = iree_status_join(status, loom_runtime_device_group_advance(group));
      if (!iree_status_is_ok(status)) break;
      if (auto* claim = loom_serve_http_server_take_request(server)) {
        text_iface.http.accept(text_iface.http.self, claim, 0);
        progress = true;
      }
      if (text_service) {
        bool p = false;
        status = text_iface.runtime.vtable->advance(text_iface.runtime.self, 0,
                                                    &p);
        progress |= p;
      }
      if (iree_status_is_ok(status) && speech_service) {
        bool p = false;
        status = speech_iface.runtime.vtable->advance(speech_iface.runtime.self,
                                                      0, &p);
        progress |= p;
      }
      if (bridge.speech_stream) {
        while (const auto* block =
                   loom_serve_speech_stream_peek(bridge.speech_stream)) {
          if (block->samples.data_length > 0) {
            if (!got_first_audio) {
              first_audio_time = Clock::now();
              got_first_audio = true;
            }
            const size_t n = block->samples.data_length / sizeof(float);
            const auto* src = reinterpret_cast<const float*>(block->samples.data);
            audio_samples.insert(audio_samples.end(), src, src + n);
          }
          loom_serve_speech_stream_consume(bridge.speech_stream);
          progress = true;
        }
        if (loom_serve_speech_stream_is_complete(bridge.speech_stream)) {
          if (speech_done_time == Clock::time_point{}) {
            speech_done_time = Clock::now();
          }
          if (http_done.load()) break;
        } else {
          iree_status_t st =
              loom_serve_speech_stream_status(bridge.speech_stream);
          if (!iree_status_is_ok(st)) {
            status = st;
            break;
          }
        }
      } else if (http_done.load() && !bridge.capture_called) {
        status = iree_make_status(
            IREE_STATUS_INTERNAL,
            "thinker /v1/sequences finished without invoking capture_sink: %s",
            http_response.c_str());
        break;
      }
      if (!progress) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    http_thread.join();
    if (iree_status_is_ok(status)) {
      status = http_status;
    }
    if (iree_status_is_ok(status) &&
        http_response.find("HTTP/1.1 200 ") == std::string::npos) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "thinker /v1/sequences returned non-200: %s",
                                http_response.c_str());
    }
  }

  if (iree_status_is_ok(status) && !iree_status_is_ok(bridge.open_status)) {
    status = bridge.open_status;
    bridge.open_status = iree_ok_status();
  }
  iree_status_free(bridge.open_status);

  // Close stream and cleanly tear down both services & models before writing
  // final capture_released_clean metric.
  if (bridge.speech_stream) {
    loom_serve_speech_stream_close(bridge.speech_stream);
    bridge.speech_stream = nullptr;
  }
  if (text_service) {
    auto iface = loom_serve_text_service_interface(text_service);
    for (int i = 0; i < 500; ++i) {
      bool progress = false;
      status = iree_status_join(status, loom_runtime_device_group_advance(group));
      status = iree_status_join(
          status,
          iface.runtime.vtable->advance(
              iface.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress));
      if (!iface.runtime.vtable->is_pending(iface.runtime.self)) break;
      if (!progress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    iface.runtime.vtable->set_observer(iface.runtime.self, {});
    loom_serve_text_service_free(text_service, iree_status_code(status));
  }
  if (speech_service) {
    auto iface = loom_serve_speech_service_interface(speech_service);
    for (int i = 0; i < 500; ++i) {
      bool progress = false;
      status = iree_status_join(status, loom_runtime_device_group_advance(group));
      status = iree_status_join(
          status,
          iface.runtime.vtable->advance(
              iface.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress));
      if (!iface.runtime.vtable->is_pending(iface.runtime.self)) break;
      if (!progress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    iface.runtime.vtable->set_observer(iface.runtime.self, {});
    loom_serve_speech_service_free(speech_service);
  }
  if (server) loom_serve_http_server_request_stop(server);
  status = iree_status_join(status, loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  status = iree_status_join(status, loom_serve_text_model_free(text_model));
  status = iree_status_join(status, loom_serve_speech_model_free(speech_model));
  const bool capture_released_clean =
      iree_status_is_ok(status) && bridge.tap2_attached;
  if (group) {
    status = iree_status_join(status, loom_runtime_device_group_free(group));
  }
  loom_runtime_host_release(host);

  double rms = 0.0, peak = 0.0, dc = 0.0, clip_pct = 0.0;
  if (iree_status_is_ok(status)) {
    status = WriteWavPcm16(FLAG_out_wav, audio_samples, sample_rate, channels,
                           &rms, &peak, &dc, &clip_pct);
  }
  if (iree_status_is_ok(status)) {
    const double thinker_encode_ms =
        MsSince(bridge.encode_start, bridge.capture_time);
    const double speech_ttfb_ms =
        got_first_audio ? MsSince(bridge.capture_time, first_audio_time) : 0.0;
    const double speech_total_ms =
        MsSince(bridge.capture_time, speech_done_time);
    const double audio_s =
        sample_rate > 0
            ? static_cast<double>(audio_samples.size()) /
                  static_cast<double>(sample_rate * channels)
            : 0.0;
    const double rtf = audio_s > 0.0 ? (speech_total_ms / 1000.0) / audio_s : 0.0;

    std::ostringstream json;
    json.setf(std::ios::fixed);
    json.precision(3);
    json << "{\n"
         << "  \"thinker_encode_ms\": " << thinker_encode_ms << ",\n"
         << "  \"capture_bytes\": " << bridge.capture_bytes << ",\n"
         << "  \"capture_tokens\": " << bridge.capture_tokens << ",\n"
         << "  \"capture_span_count\": " << bridge.capture_span_count << ",\n"
         << "  \"tap2_attached\": " << (bridge.tap2_attached ? "true" : "false")
         << ",\n"
         << "  \"speech_ttfb_ms\": " << speech_ttfb_ms << ",\n"
         << "  \"speech_total_ms\": " << speech_total_ms << ",\n"
         << "  \"audio_s\": " << audio_s << ",\n"
         << "  \"rtf\": " << rtf << ",\n";
    json.precision(6);
    json << "  \"rms\": " << rms << ",\n"
         << "  \"peak\": " << peak << ",\n"
         << "  \"dc\": " << dc << ",\n"
         << "  \"clip_pct\": " << clip_pct << ",\n"
         << "  \"capture_released_clean\": "
         << (capture_released_clean ? "true" : "false") << ",\n"
         << "  \"sample_rate\": " << sample_rate << ",\n"
         << "  \"channels\": " << channels << ",\n"
         << "  \"sample_count\": " << audio_samples.size() << ",\n"
         << "  \"voice\": \"" << JsonEscape(FLAG_voice) << "\",\n"
         << "  \"text\": \"" << JsonEscape(FLAG_text) << "\",\n"
         << "  \"thinker_prompt\": \""
         << JsonEscape(FLAG_thinker_prompt[0] ? FLAG_thinker_prompt : FLAG_text)
         << "\"\n"
         << "}\n";
    std::ofstream jf(FLAG_out_json);
    if (!jf.good()) {
      status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "failed to open output JSON '%s'", FLAG_out_json);
    } else {
      jf << json.str();
      jf.close();
      fprintf(stderr, "%s", json.str().c_str());
    }
  }

  loom_serve_model_configuration_deinitialize(&thinker_cfg);
  loom_serve_model_configuration_deinitialize(&speech_cfg);
  if (iree_status_is_ok(status)) {
    *out_exit_code = 0;
  }
  return status;
}

}  // namespace

int main(int argc, char** argv) {
  iree_flags_set_usage(
      "tap_bridge_runner",
      "End-to-end zero-copy Thinker (encode-tap24) -> Speech (TAP2) proof.\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  int exit_code = 1;
  iree_status_t status = Run(&exit_code);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return 1;
  }
  return exit_code;
}
