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
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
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
#include "loom/runtime/host/host.h"
#include "loom/runtime/storage/memory.h"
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
IREE_FLAG(string, batch_jsonl, "",
          "Optional JSONL batch file for warm multi-turn runs (one JSON object "
          "per line: id, thinker_prompt, text, voice, out_wav, warmup).");

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kPerTurnDeadline = std::chrono::seconds(60);

double MsSince(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void NoopWake(void*) {}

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

struct TurnSpec {
  std::string id;
  std::string thinker_prompt;
  std::string text;
  std::string voice;
  std::string out_wav;
  bool warmup = false;
};

struct TurnMetrics {
  std::string id;
  bool warmup = false;
  double thinker_encode_ms = 0.0;
  size_t capture_bytes = 0;
  size_t capture_tokens = 0;
  size_t capture_span_count = 0;
  bool tap2_attached = false;
  double speech_ttfb_ms = 0.0;
  double speech_total_ms = 0.0;
  double audio_s = 0.0;
  double rtf = 0.0;
  double rms = 0.0;
  double peak = 0.0;
  double dc = 0.0;
  double clip_pct = 0.0;
  uint32_t sample_rate = 24000;
  uint16_t channels = 1;
  size_t sample_count = 0;
  std::string voice;
  std::string text;
  std::string thinker_prompt;
};

class MinimalJsonParser {
 public:
  explicit MinimalJsonParser(const std::string& input, size_t line_no)
      : input_(input), line_no_(line_no) {}

  iree_status_t ParseBatchItem(TurnSpec* out) {
    *out = TurnSpec{};
    SkipWs();
    if (!Consume('{')) {
      return Fail("expected '{' at start of JSONL object");
    }
    SkipWs();
    if (Consume('}')) {
      SkipWs();
      if (pos_ != input_.size()) {
        return Fail("unexpected trailing characters after '}'");
      }
      return iree_ok_status();
    }
    while (true) {
      SkipWs();
      std::string key;
      IREE_RETURN_IF_ERROR(ParseString(&key));
      SkipWs();
      if (!Consume(':')) {
        return Fail("expected ':' after object key");
      }
      SkipWs();
      if (key == "id") {
        IREE_RETURN_IF_ERROR(ParseString(&out->id));
      } else if (key == "thinker_prompt") {
        IREE_RETURN_IF_ERROR(ParseString(&out->thinker_prompt));
      } else if (key == "text") {
        IREE_RETURN_IF_ERROR(ParseString(&out->text));
      } else if (key == "voice") {
        IREE_RETURN_IF_ERROR(ParseString(&out->voice));
      } else if (key == "out_wav") {
        IREE_RETURN_IF_ERROR(ParseString(&out->out_wav));
      } else if (key == "warmup") {
        IREE_RETURN_IF_ERROR(ParseBool(&out->warmup));
      } else {
        IREE_RETURN_IF_ERROR(SkipValue(0));
      }
      SkipWs();
      if (Consume(',')) {
        continue;
      }
      if (Consume('}')) {
        break;
      }
      return Fail("expected ',' or '}' in JSON object");
    }
    SkipWs();
    if (pos_ != input_.size()) {
      return Fail("unexpected trailing characters after '}'");
    }
    return iree_ok_status();
  }

 private:
  iree_status_t Fail(const char* msg) const {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "batch_jsonl line %zu col %zu: %s", line_no_,
                            pos_ + 1, msg);
  }

  void SkipWs() {
    while (pos_ < input_.size() &&
           (input_[pos_] == ' ' || input_[pos_] == '\t' ||
            input_[pos_] == '\r' || input_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool Consume(char c) {
    if (pos_ < input_.size() && input_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool ConsumeLiteral(const char* lit) {
    const size_t len = std::strlen(lit);
    if (input_.compare(pos_, len, lit) == 0) {
      pos_ += len;
      return true;
    }
    return false;
  }

  iree_status_t ParseHex4(uint32_t* out) {
    if (pos_ + 4 > input_.size()) {
      return Fail("truncated \\uXXXX escape");
    }
    uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = input_[pos_++];
      val <<= 4;
      if (c >= '0' && c <= '9') {
        val |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<uint32_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<uint32_t>(10 + (c - 'A'));
      } else {
        return Fail("invalid hex digit in \\uXXXX escape");
      }
    }
    *out = val;
    return iree_ok_status();
  }

  static void AppendUtf8(std::string* out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  iree_status_t ParseString(std::string* out) {
    if (!Consume('"')) {
      return Fail("expected '\"' for string value");
    }
    out->clear();
    while (pos_ < input_.size()) {
      const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
      if (c == '"') {
        return iree_ok_status();
      }
      if (c < 0x20) {
        return Fail("unescaped control character in string");
      }
      if (c == '\\') {
        if (pos_ >= input_.size()) {
          return Fail("truncated escape sequence in string");
        }
        const char esc = input_[pos_++];
        switch (esc) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            IREE_RETURN_IF_ERROR(ParseHex4(&cp));
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (!ConsumeLiteral("\\u")) {
                return Fail("missing low surrogate after high surrogate");
              }
              uint32_t low = 0;
              IREE_RETURN_IF_ERROR(ParseHex4(&low));
              if (low < 0xDC00u || low > 0xDFFFu) {
                return Fail("invalid low surrogate");
              }
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              return Fail("unexpected lone low surrogate");
            }
            AppendUtf8(out, cp);
            break;
          }
          default:
            return Fail("invalid escape sequence in string");
        }
      } else {
        out->push_back(static_cast<char>(c));
      }
    }
    return Fail("unterminated string");
  }

  iree_status_t ParseBool(bool* out) {
    if (ConsumeLiteral("true")) {
      *out = true;
      return iree_ok_status();
    }
    if (ConsumeLiteral("false")) {
      *out = false;
      return iree_ok_status();
    }
    return Fail("expected boolean 'true' or 'false'");
  }

  iree_status_t SkipNumber() {
    Consume('-');
    if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
      return Fail("invalid number");
    }
    if (input_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
      }
    }
    if (Consume('.')) {
      if (pos_ >= input_.size() ||
          !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        return Fail("invalid fractional number");
      }
      while (pos_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
      }
    }
    if (Consume('e') || Consume('E')) {
      if (!Consume('+')) Consume('-');
      if (pos_ >= input_.size() ||
          !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        return Fail("invalid exponent in number");
      }
      while (pos_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
      }
    }
    return iree_ok_status();
  }

  iree_status_t SkipValue(int depth) {
    if (depth > 16) {
      return Fail("JSON nesting depth exceeded");
    }
    SkipWs();
    if (pos_ >= input_.size()) {
      return Fail("unexpected end of JSON value");
    }
    const char c = input_[pos_];
    if (c == '"') {
      std::string ignored;
      return ParseString(&ignored);
    }
    if (c == 't' || c == 'f') {
      bool ignored = false;
      return ParseBool(&ignored);
    }
    if (c == 'n') {
      if (!ConsumeLiteral("null")) return Fail("invalid literal");
      return iree_ok_status();
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return SkipNumber();
    }
    if (c == '[') {
      ++pos_;
      SkipWs();
      if (Consume(']')) return iree_ok_status();
      while (true) {
        IREE_RETURN_IF_ERROR(SkipValue(depth + 1));
        SkipWs();
        if (Consume(',')) continue;
        if (Consume(']')) return iree_ok_status();
        return Fail("expected ',' or ']' in array");
      }
    }
    if (c == '{') {
      ++pos_;
      SkipWs();
      if (Consume('}')) return iree_ok_status();
      while (true) {
        SkipWs();
        std::string ignored_key;
        IREE_RETURN_IF_ERROR(ParseString(&ignored_key));
        SkipWs();
        if (!Consume(':')) return Fail("expected ':' in nested object");
        IREE_RETURN_IF_ERROR(SkipValue(depth + 1));
        SkipWs();
        if (Consume(',')) continue;
        if (Consume('}')) return iree_ok_status();
        return Fail("expected ',' or '}' in nested object");
      }
    }
    return Fail("unexpected token in JSON value");
  }

  const std::string& input_;
  size_t line_no_ = 0;
  size_t pos_ = 0;
};

iree_status_t LoadBatchJsonl(const std::string& path,
                             const std::string& default_voice,
                             std::vector<TurnSpec>* out_items) {
  out_items->clear();
  std::ifstream file(path);
  if (!file.good()) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "failed to open --batch_jsonl '%s'", path.c_str());
  }
  std::string line;
  size_t line_no = 0;
  while (std::getline(file, line)) {
    ++line_no;
    bool all_ws = true;
    for (unsigned char c : line) {
      if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
        all_ws = false;
        break;
      }
    }
    if (all_ws) continue;
    TurnSpec item;
    MinimalJsonParser parser(line, line_no);
    IREE_RETURN_IF_ERROR(parser.ParseBatchItem(&item));
    if (item.text.empty()) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "batch_jsonl line %zu missing non-empty 'text'",
                              line_no);
    }
    if (item.voice.empty()) {
      item.voice = default_voice;
    }
    out_items->push_back(std::move(item));
  }
  if (out_items->empty()) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "batch_jsonl '%s' contained no cases",
                            path.c_str());
  }
  return iree_ok_status();
}

void ComputeAudioStats(const std::vector<float>& samples, double* out_rms,
                       double* out_peak, double* out_dc,
                       double* out_clip_pct) {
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
  }
  const double n = samples.empty() ? 1.0 : static_cast<double>(samples.size());
  *out_rms = std::sqrt(sum_sq / n);
  *out_peak = peak;
  *out_dc = sum / n;
  *out_clip_pct = 100.0 * static_cast<double>(clipped) / n;
}

iree_status_t WriteWavPcm16(const std::string& path,
                            const std::vector<float>& samples,
                            uint32_t sample_rate, uint16_t channels,
                            double* out_rms, double* out_peak, double* out_dc,
                            double* out_clip_pct) {
  ComputeAudioStats(samples, out_rms, out_peak, out_dc, out_clip_pct);
  std::vector<int16_t> pcm(samples.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    double v = static_cast<double>(samples[i]);
    if (!std::isfinite(v)) v = 0.0;
    double clamped = std::max(-1.0, std::min(1.0, v));
    pcm[i] = static_cast<int16_t>(std::llround(clamped * 32767.0));
  }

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
  struct timeval snd_tv = {.tv_sec = 10, .tv_usec = 0};
  struct timeval rcv_tv = {.tv_sec = 70, .tv_usec = 0};
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));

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

void ResetBridgeForTurn(BridgeState* bridge, const TurnSpec& spec) {
  if (bridge->speech_stream) {
    loom_serve_speech_stream_close(bridge->speech_stream);
    bridge->speech_stream = nullptr;
  }
  bridge->text = spec.text;
  bridge->voice = spec.voice;
  bridge->seed = static_cast<uint64_t>(FLAG_seed);
  bridge->speed = FLAG_speed;
  bridge->encode_start = Clock::time_point{};
  bridge->capture_time = Clock::time_point{};
  bridge->capture_called = false;
  bridge->tap2_attached = false;
  bridge->capture_bytes = 0;
  bridge->capture_tokens = 0;
  bridge->capture_span_count = 0;
  iree_status_free(bridge->open_status);
  bridge->open_status = iree_ok_status();
}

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
    iree_status_free(st->open_status);
    st->open_status = iree_status_clone(status);
  }
  loom_serve_speech_request_deinitialize(&req);
  return status;
}

iree_status_t RunOneTurn(
    const TurnSpec& spec, loom_runtime_device_group_t* group,
    loom_serve_http_server_t* server, loom_serve_http_listener_t* listener,
    loom_serve_text_service_t* text_service,
    const loom_serve_service_t& text_iface,
    loom_serve_speech_service_t* speech_service,
    const loom_serve_service_t& speech_iface,
    const iree_tokenizer_t* tokenizer, iree_string_view_t thinker_name,
    BridgeState* bridge, uint32_t sample_rate, uint16_t channels,
    iree_allocator_t allocator, TurnMetrics* out_metrics) {
  *out_metrics = TurnMetrics{};
  out_metrics->id = spec.id;
  out_metrics->warmup = spec.warmup;
  out_metrics->sample_rate = sample_rate;
  out_metrics->channels = channels;
  out_metrics->voice = spec.voice;
  out_metrics->text = spec.text;
  const std::string thinker_input =
      spec.thinker_prompt.empty() ? spec.text : spec.thinker_prompt;
  out_metrics->thinker_prompt = thinker_input;

  std::vector<int32_t> token_ids(LOOM_SERVE_SPEECH_TAP24_MAX_TOKENS);
  iree_host_size_t token_count = 0;
  const iree_tokenizer_token_output_t out = iree_tokenizer_make_token_output(
      token_ids.data(), nullptr, nullptr, token_ids.size());
  IREE_RETURN_IF_ERROR(iree_tokenizer_encode(
      tokenizer,
      iree_make_string_view(thinker_input.data(), thinker_input.size()),
      IREE_TOKENIZER_ENCODE_FLAG_NONE, out, allocator, &token_count));
  if (token_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "thinker prompt tokenized to 0 tokens (id='%s')",
                            spec.id.c_str());
  }
  token_ids.resize(token_count);
  fprintf(stderr,
          "[tap_bridge] turn id='%s' warmup=%s tokenized %zu thinker tokens "
          "(distinct=%s)\n",
          spec.id.c_str(), spec.warmup ? "true" : "false", token_count,
          !spec.thinker_prompt.empty() ? "true" : "false");

  ResetBridgeForTurn(bridge, spec);

  // Always omit "session" (and X-Loom-Session header) with position:0 so
  // /v1/sequences allocates a fresh CSPRNG sequence handle and session per turn.
  std::ostringstream body;
  body << "{\"model\":\""
       << JsonEscape(std::string(thinker_name.data, thinker_name.size))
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

  std::vector<float> audio_samples;
  bool got_first_audio = false;
  Clock::time_point first_audio_time;
  Clock::time_point speech_done_time;

  std::atomic<bool> http_done{false};
  iree_status_t http_status = iree_ok_status();
  std::string http_response;
  bridge->encode_start = Clock::now();
  const Clock::time_point turn_deadline =
      bridge->encode_start + kPerTurnDeadline;
  std::thread http_thread([&] {
    http_status = SendLoopbackHttp(loom_serve_http_listener_address(listener),
                                   req_str, &http_response);
    http_done.store(true);
  });

  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    if (Clock::now() >= turn_deadline) {
      status = iree_make_status(
          IREE_STATUS_DEADLINE_EXCEEDED,
          "timed out after 60s waiting for turn id='%s' to complete",
          spec.id.c_str());
      break;
    }
    bool progress = false;
    status = iree_status_join(status, loom_runtime_device_group_advance(group));
    if (!iree_status_is_ok(status)) break;
    if (auto* claim = loom_serve_http_server_take_request(server)) {
      text_iface.http.accept(text_iface.http.self, claim, 0);
      progress = true;
    }
    if (text_service) {
      bool p = false;
      status =
          text_iface.runtime.vtable->advance(text_iface.runtime.self, 0, &p);
      progress |= p;
    }
    if (iree_status_is_ok(status) && speech_service) {
      bool p = false;
      status = speech_iface.runtime.vtable->advance(speech_iface.runtime.self,
                                                    0, &p);
      progress |= p;
    }
    if (bridge->speech_stream) {
      while (const auto* block =
                 loom_serve_speech_stream_peek(bridge->speech_stream)) {
        if (block->samples.data_length > 0) {
          if (!got_first_audio) {
            first_audio_time = Clock::now();
            got_first_audio = true;
          }
          const size_t n = block->samples.data_length / sizeof(float);
          const auto* src = reinterpret_cast<const float*>(block->samples.data);
          audio_samples.insert(audio_samples.end(), src, src + n);
        }
        loom_serve_speech_stream_consume(bridge->speech_stream);
        progress = true;
      }
      if (loom_serve_speech_stream_is_complete(bridge->speech_stream)) {
        if (speech_done_time == Clock::time_point{}) {
          speech_done_time = Clock::now();
        }
        if (http_done.load()) break;
      } else {
        iree_status_t st =
            loom_serve_speech_stream_status(bridge->speech_stream);
        if (!iree_status_is_ok(st)) {
          status = st;
          break;
        }
      }
    } else if (http_done.load()) {
      if (!bridge->capture_called) {
        status = iree_make_status(
            IREE_STATUS_INTERNAL,
            "thinker /v1/sequences finished without invoking capture_sink: %s",
            http_response.c_str());
      } else if (!iree_status_is_ok(bridge->open_status)) {
        status = bridge->open_status;
        bridge->open_status = iree_ok_status();
      } else {
        status = iree_make_status(
            IREE_STATUS_INTERNAL,
            "thinker /v1/sequences finished with NULL speech_stream: %s",
            http_response.c_str());
      }
      break;
    }
    if (!progress) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  http_thread.join();
  status = iree_status_join(status, http_status);
  if (iree_status_is_ok(status) &&
      http_response.find("HTTP/1.1 200 ") == std::string::npos) {
    status = iree_make_status(IREE_STATUS_INTERNAL,
                              "thinker /v1/sequences returned non-200: %s",
                              http_response.c_str());
  }
  if (!iree_status_is_ok(bridge->open_status)) {
    status = iree_status_join(status, bridge->open_status);
    bridge->open_status = iree_ok_status();
  }

  // Always close this turn's speech stream before returning so the next turn
  // starts with a clean slot.
  if (bridge->speech_stream) {
    loom_serve_speech_stream_close(bridge->speech_stream);
    bridge->speech_stream = nullptr;
  }

  if (!iree_status_is_ok(status)) {
    return status;
  }

  double rms = 0.0, peak = 0.0, dc = 0.0, clip_pct = 0.0;
  if (!spec.out_wav.empty()) {
    IREE_RETURN_IF_ERROR(WriteWavPcm16(spec.out_wav, audio_samples, sample_rate,
                                       channels, &rms, &peak, &dc, &clip_pct));
  } else {
    ComputeAudioStats(audio_samples, &rms, &peak, &dc, &clip_pct);
  }

  out_metrics->thinker_encode_ms =
      MsSince(bridge->encode_start, bridge->capture_time);
  out_metrics->capture_bytes = bridge->capture_bytes;
  out_metrics->capture_tokens = bridge->capture_tokens;
  out_metrics->capture_span_count = bridge->capture_span_count;
  out_metrics->tap2_attached = bridge->tap2_attached;
  out_metrics->speech_ttfb_ms =
      got_first_audio ? MsSince(bridge->capture_time, first_audio_time) : 0.0;
  out_metrics->speech_total_ms =
      MsSince(bridge->capture_time, speech_done_time);
  out_metrics->audio_s =
      sample_rate > 0
          ? static_cast<double>(audio_samples.size()) /
                static_cast<double>(sample_rate * channels)
          : 0.0;
  out_metrics->rtf = out_metrics->audio_s > 0.0
                         ? (out_metrics->speech_total_ms / 1000.0) /
                               out_metrics->audio_s
                         : 0.0;
  out_metrics->rms = rms;
  out_metrics->peak = peak;
  out_metrics->dc = dc;
  out_metrics->clip_pct = clip_pct;
  out_metrics->sample_count = audio_samples.size();
  return iree_ok_status();
}

struct MetricStats {
  double median = 0.0;
  double p95 = 0.0;
  double min = 0.0;
  double max = 0.0;
};

double PercentileSorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted[0];
  const double idx = p * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = std::min(lo + 1, sorted.size() - 1);
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

MetricStats ComputeMetricStats(std::vector<double> values) {
  MetricStats stats;
  if (values.empty()) return stats;
  std::sort(values.begin(), values.end());
  stats.min = values.front();
  stats.max = values.back();
  stats.median = PercentileSorted(values, 0.50);
  stats.p95 = PercentileSorted(values, 0.95);
  return stats;
}

void WriteAggregateField(std::ostringstream* json, const char* name,
                         const MetricStats& stats, bool trailing_comma) {
  json->precision(3);
  *json << "    \"" << name << "\": {\"median\": " << stats.median
        << ", \"p95\": " << stats.p95 << ", \"min\": " << stats.min
        << ", \"max\": " << stats.max << "}"
        << (trailing_comma ? "," : "") << "\n";
}

std::string FormatSingleJson(const TurnMetrics& m,
                             bool capture_released_clean) {
  std::ostringstream json;
  json.setf(std::ios::fixed);
  json.precision(3);
  json << "{\n"
       << "  \"thinker_encode_ms\": " << m.thinker_encode_ms << ",\n"
       << "  \"capture_bytes\": " << m.capture_bytes << ",\n"
       << "  \"capture_tokens\": " << m.capture_tokens << ",\n"
       << "  \"capture_span_count\": " << m.capture_span_count << ",\n"
       << "  \"tap2_attached\": " << (m.tap2_attached ? "true" : "false")
       << ",\n"
       << "  \"speech_ttfb_ms\": " << m.speech_ttfb_ms << ",\n"
       << "  \"speech_total_ms\": " << m.speech_total_ms << ",\n"
       << "  \"audio_s\": " << m.audio_s << ",\n"
       << "  \"rtf\": " << m.rtf << ",\n";
  json.precision(6);
  json << "  \"rms\": " << m.rms << ",\n"
       << "  \"peak\": " << m.peak << ",\n"
       << "  \"dc\": " << m.dc << ",\n"
       << "  \"clip_pct\": " << m.clip_pct << ",\n"
       << "  \"capture_released_clean\": "
       << (capture_released_clean ? "true" : "false") << ",\n"
       << "  \"sample_rate\": " << m.sample_rate << ",\n"
       << "  \"channels\": " << m.channels << ",\n"
       << "  \"sample_count\": " << m.sample_count << ",\n"
       << "  \"voice\": \"" << JsonEscape(m.voice) << "\",\n"
       << "  \"text\": \"" << JsonEscape(m.text) << "\",\n"
       << "  \"thinker_prompt\": \"" << JsonEscape(m.thinker_prompt) << "\"\n"
       << "}\n";
  return json.str();
}

std::string FormatBatchJson(const std::vector<TurnMetrics>& cases,
                            bool capture_released_clean, uint32_t sample_rate,
                            uint16_t channels) {
  std::vector<double> encode_ms, ttfb_ms, total_ms, rtf_vals, audio_s_vals;
  for (const auto& m : cases) {
    if (m.warmup) continue;
    encode_ms.push_back(m.thinker_encode_ms);
    ttfb_ms.push_back(m.speech_ttfb_ms);
    total_ms.push_back(m.speech_total_ms);
    rtf_vals.push_back(m.rtf);
    audio_s_vals.push_back(m.audio_s);
  }

  std::ostringstream json;
  json.setf(std::ios::fixed);
  json << "{\n"
       << "  \"capture_released_clean\": "
       << (capture_released_clean ? "true" : "false") << ",\n"
       << "  \"sample_rate\": " << sample_rate << ",\n"
       << "  \"channels\": " << channels << ",\n"
       << "  \"total_cases\": " << cases.size() << ",\n"
       << "  \"measured_cases\": " << encode_ms.size() << ",\n"
       << "  \"cases\": [\n";
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& m = cases[i];
    json.precision(3);
    json << "    {\n"
         << "      \"id\": \"" << JsonEscape(m.id) << "\",\n"
         << "      \"warmup\": " << (m.warmup ? "true" : "false") << ",\n"
         << "      \"thinker_encode_ms\": " << m.thinker_encode_ms << ",\n"
         << "      \"capture_bytes\": " << m.capture_bytes << ",\n"
         << "      \"capture_tokens\": " << m.capture_tokens << ",\n"
         << "      \"capture_span_count\": " << m.capture_span_count << ",\n"
         << "      \"tap2_attached\": " << (m.tap2_attached ? "true" : "false")
         << ",\n"
         << "      \"speech_ttfb_ms\": " << m.speech_ttfb_ms << ",\n"
         << "      \"speech_total_ms\": " << m.speech_total_ms << ",\n"
         << "      \"audio_s\": " << m.audio_s << ",\n"
         << "      \"rtf\": " << m.rtf << ",\n";
    json.precision(6);
    json << "      \"rms\": " << m.rms << ",\n"
         << "      \"peak\": " << m.peak << ",\n"
         << "      \"dc\": " << m.dc << ",\n"
         << "      \"clip_pct\": " << m.clip_pct << ",\n"
         << "      \"sample_count\": " << m.sample_count << ",\n"
         << "      \"voice\": \"" << JsonEscape(m.voice) << "\",\n"
         << "      \"text\": \"" << JsonEscape(m.text) << "\"\n"
         << "    }" << (i + 1 < cases.size() ? "," : "") << "\n";
  }
  json << "  ],\n"
       << "  \"aggregate\": {\n";
  WriteAggregateField(&json, "thinker_encode_ms",
                      ComputeMetricStats(std::move(encode_ms)), true);
  WriteAggregateField(&json, "speech_ttfb_ms",
                      ComputeMetricStats(std::move(ttfb_ms)), true);
  WriteAggregateField(&json, "speech_total_ms",
                      ComputeMetricStats(std::move(total_ms)), true);
  WriteAggregateField(&json, "rtf", ComputeMetricStats(std::move(rtf_vals)),
                      true);
  WriteAggregateField(&json, "audio_s",
                      ComputeMetricStats(std::move(audio_s_vals)), false);
  json << "  }\n"
       << "}\n";
  return json.str();
}

iree_status_t Run(int* out_exit_code) {
  *out_exit_code = 1;
  const bool batch_mode = FLAG_batch_jsonl[0] != '\0';
  if (!FLAG_thinker_model[0] || !FLAG_speech_model[0] || !FLAG_out_json[0] ||
      (!batch_mode && !FLAG_out_wav[0])) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        batch_mode
            ? "required flags with --batch_jsonl: --thinker_model, "
              "--speech_model, --out_json"
            : "required flags: --thinker_model, --speech_model, --out_wav, "
              "--out_json");
  }
  if (FLAG_workers <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--workers must be positive");
  }

  std::vector<TurnSpec> turn_specs;
  if (batch_mode) {
    IREE_RETURN_IF_ERROR(
        LoadBatchJsonl(FLAG_batch_jsonl, FLAG_voice, &turn_specs));
    fprintf(stderr, "[tap_bridge] loaded %zu batch cases from %s\n",
            turn_specs.size(), FLAG_batch_jsonl);
  } else {
    TurnSpec single;
    single.thinker_prompt = FLAG_thinker_prompt;
    single.text = FLAG_text;
    single.voice = FLAG_voice;
    single.out_wav = FLAG_out_wav;
    turn_specs.push_back(std::move(single));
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

  iree_status_t status = loom_runtime_host_create(
      static_cast<iree_host_size_t>(FLAG_workers), nullptr, &compiler_options,
      allocator, &host);

  const iree_string_view_t device_uri = iree_make_cstring_view(FLAG_device);
  iree_string_view_t scheme = device_uri;
  const iree_host_size_t colon_slash =
      iree_string_view_find_first_of(device_uri, IREE_SV(":?"), 0);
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
    const loom_serve_text_configuration_t* text_cfg = &thinker_cfg.text;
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
    const loom_serve_text_configuration_t* text_cfg = &thinker_cfg.text;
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

  const iree_tokenizer_t* tokenizer = nullptr;
  uint32_t sample_rate = 24000;
  uint16_t channels = 1;
  if (iree_status_is_ok(status)) {
    const auto gen = loom_serve_speech_model_generator(speech_model);
    tokenizer = gen.tokenizer;
    sample_rate = gen.format.sample_rate;
    channels = static_cast<uint16_t>(gen.format.channels);
    if (!tokenizer) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "speech model does not expose a tokenizer");
    }
  }

  // Open loopback HTTP listener once to feed /v1/sequences through the real
  // text service pipeline.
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
  if (iree_status_is_ok(status)) {
    loom_serve_http_server_set_observer(
        server, {.wake = NoopWake, .user_data = nullptr});
  }

  std::vector<TurnMetrics> case_metrics;
  case_metrics.reserve(turn_specs.size());
  bool all_tap2_attached = !turn_specs.empty();
  for (const auto& spec : turn_specs) {
    if (!iree_status_is_ok(status)) break;
    TurnMetrics metrics;
    status = RunOneTurn(spec, group, server, listener, text_service, text_iface,
                        speech_service, speech_iface, tokenizer,
                        thinker_cfg.name, &bridge, sample_rate, channels,
                        allocator, &metrics);
    if (iree_status_is_ok(status)) {
      all_tap2_attached = all_tap2_attached && metrics.tap2_attached;
      case_metrics.push_back(std::move(metrics));
    }
  }

  iree_status_free(bridge.open_status);
  bridge.open_status = iree_ok_status();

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
      iree_status_is_ok(status) && all_tap2_attached;
  if (group) {
    status = iree_status_join(status, loom_runtime_device_group_free(group));
  }
  loom_runtime_host_release(host);

  if (iree_status_is_ok(status)) {
    const std::string json_str =
        batch_mode
            ? FormatBatchJson(case_metrics, capture_released_clean, sample_rate,
                              channels)
            : FormatSingleJson(case_metrics.front(), capture_released_clean);
    std::ofstream jf(FLAG_out_json);
    if (!jf.good()) {
      status = iree_make_status(IREE_STATUS_DATA_LOSS,
                              "failed to open output JSON '%s'", FLAG_out_json);
    } else {
      jf << json_str;
      jf.close();
      fprintf(stderr, "%s", json_str.c_str());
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
