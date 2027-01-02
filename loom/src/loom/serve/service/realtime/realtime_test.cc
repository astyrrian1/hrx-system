// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/realtime/service.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "loom/serve/service/realtime/runtime.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/serve/transport/http/server.h"

namespace {

int ConnectLoopback(uint16_t port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

void SendAll(int fd, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, 0);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

std::string RecvBytes(int fd, size_t len) {
  std::string out(len, '\0');
  size_t off = 0;
  while (off < len) {
    ssize_t n = recv(fd, out.data() + off, len - off, 0);
    EXPECT_GT(n, 0);
    if (n <= 0) break;
    off += static_cast<size_t>(n);
  }
  return out;
}

void SendMaskedFrame(int fd, uint8_t opcode, const void* payload, size_t len) {
  std::vector<uint8_t> frame;
  frame.push_back(static_cast<uint8_t>(0x80u | opcode));
  if (len <= 125) {
    frame.push_back(static_cast<uint8_t>(0x80u | len));
  } else if (len <= 65535) {
    frame.push_back(0x80u | 126u);
    frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    frame.push_back(static_cast<uint8_t>(len & 0xFFu));
  } else {
    frame.push_back(0x80u | 127u);
    for (int shift = 56; shift >= 0; shift -= 8) {
      frame.push_back(static_cast<uint8_t>((len >> shift) & 0xFFu));
    }
  }
  const uint8_t mask[4] = {0x12, 0x34, 0x56, 0x78};
  frame.insert(frame.end(), mask, mask + 4);
  const uint8_t* p = static_cast<const uint8_t*>(payload);
  for (size_t i = 0; i < len; ++i) {
    frame.push_back(static_cast<uint8_t>(p[i] ^ mask[i & 3u]));
  }
  SendAll(fd, frame.data(), frame.size());
}

std::pair<uint8_t, std::string> RecvServerFrame(int fd) {
  std::string hdr = RecvBytes(fd, 2);
  uint8_t opcode = static_cast<uint8_t>(hdr[0]) & 0x0Fu;
  size_t len = static_cast<uint8_t>(hdr[1]) & 0x7Fu;
  if (len == 126) {
    std::string ext = RecvBytes(fd, 2);
    len = (static_cast<uint8_t>(ext[0]) << 8) | static_cast<uint8_t>(ext[1]);
  }
  std::string payload = RecvBytes(fd, len);
  return {opcode, payload};
}

struct TestHarness {
  iree_async_proactor_pool_t* pool = nullptr;
  loom_serve_http_server_t* server = nullptr;
  loom_serve_http_listener_t* listener = nullptr;
  uint16_t port = 0;

  void Init(uint32_t connections = 4) {
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool));
    loom_serve_http_server_options_t sopts =
        loom_serve_http_server_options_default();
    sopts.connection_capacity = connections;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool, &sopts, iree_allocator_system(), &server));
    loom_serve_http_listener_options_t lopts =
        loom_serve_http_listener_options_default();
    lopts.address = IREE_SV("127.0.0.1:0");
    lopts.send.max_send_operations = 64;
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server, &lopts, iree_allocator_system(), &listener));
    const auto* laddr = loom_serve_http_listener_address(listener);
    port = ntohs(
        reinterpret_cast<const sockaddr_in*>(laddr->storage)->sin_port);
  }

  std::string Upgrade(int fd, loom_serve_service_t& iface,
                      loom_runtime_service_flags_t flags = 0) {
    static constexpr char kReq[] =
        "GET /v1/realtime HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Protocol: loom.realtime.v1\r\n\r\n";
    SendAll(fd, kReq, sizeof(kReq) - 1);
    loom_serve_http_claim_t* claim = nullptr;
    for (int i = 0; i < 200 && !claim; ++i) {
      claim = loom_serve_http_server_take_request(server);
      if (!claim) usleep(1000);
    }
    EXPECT_NE(claim, nullptr);
    if (claim) {
      iface.http.accept(iface.http.self, claim, flags);
    }
    std::string resp;
    while (resp.find("\r\n\r\n") == std::string::npos) {
      char buf[512];
      ssize_t n = recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      resp.append(buf, static_cast<size_t>(n));
    }
    return resp;
  }

  void Pump(loom_serve_service_t& iface,
            loom_runtime_service_flags_t flags = 0) {
    for (int i = 0; i < 100; ++i) {
      bool progress = false;
      IREE_ASSERT_OK(
          iface.runtime.vtable->advance(iface.runtime.self, flags, &progress));
      if (progress) {
        usleep(1000);
        return;
      }
      usleep(1000);
    }
  }

  ~TestHarness() {
    // Release listener before server (listener borrows server).
    if (listener) {
      IREE_EXPECT_OK(loom_serve_http_listener_free(listener));
    }
    loom_serve_http_server_free(server);
    iree_async_proactor_pool_release(pool);
  }
};

std::vector<uint8_t> MakeSafetensors(const std::string& header_json,
                                     size_t data_bytes) {
  std::vector<uint8_t> buf(8 + header_json.size() + data_bytes, 0);
  uint64_t hlen = header_json.size();
  memcpy(buf.data(), &hlen, sizeof(hlen));
  memcpy(buf.data() + 8, header_json.data(), header_json.size());
  return buf;
}

TEST(RealtimeServiceTest, DuplexHandshakeAudioBargeInAndOrderlyClose) {
  TestHarness h;
  h.Init(2);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("duplex-stub");
  ropts.pad_token_id = 0;  // Explicit 0 must be preserved (not treated as unset).
  ropts.eop_token_id = 2;
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);
  EXPECT_EQ(iface.telemetry.latency, nullptr);

  int fd = ConnectLoopback(h.port);
  ASSERT_GE(fd, 0);
  std::string resp = h.Upgrade(fd, iface);
  EXPECT_NE(resp.find("101 Switching Protocols"), std::string::npos);

  // Pre-start binary, barge_in, and end are rejected without closing socket.
  std::vector<float> pcm(3200, 0.2f);
  SendMaskedFrame(fd, 2, pcm.data(), pcm.size() * sizeof(float));
  h.Pump(iface);
  auto [pre_op1, pre_p1] = RecvServerFrame(fd);
  EXPECT_EQ(pre_op1, 1);
  EXPECT_NE(pre_p1.find("\"session_not_started\""), std::string::npos);

  const char* bi_msg = "{\"type\":\"session.barge_in\"}";
  SendMaskedFrame(fd, 1, bi_msg, strlen(bi_msg));
  h.Pump(iface);
  auto [pre_op2, pre_p2] = RecvServerFrame(fd);
  EXPECT_EQ(pre_op2, 1);
  EXPECT_NE(pre_p2.find("\"session_not_started\""), std::string::npos);

  const char* end_msg = "{\"type\":\"session.end\"}";
  SendMaskedFrame(fd, 1, end_msg, strlen(end_msg));
  h.Pump(iface);
  auto [pre_op3, pre_p3] = RecvServerFrame(fd);
  EXPECT_EQ(pre_op3, 1);
  EXPECT_NE(pre_p3.find("\"session_not_started\""), std::string::npos);

  // Now start session.
  const char* start_msg = "{\"type\":\"session.start\"}";
  SendMaskedFrame(fd, 1, start_msg, strlen(start_msg));
  h.Pump(iface);
  auto [op1, p1] = RecvServerFrame(fd);
  EXPECT_EQ(op1, 1);
  EXPECT_NE(p1.find("\"session.ready\""), std::string::npos);
  EXPECT_NE(p1.find("\"loopback-stub\""), std::string::npos);

  // Non-finite PCM frame is rejected cleanly.
  std::vector<float> nan_pcm(3200, 0.0f);
  nan_pcm[17] = std::numeric_limits<float>::quiet_NaN();
  SendMaskedFrame(fd, 2, nan_pcm.data(), nan_pcm.size() * sizeof(float));
  h.Pump(iface);
  auto [nan_op, nan_p] = RecvServerFrame(fd);
  EXPECT_EQ(nan_op, 1);
  EXPECT_NE(nan_p.find("\"invalid_pcm\""), std::string::npos);

  // Valid audio frame returns binary + frame.meta with both in_rms and out_rms.
  SendMaskedFrame(fd, 2, pcm.data(), pcm.size() * sizeof(float));
  h.Pump(iface);
  auto [op2, p2] = RecvServerFrame(fd);
  EXPECT_EQ(op2, 2);
  EXPECT_EQ(p2.size(), 12800u);
  auto [op3, p3] = RecvServerFrame(fd);
  EXPECT_EQ(op3, 1);
  EXPECT_NE(p3.find("\"frame.meta\""), std::string::npos);
  EXPECT_NE(p3.find("\"in_rms\":0.200000"), std::string::npos);
  EXPECT_NE(p3.find("\"out_rms\":0.050000"), std::string::npos);
  EXPECT_NE(p3.find("\"pad\":false"), std::string::npos);

  // Barge-in yields PAD=0 (explicitly configured) and zero output.
  SendMaskedFrame(fd, 1, bi_msg, strlen(bi_msg));
  h.Pump(iface);
  auto [op4, p4] = RecvServerFrame(fd);
  EXPECT_EQ(op4, 1);
  EXPECT_NE(p4.find("\"turn.interrupted\""), std::string::npos);

  SendMaskedFrame(fd, 2, pcm.data(), pcm.size() * sizeof(float));
  h.Pump(iface);
  auto [op5, p5] = RecvServerFrame(fd);
  EXPECT_EQ(op5, 2);
  EXPECT_EQ(p5.size(), 12800u);
  auto [op6, p6] = RecvServerFrame(fd);
  EXPECT_EQ(op6, 1);
  EXPECT_NE(p6.find("\"pad\":true"), std::string::npos);
  EXPECT_NE(p6.find("\"token_id\":0"), std::string::npos);

  // Orderly session.end -> Close(1000) -> peer echo -> finish().
  SendMaskedFrame(fd, 1, end_msg, strlen(end_msg));
  h.Pump(iface);
  auto [op7, p7] = RecvServerFrame(fd);
  EXPECT_EQ(op7, 1);
  EXPECT_NE(p7.find("\"session.ended\""), std::string::npos);
  auto [op8, p8] = RecvServerFrame(fd);
  EXPECT_EQ(op8, 8);
  SendMaskedFrame(fd, 8, p8.data(), p8.size());
  h.Pump(iface);

  EXPECT_FALSE(iface.runtime.vtable->has_requests(iface.runtime.self));
  EXPECT_EQ(iface.telemetry.counters->requests, 1u);
  EXPECT_EQ(iface.telemetry.counters->completed, 1u);
  EXPECT_EQ(iface.telemetry.counters->batches, 2u);

  close(fd);
  loom_serve_realtime_service_free(rt);
}

TEST(RealtimeServiceTest, MalformedControlAndPromptBoundaries) {
  TestHarness h;
  h.Init(2);

  struct CaptureState {
    size_t last_prompt_count = 0;
  } cap;
  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("duplex-validate");
  ropts.backend.self = &cap;
  ropts.backend.reset_session =
      +[](void* ud, const int32_t*, iree_host_size_t n) -> iree_status_t {
        static_cast<CaptureState*>(ud)->last_prompt_count = n;
        return iree_ok_status();
      };
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);

  int fd = ConnectLoopback(h.port);
  ASSERT_GE(fd, 0);
  EXPECT_NE(h.Upgrade(fd, iface).find("101"), std::string::npos);

  // Non-string "type" rejected.
  const char* num_type = "{\"type\":123}";
  SendMaskedFrame(fd, 1, num_type, strlen(num_type));
  h.Pump(iface);
  auto [o1, p1] = RecvServerFrame(fd);
  EXPECT_EQ(o1, 1);
  EXPECT_NE(p1.find("\"invalid_request\""), std::string::npos);

  // String "null" for prompt_tokens rejected (must be JSON null or array).
  const char* str_null =
      "{\"type\":\"session.start\",\"prompt_tokens\":\"null\"}";
  SendMaskedFrame(fd, 1, str_null, strlen(str_null));
  h.Pump(iface);
  auto [o2, p2] = RecvServerFrame(fd);
  EXPECT_EQ(o2, 1);
  EXPECT_NE(p2.find("\"invalid_request\""), std::string::npos);

  // JSON null for prompt_tokens succeeds with 0 tokens.
  const char* json_null =
      "{\"type\":\"session.start\",\"prompt_tokens\":null}";
  SendMaskedFrame(fd, 1, json_null, strlen(json_null));
  h.Pump(iface);
  auto [o3, p3] = RecvServerFrame(fd);
  EXPECT_EQ(o3, 1);
  EXPECT_NE(p3.find("\"session.ready\""), std::string::npos);
  EXPECT_EQ(cap.last_prompt_count, 0u);

  // Exact boundary 4096 tokens succeeds.
  std::string p4096 = "{\"type\":\"session.start\",\"prompt_tokens\":[";
  for (int i = 0; i < 4096; ++i) {
    if (i) p4096 += ",";
    p4096 += "1";
  }
  p4096 += "]}";
  SendMaskedFrame(fd, 1, p4096.data(), p4096.size());
  h.Pump(iface);
  auto [o4, p4] = RecvServerFrame(fd);
  EXPECT_EQ(o4, 1);
  EXPECT_NE(p4.find("\"session.ready\""), std::string::npos);
  EXPECT_EQ(cap.last_prompt_count, 4096u);

  // 4097 tokens fails with prompt_too_long.
  std::string p4097 = "{\"type\":\"session.start\",\"prompt_tokens\":[";
  for (int i = 0; i < 4097; ++i) {
    if (i) p4097 += ",";
    p4097 += "1";
  }
  p4097 += "]}";
  SendMaskedFrame(fd, 1, p4097.data(), p4097.size());
  h.Pump(iface);
  auto [o5, p5] = RecvServerFrame(fd);
  EXPECT_EQ(o5, 1);
  EXPECT_NE(p5.find("\"prompt_too_long\""), std::string::npos);

  close(fd);
  loom_serve_realtime_service_free(rt);
}

TEST(RealtimeServiceTest, StoppingDeliversClose1001AndFinishesOrderly) {
  TestHarness h;
  h.Init(4);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("duplex-stop");
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);

  int fd1 = ConnectLoopback(h.port);
  ASSERT_GE(fd1, 0);
  EXPECT_NE(h.Upgrade(fd1, iface).find("101"), std::string::npos);
  const char* start_msg = "{\"type\":\"session.start\"}";
  SendMaskedFrame(fd1, 1, start_msg, strlen(start_msg));
  h.Pump(iface);
  (void)RecvServerFrame(fd1);
  EXPECT_TRUE(iface.runtime.vtable->has_requests(iface.runtime.self));

  // New upgrade under STOPPING rejects with 503.
  int fd2 = ConnectLoopback(h.port);
  ASSERT_GE(fd2, 0);
  std::string resp2 =
      h.Upgrade(fd2, iface, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  EXPECT_NE(resp2.find("503"), std::string::npos);
  close(fd2);

  // Advance under STOPPING emits Close(1001) without immediately aborting.
  h.Pump(iface, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  auto [close_op, close_payload] = RecvServerFrame(fd1);
  EXPECT_EQ(close_op, 8);
  ASSERT_GE(close_payload.size(), 2u);
  uint16_t close_code =
      (static_cast<uint16_t>(static_cast<uint8_t>(close_payload[0])) << 8) |
      static_cast<uint8_t>(close_payload[1]);
  EXPECT_EQ(close_code, 1001u);

  // Peer echoes Close -> orderly finish releases the slot.
  SendMaskedFrame(fd1, 8, close_payload.data(), close_payload.size());
  h.Pump(iface, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  EXPECT_FALSE(iface.runtime.vtable->has_requests(iface.runtime.self));
  EXPECT_FALSE(iface.runtime.vtable->is_active(iface.runtime.self));
  EXPECT_EQ(iface.telemetry.counters->rejected, 1u);
  EXPECT_EQ(iface.telemetry.counters->cancelled, 1u);

  close(fd1);
  loom_serve_realtime_service_free(rt);
}

TEST(RealtimeServiceTest, MultiSessionConcurrencyAndCapacity) {
  TestHarness h;
  h.Init(4);

  struct MockState {
    int creates = 0;
    int destroys = 0;
  } ms;
  struct MockSession {
    int id = 0;
  };
  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("duplex-multi");
  ropts.max_sessions = 2;
  ropts.backend.self = &ms;
  ropts.backend.create_session = +[](void* ud, void** out_s) -> iree_status_t {
    auto* st = static_cast<MockState*>(ud);
    *out_s = new MockSession{++st->creates};
    return iree_ok_status();
  };
  ropts.backend.destroy_session = +[](void* ud, void* s_ptr) {
    static_cast<MockState*>(ud)->destroys++;
    delete static_cast<MockSession*>(s_ptr);
  };
  ropts.backend.step_session =
      +[](void* s_ptr, const float*, iree_host_size_t n, bool barge_in,
          float* out_pcm,
          loom_serve_realtime_frame_result_t* res) -> iree_status_t {
        auto* s = static_cast<MockSession*>(s_ptr);
        for (size_t i = 0; i < n; ++i) {
          out_pcm[i] = barge_in ? 0.0f : static_cast<float>(s->id) * 0.1f;
        }
        res->token_id = 100 + s->id;
        res->pad = barge_in;
        res->eop = false;
        res->out_rms = static_cast<float>(s->id) * 0.1f;
        return iree_ok_status();
      };

  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);

  int fd1 = ConnectLoopback(h.port);
  int fd2 = ConnectLoopback(h.port);
  int fd3 = ConnectLoopback(h.port);
  ASSERT_GE(fd1, 0);
  ASSERT_GE(fd2, 0);
  ASSERT_GE(fd3, 0);
  EXPECT_NE(h.Upgrade(fd1, iface).find("101"), std::string::npos);
  EXPECT_NE(h.Upgrade(fd2, iface).find("101"), std::string::npos);
  EXPECT_NE(h.Upgrade(fd3, iface).find("503"), std::string::npos);
  close(fd3);
  EXPECT_EQ(ms.creates, 2);

  const char* start_msg = "{\"type\":\"session.start\"}";
  SendMaskedFrame(fd1, 1, start_msg, strlen(start_msg));
  SendMaskedFrame(fd2, 1, start_msg, strlen(start_msg));
  h.Pump(iface);
  h.Pump(iface);
  auto [o1, s1] = RecvServerFrame(fd1);
  auto [o2, s2] = RecvServerFrame(fd2);
  EXPECT_EQ(o1, 1);
  EXPECT_EQ(o2, 1);
  EXPECT_NE(s1.find("\"rt-1\""), std::string::npos);
  EXPECT_NE(s2.find("\"rt-2\""), std::string::npos);

  std::vector<float> pcm(3200, 0.05f);
  SendMaskedFrame(fd1, 2, pcm.data(), pcm.size() * sizeof(float));
  SendMaskedFrame(fd2, 2, pcm.data(), pcm.size() * sizeof(float));
  // Bounded advance(): at most one model step per turn -> 2 pumps serve both.
  h.Pump(iface);
  h.Pump(iface);
  auto [b1, bp1] = RecvServerFrame(fd1);
  auto [m1, mp1] = RecvServerFrame(fd1);
  auto [b2, bp2] = RecvServerFrame(fd2);
  auto [m2, mp2] = RecvServerFrame(fd2);
  EXPECT_EQ(b1, 2);
  EXPECT_EQ(b2, 2);
  EXPECT_EQ(m1, 1);
  EXPECT_EQ(m2, 1);
  EXPECT_NE(mp1.find("\"token_id\":101"), std::string::npos);
  EXPECT_NE(mp2.find("\"token_id\":102"), std::string::npos);

  // Abrupt drop of fd1 does not disturb fd2.
  close(fd1);
  SendMaskedFrame(fd2, 2, pcm.data(), pcm.size() * sizeof(float));
  h.Pump(iface);
  h.Pump(iface);
  auto [b2b, bp2b] = RecvServerFrame(fd2);
  auto [m2b, mp2b] = RecvServerFrame(fd2);
  EXPECT_EQ(b2b, 2);
  EXPECT_EQ(m2b, 1);
  EXPECT_NE(mp2b.find("\"frame_index\":1"), std::string::npos);

  close(fd2);
  loom_serve_realtime_service_free(rt);
  EXPECT_EQ(ms.destroys, 2);
}

TEST(RealtimeServiceTest, ConfigValidationLoopbackOptInAndSafetensorsChecks) {
  loom_serve_realtime_resolved_config_t cfg;
  loom_runtime_sources_t sources = {};
  sources.base_directory = IREE_SV("/models/duplex");

  // Incomplete compiled config fails cleanly (no silent loopback fallback).
  iree_status_t st = loom_serve_realtime_runtime_resolve_config(
      &sources, IREE_SV("{}"), &cfg);
  EXPECT_FALSE(iree_status_is_ok(st));
  iree_status_ignore(st);

  // Explicit loopback:true succeeds.
  IREE_ASSERT_OK(loom_serve_realtime_runtime_resolve_config(
      &sources, IREE_SV("{\"loopback\":true,\"max_sessions\":2}"), &cfg));
  EXPECT_TRUE(cfg.loopback);
  EXPECT_EQ(cfg.max_sessions, 2u);

  // Full explicit compiled config succeeds and is value-copy safe.
  const char* full_opts = R"json({
    "commands": "program/commands.loom",
    "pack": "program/pack.loom",
    "weights": "program/weights.loom",
    "safetensors": "model.safetensors",
    "tokenizer": "tokenizer.json",
    "encode_symbol": "enc_stage",
    "lm_symbol": "lm_stage",
    "flow_symbol": "flow_stage",
    "decode_symbol": "dec_stage",
    "embed_tensor": "embed.weight",
    "sample_rate": 16000,
    "frame_samples": 1600,
    "max_sessions": 2,
    "vocab_size": 1000,
    "hidden_size": 128,
    "latent_size": 32,
    "pad_token_id": 0,
    "eop_token_id": 1,
    "gdn_state_bytes": 1024,
    "gdn_conv_bytes": 1024,
    "kv_cache_bytes": 1024,
    "enc_state_bytes": 512,
    "dec_state_bytes": 512,
    "flow_conditioning": [0.0, 1.0, 2.0, 1.5]
  })json";
  IREE_ASSERT_OK(loom_serve_realtime_runtime_resolve_config(
      &sources, iree_make_cstring_view(full_opts), &cfg));
  // Copy by value and derive views from the copy (no dangling self-pointers).
  loom_serve_realtime_resolved_config_t copy = cfg;
  memset(&cfg, 0xCC, sizeof(cfg));
  loom_serve_realtime_runtime_paths_t paths;
  loom_serve_realtime_runtime_spec_t spec;
  loom_serve_realtime_resolved_config_views(&copy, &paths, &spec);
  EXPECT_EQ(std::string(paths.commands.data, paths.commands.size),
            "/models/duplex/program/commands.loom");
  EXPECT_EQ(std::string(spec.flow_symbol.data, spec.flow_symbol.size),
            "flow_stage");
  EXPECT_EQ(spec.pad_token_id, 0);
  EXPECT_FLOAT_EQ(spec.flow_conditioning[3], 1.5f);

  // Safetensors validation: valid BF16 [4, 8] succeeds (64 bytes).
  auto good = MakeSafetensors(
      "{\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]}}",
      64);
  const uint8_t* table = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_safetensors_find_bf16_table(
      iree_make_const_byte_span(good.data(), good.size()),
      IREE_SV("embed.weight"), 4, 8, &table));
  EXPECT_NE(table, nullptr);

  // Wrong dtype (F32) fails.
  auto bad_dtype = MakeSafetensors(
      "{\"embed.weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,64]}}",
      64);
  st = loom_serve_realtime_safetensors_find_bf16_table(
      iree_make_const_byte_span(bad_dtype.data(), bad_dtype.size()),
      IREE_SV("embed.weight"), 4, 8, &table);
  EXPECT_FALSE(iree_status_is_ok(st));
  iree_status_ignore(st);

  // Wrong shape fails.
  auto bad_shape = MakeSafetensors(
      "{\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[8,4],\"data_offsets\":[0,64]}}",
      64);
  st = loom_serve_realtime_safetensors_find_bf16_table(
      iree_make_const_byte_span(bad_shape.data(), bad_shape.size()),
      IREE_SV("embed.weight"), 4, 8, &table);
  EXPECT_FALSE(iree_status_is_ok(st));
  iree_status_ignore(st);

  // Out-of-bounds data_offsets fails.
  auto bad_oob = MakeSafetensors(
      "{\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,128]}}",
      64);
  st = loom_serve_realtime_safetensors_find_bf16_table(
      iree_make_const_byte_span(bad_oob.data(), bad_oob.size()),
      IREE_SV("embed.weight"), 4, 8, &table);
  EXPECT_FALSE(iree_status_is_ok(st));
  iree_status_ignore(st);
}

TEST(RealtimeServiceTest, TightSendCreditPreservesBinaryAndMetaOrdering) {
  iree_async_proactor_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_create(
      1, nullptr, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &pool));
  loom_serve_http_server_options_t sopts =
      loom_serve_http_server_options_default();
  sopts.connection_capacity = 2;
  loom_serve_http_server_t* server = nullptr;
  IREE_ASSERT_OK(loom_serve_http_server_allocate(
      pool, &sopts, iree_allocator_system(), &server));
  loom_serve_http_listener_options_t lopts =
      loom_serve_http_listener_options_default();
  lopts.address = IREE_SV("127.0.0.1:0");
  // Exactly 1 in-flight send op forces the 2nd frame (frame.meta) onto the
  // per-slot deferred queue and exercises flush_pending().
  lopts.send.max_send_operations = 1;
  loom_serve_http_listener_t* listener = nullptr;
  IREE_ASSERT_OK(loom_serve_http_listener_allocate(
      server, &lopts, iree_allocator_system(), &listener));
  const auto* laddr = loom_serve_http_listener_address(listener);
  uint16_t port =
      ntohs(reinterpret_cast<const sockaddr_in*>(laddr->storage)->sin_port);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("duplex-bp");
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);

  int fd = ConnectLoopback(port);
  ASSERT_GE(fd, 0);
  static constexpr char kReq[] =
      "GET /v1/realtime HTTP/1.1\r\n"
      "Host: localhost\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n"
      "Sec-WebSocket-Protocol: loom.realtime.v1\r\n\r\n";
  SendAll(fd, kReq, sizeof(kReq) - 1);
  loom_serve_http_claim_t* claim = nullptr;
  for (int i = 0; i < 200 && !claim; ++i) {
    claim = loom_serve_http_server_take_request(server);
    if (!claim) usleep(1000);
  }
  ASSERT_NE(claim, nullptr);
  iface.http.accept(iface.http.self, claim, 0);
  std::string resp;
  while (resp.find("\r\n\r\n") == std::string::npos) {
    char buf[256];
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    ASSERT_GT(n, 0);
    resp.append(buf, static_cast<size_t>(n));
  }
  EXPECT_NE(resp.find("101"), std::string::npos);

  auto pump_many = [&]() {
    for (int i = 0; i < 50; ++i) {
      bool progress = false;
      IREE_ASSERT_OK(
          iface.runtime.vtable->advance(iface.runtime.self, 0, &progress));
      usleep(1000);
    }
  };

  // Verify PING -> PONG works alongside tight send credit.
  SendMaskedFrame(fd, 9, "hi", 2);
  pump_many();
  auto [pong_op, pong_p] = RecvServerFrame(fd);
  EXPECT_EQ(pong_op, 10);
  EXPECT_EQ(pong_p, "hi");

  const char* start_msg = "{\"type\":\"session.start\"}";
  SendMaskedFrame(fd, 1, start_msg, strlen(start_msg));
  pump_many();
  auto [r_op, r_p] = RecvServerFrame(fd);
  EXPECT_EQ(r_op, 1);
  EXPECT_NE(r_p.find("\"session.ready\""), std::string::npos);

  std::vector<float> pcm(3200, 0.1f);
  SendMaskedFrame(fd, 2, pcm.data(), pcm.size() * sizeof(float));
  pump_many();
  auto [b_op, b_p] = RecvServerFrame(fd);
  EXPECT_EQ(b_op, 2);
  EXPECT_EQ(b_p.size(), 12800u);
  pump_many();
  auto [m_op, m_p] = RecvServerFrame(fd);
  EXPECT_EQ(m_op, 1);
  EXPECT_NE(m_p.find("\"frame.meta\""), std::string::npos);

  close(fd);
  loom_serve_realtime_service_free(rt);
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  iree_async_proactor_pool_release(pool);
}

TEST(RealtimeServiceTest,
     PipelinedBargeInOrdersAckBeforeSilenceFrameUnderBackpressure) {
  iree_async_proactor_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_create(
      1, nullptr, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &pool));
  loom_serve_http_server_options_t sopts =
      loom_serve_http_server_options_default();
  sopts.connection_capacity = 2;
  loom_serve_http_server_t* server = nullptr;
  IREE_ASSERT_OK(loom_serve_http_server_allocate(
      pool, &sopts, iree_allocator_system(), &server));
  loom_serve_http_listener_options_t lopts =
      loom_serve_http_listener_options_default();
  lopts.address = IREE_SV("127.0.0.1:0");
  // Force deferred flushing between consecutive frames to catch any ordering
  // inversion between frame.meta, turn.interrupted, and the next binary frame.
  lopts.send.max_send_operations = 1;
  loom_serve_http_listener_t* listener = nullptr;
  IREE_ASSERT_OK(loom_serve_http_listener_allocate(
      server, &lopts, iree_allocator_system(), &listener));
  const auto* laddr = loom_serve_http_listener_address(listener);
  uint16_t port =
      ntohs(reinterpret_cast<const sockaddr_in*>(laddr->storage)->sin_port);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("duplex-barge-order");
  ropts.pad_token_id = 0;
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);

  int fd = ConnectLoopback(port);
  ASSERT_GE(fd, 0);
  static constexpr char kReq[] =
      "GET /v1/realtime HTTP/1.1\r\n"
      "Host: localhost\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n"
      "Sec-WebSocket-Protocol: loom.realtime.v1\r\n\r\n";
  SendAll(fd, kReq, sizeof(kReq) - 1);
  loom_serve_http_claim_t* claim = nullptr;
  for (int i = 0; i < 200 && !claim; ++i) {
    claim = loom_serve_http_server_take_request(server);
    if (!claim) usleep(1000);
  }
  ASSERT_NE(claim, nullptr);
  iface.http.accept(iface.http.self, claim, 0);
  std::string resp;
  while (resp.find("\r\n\r\n") == std::string::npos) {
    char buf[256];
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    ASSERT_GT(n, 0);
    resp.append(buf, static_cast<size_t>(n));
  }
  EXPECT_NE(resp.find("101"), std::string::npos);

  auto pump_many = [&]() {
    for (int i = 0; i < 50; ++i) {
      bool progress = false;
      IREE_ASSERT_OK(
          iface.runtime.vtable->advance(iface.runtime.self, 0, &progress));
      usleep(1000);
    }
  };

  const char* start_msg = "{\"type\":\"session.start\"}";
  SendMaskedFrame(fd, 1, start_msg, strlen(start_msg));
  pump_many();
  auto [r_op, r_p] = RecvServerFrame(fd);
  EXPECT_EQ(r_op, 1);
  EXPECT_NE(r_p.find("\"session.ready\""), std::string::npos);

  // Pipeline audio #0 -> session.barge_in -> audio #1 back-to-back.
  std::vector<float> pcm(3200, 0.2f);
  const char* bi_msg = "{\"type\":\"session.barge_in\"}";
  SendMaskedFrame(fd, 2, pcm.data(), pcm.size() * sizeof(float));
  SendMaskedFrame(fd, 1, bi_msg, strlen(bi_msg));
  SendMaskedFrame(fd, 2, pcm.data(), pcm.size() * sizeof(float));

  pump_many();
  auto [b0_op, b0_p] = RecvServerFrame(fd);
  EXPECT_EQ(b0_op, 2);
  EXPECT_EQ(b0_p.size(), 12800u);
  pump_many();
  auto [m0_op, m0_p] = RecvServerFrame(fd);
  EXPECT_EQ(m0_op, 1);
  EXPECT_NE(m0_p.find("\"frame.meta\""), std::string::npos);
  EXPECT_NE(m0_p.find("\"frame_index\":0"), std::string::npos);
  // turn.interrupted text ack MUST precede the subsequent silence binary frame.
  pump_many();
  auto [bi_op, bi_p] = RecvServerFrame(fd);
  EXPECT_EQ(bi_op, 1);
  EXPECT_NE(bi_p.find("\"turn.interrupted\""), std::string::npos);
  pump_many();
  auto [b1_op, b1_p] = RecvServerFrame(fd);
  EXPECT_EQ(b1_op, 2);
  EXPECT_EQ(b1_p.size(), 12800u);
  pump_many();
  auto [m1_op, m1_p] = RecvServerFrame(fd);
  EXPECT_EQ(m1_op, 1);
  EXPECT_NE(m1_p.find("\"frame.meta\""), std::string::npos);
  EXPECT_NE(m1_p.find("\"frame_index\":1"), std::string::npos);
  EXPECT_NE(m1_p.find("\"pad\":true"), std::string::npos);
  EXPECT_NE(m1_p.find("\"out_rms\":0.000000"), std::string::npos);

  close(fd);
  loom_serve_realtime_service_free(rt);
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  iree_async_proactor_pool_release(pool);
}

TEST(RealtimeServiceTest, SnapshotTracksConnectionAndSessionLifecycle) {
  iree_async_proactor_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_create(
      1, nullptr, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &pool));
  loom_serve_http_server_options_t sopts =
      loom_serve_http_server_options_default();
  sopts.connection_capacity = 2;
  loom_serve_http_server_t* server = nullptr;
  IREE_ASSERT_OK(loom_serve_http_server_allocate(
      pool, &sopts, iree_allocator_system(), &server));
  loom_serve_http_listener_options_t lopts =
      loom_serve_http_listener_options_default();
  lopts.address = IREE_SV("127.0.0.1:0");
  loom_serve_http_listener_t* listener = nullptr;
  IREE_ASSERT_OK(loom_serve_http_listener_allocate(
      server, &lopts, iree_allocator_system(), &listener));
  const auto* laddr = loom_serve_http_listener_address(listener);
  uint16_t port =
      ntohs(reinterpret_cast<const sockaddr_in*>(laddr->storage)->sin_port);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("rt-snap");
  ropts.max_sessions = 2;
  ropts.pad_token_id = 0;
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  loom_serve_service_t iface = loom_serve_realtime_service_interface(rt);
  ASSERT_NE(iface.snapshot, nullptr);

  // Idle before connect.
  loom_service_snapshot_t snap = iface.snapshot(iface.runtime.self);
  EXPECT_STREQ(snap.phase, "idle");
  EXPECT_EQ(snap.queued_requests, 0u);
  EXPECT_EQ(snap.active_requests, 0u);

  int fd = ConnectLoopback(port);
  ASSERT_GE(fd, 0);
  static constexpr char kReq[] =
      "GET /v1/realtime HTTP/1.1\r\n"
      "Host: localhost\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n"
      "Sec-WebSocket-Protocol: loom.realtime.v1\r\n\r\n";
  SendAll(fd, kReq, sizeof(kReq) - 1);
  loom_serve_http_claim_t* claim = nullptr;
  for (int i = 0; i < 200 && !claim; ++i) {
    claim = loom_serve_http_server_take_request(server);
    if (!claim) usleep(1000);
  }
  ASSERT_NE(claim, nullptr);
  iface.http.accept(iface.http.self, claim, 0);
  std::string resp;
  while (resp.find("\r\n\r\n") == std::string::npos) {
    char buf[256];
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    ASSERT_GT(n, 0);
    resp.append(buf, static_cast<size_t>(n));
  }
  EXPECT_NE(resp.find("101"), std::string::npos);

  // Connected before session.start.
  snap = iface.snapshot(iface.runtime.self);
  EXPECT_STREQ(snap.phase, "connected");
  EXPECT_EQ(snap.queued_requests, 1u);
  EXPECT_EQ(snap.active_requests, 0u);

  auto pump_many = [&]() {
    for (int i = 0; i < 50; ++i) {
      bool progress = false;
      IREE_ASSERT_OK(
          iface.runtime.vtable->advance(iface.runtime.self, 0, &progress));
      usleep(1000);
    }
  };

  // Active after session.start.
  const char* start_msg = "{\"type\":\"session.start\"}";
  SendMaskedFrame(fd, 1, start_msg, strlen(start_msg));
  pump_many();
  auto [r_op, r_p] = RecvServerFrame(fd);
  EXPECT_EQ(r_op, 1);
  EXPECT_NE(r_p.find("\"session.ready\""), std::string::npos);
  snap = iface.snapshot(iface.runtime.self);
  EXPECT_STREQ(snap.phase, "streaming");
  EXPECT_EQ(snap.queued_requests, 0u);
  EXPECT_EQ(snap.active_requests, 1u);

  // Back to idle after teardown.
  const char* end_msg = "{\"type\":\"session.end\"}";
  SendMaskedFrame(fd, 1, end_msg, strlen(end_msg));
  pump_many();
  close(fd);
  pump_many();
  snap = iface.snapshot(iface.runtime.self);
  EXPECT_STREQ(snap.phase, "idle");
  EXPECT_EQ(snap.queued_requests, 0u);
  EXPECT_EQ(snap.active_requests, 0u);

  loom_serve_realtime_service_free(rt);
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  iree_async_proactor_pool_release(pool);
}

TEST(RealtimeServiceTest, PathConfinementRejectsEmptyBaseAndSymlinkEscape) {
  loom_serve_realtime_resolved_config_t cfg;
  loom_runtime_sources_t empty_sources = {};
  empty_sources.base_directory = iree_string_view_empty();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_realtime_runtime_resolve_config(
          &empty_sources, IREE_SV("{\"commands\":\"commands.loom\"}"), &cfg));

  char root_tmpl[] = "/tmp/loom_rt_root_XXXXXX";
  char outside_tmpl[] = "/tmp/loom_rt_out_XXXXXX";
  ASSERT_NE(mkdtemp(root_tmpl), nullptr);
  ASSERT_NE(mkdtemp(outside_tmpl), nullptr);
  const std::string outside_file = std::string(outside_tmpl) + "/secret.loom";
  FILE* f = fopen(outside_file.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  fclose(f);
  const std::string link_path = std::string(root_tmpl) + "/escape.loom";
  ASSERT_EQ(symlink(outside_file.c_str(), link_path.c_str()), 0);
  const std::string dangling_link = std::string(root_tmpl) + "/dangling.loom";
  ASSERT_EQ(symlink("/etc/nonexistent_loom_escape", dangling_link.c_str()), 0);

  loom_runtime_sources_t sources = {};
  sources.base_directory = iree_make_cstring_view(root_tmpl);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_realtime_runtime_resolve_config(
          &sources, IREE_SV("{\"commands\":\"escape.loom\"}"), &cfg));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_realtime_runtime_resolve_config(
          &sources, IREE_SV("{\"commands\":\"dangling.loom\"}"), &cfg));

  unlink(dangling_link.c_str());
  unlink(link_path.c_str());
  unlink(outside_file.c_str());
  rmdir(outside_tmpl);
  rmdir(root_tmpl);
}

TEST(RealtimeServiceTest, PingFloodIsCappedPerTurnAndPreservesPongs) {
  iree_async_proactor_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_create(
      1, nullptr, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &pool));
  iree_async_proactor_t* proactor = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_get(pool, 0, &proactor));
  auto sopts = loom_serve_http_server_options_default();
  loom_serve_http_server_t* server = nullptr;
  IREE_ASSERT_OK(loom_serve_http_server_allocate(
      pool, &sopts, iree_allocator_system(), &server));
  auto lopts = loom_serve_http_listener_options_default();
  lopts.address = IREE_SV("127.0.0.1:0");
  loom_serve_http_listener_t* listener = nullptr;
  IREE_ASSERT_OK(loom_serve_http_listener_allocate(
      server, &lopts, iree_allocator_system(), &listener));
  const iree_async_address_t* laddr =
      loom_serve_http_listener_address(listener);
  const uint16_t port =
      ntohs(reinterpret_cast<const sockaddr_in*>(laddr->storage)->sin_port);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("ping-test");
  ropts.max_sessions = 1;
  ropts.proactor = proactor;
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  auto iface = loom_serve_realtime_service_interface(rt);
  iface.runtime.vtable->set_observer(iface.runtime.self, {nullptr, nullptr});

  int fd = ConnectLoopback(port);
  ASSERT_GE(fd, 0);
  const std::string req =
      "GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
      "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n\r\n";
  SendAll(fd, req.data(), req.size());
  loom_serve_http_claim_t* claim = nullptr;
  for (int i = 0; i < 200 && !claim; ++i) {
    claim = loom_serve_http_server_take_request(server);
    if (!claim) {
      usleep(1000);
    }
  }
  ASSERT_NE(claim, nullptr);
  iface.http.accept(iface.http.self, claim, 0);
  std::string resp;
  while (resp.find("\r\n\r\n") == std::string::npos) {
    char buf[256];
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    ASSERT_GT(n, 0);
    resp.append(buf, static_cast<size_t>(n));
  }
  // Send 12 PINGs and verify all 12 PONGs arrive cleanly over multiple turns.
  for (int i = 0; i < 12; ++i) {
    char payload[8];
    snprintf(payload, sizeof(payload), "p%02d", i);
    SendMaskedFrame(fd, 9, payload, strlen(payload));
  }
  for (int i = 0; i < 40; ++i) {
    bool progress = false;
    IREE_ASSERT_OK(
        iface.runtime.vtable->advance(iface.runtime.self, 0, &progress));
    usleep(1000);
  }
  for (int i = 0; i < 12; ++i) {
    auto [op, p] = RecvServerFrame(fd);
    ASSERT_EQ(op, 10);
    char expected[8];
    snprintf(expected, sizeof(expected), "p%02d", i);
    EXPECT_EQ(p, expected);
  }
  close(fd);
  for (int i = 0; i < 20; ++i) {
    bool progress = false;
    IREE_ASSERT_OK(
        iface.runtime.vtable->advance(iface.runtime.self, 0, &progress));
    usleep(1000);
  }
  loom_serve_realtime_service_free(rt);
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  iree_async_proactor_pool_release(pool);
}

TEST(RealtimeServiceTest, ServiceFreeDisarmsPendingStopTimerCleanly) {
  iree_async_proactor_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_create(
      1, nullptr, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &pool));
  iree_async_proactor_t* proactor = nullptr;
  IREE_ASSERT_OK(iree_async_proactor_pool_get(pool, 0, &proactor));
  auto sopts = loom_serve_http_server_options_default();
  loom_serve_http_server_t* server = nullptr;
  IREE_ASSERT_OK(loom_serve_http_server_allocate(
      pool, &sopts, iree_allocator_system(), &server));
  auto lopts = loom_serve_http_listener_options_default();
  lopts.address = IREE_SV("127.0.0.1:0");
  loom_serve_http_listener_t* listener = nullptr;
  IREE_ASSERT_OK(loom_serve_http_listener_allocate(
      server, &lopts, iree_allocator_system(), &listener));
  const iree_async_address_t* laddr =
      loom_serve_http_listener_address(listener);
  const uint16_t port =
      ntohs(reinterpret_cast<const sockaddr_in*>(laddr->storage)->sin_port);

  loom_serve_realtime_service_options_t ropts =
      loom_serve_realtime_service_options_default();
  ropts.name = IREE_SV("timer-free-test");
  ropts.max_sessions = 1;
  ropts.proactor = proactor;
  loom_serve_realtime_service_t* rt = nullptr;
  IREE_ASSERT_OK(loom_serve_realtime_service_allocate(
      &ropts, iree_allocator_system(), &rt));
  auto iface = loom_serve_realtime_service_interface(rt);
  int fd = ConnectLoopback(port);
  ASSERT_GE(fd, 0);
  const std::string req =
      "GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
      "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n\r\n";
  SendAll(fd, req.data(), req.size());
  loom_serve_http_claim_t* claim = nullptr;
  for (int i = 0; i < 200 && !claim; ++i) {
    claim = loom_serve_http_server_take_request(server);
    if (!claim) {
      usleep(1000);
    }
  }
  ASSERT_NE(claim, nullptr);
  iface.http.accept(iface.http.self, claim, 0);
  std::string resp;
  while (resp.find("\r\n\r\n") == std::string::npos) {
    char buf[256];
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    ASSERT_GT(n, 0);
    resp.append(buf, static_cast<size_t>(n));
  }
  bool progress = false;
  IREE_ASSERT_OK(iface.runtime.vtable->advance(
      iface.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress));
  EXPECT_TRUE(iface.runtime.vtable->is_pending(iface.runtime.self));
  // Direct free while stop_timer is armed must disarm cleanly without assert.
  loom_serve_realtime_service_free(rt);
  close(fd);
  IREE_EXPECT_OK(loom_serve_http_listener_free(listener));
  loom_serve_http_server_free(server);
  iree_async_proactor_pool_release(pool);
}

}  // namespace
