// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <fstream>
#include <sstream>
#include <vector>

#include "loom/runtime/testing/worker_gate.h"
#include "loom/serve/service/tap/store.h"
#include "loom/serve/service/text/lifecycle.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

class AdmissionServiceTest : public SourceTextServiceTest {
 protected:
  enum class History { kFresh, kRetained, kCached, kPinned };

  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 2;
    options.span_capacity = 2;
    options.pool_capacity = 64;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = 2;
    return options;
  }

  // A newly queued request has no borrower yet. Give admission an owner turn
  // before waiting for outstanding work to retire or stop on capacity pressure.
  void AdvanceToQuiescence(const loom_serve_service_t& interface) {
    bool progress = false;
    IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self, 0,
                                                     &progress));
    AdvanceUntil(interface, [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             std::string(interface.snapshot(interface.runtime.self).phase) ==
                 "idle";
    });
  }

  void CheckBackfill(size_t budget, OverlapAction action,
                     History history = History::kFresh) {
    auto options = ServiceOptions();
    options.admission_overtakes = budget;
    options.session_cache_capacity = history == History::kCached ? 1 : 0;
    loom_serve_text_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                    host_allocator_, &value));
    auto destroy = [](loom_serve_text_service_t* service) {
      loom_serve_text_service_free(service, IREE_STATUS_OK);
    };
    std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
        value, destroy);
    const auto interface = loom_serve_text_service_interface(value);
    Observe(interface);
    auto quiescent = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             std::string(interface.snapshot(interface.runtime.self).phase) ==
                 "idle";
    };
    auto idle = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             !interface.runtime.vtable->is_active(interface.runtime.self) &&
             !interface.snapshot(interface.runtime.self).queued_requests;
    };
    loom_serve_http_claim_t* connection = nullptr;
    std::string head_prompt(32, 'a');
    std::string head_messages = Message("user", head_prompt);
    std::string head_headers;
    size_t head_limit = 33;
    if (history != History::kFresh) {
      // A whole four-position page can be shared without partial-tail COW;
      // the full-pool head remains feasible after the active peer retires.
      const int warmup =
          Send(Request(Message("user", "abxa"), 1), "X-Loom-Session: kept\r\n");
      ASSERT_NO_FATAL_FAILURE(Accept(warmup, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      const auto response = Content(Read(warmup));
      ASSERT_EQ(response, Oracle::Complete("abxa", 1));
      head_prompt = "abxa" + response + "#a";
      head_messages = Message("user", "abxa") + "," +
                      Message("assistant", response) + "," +
                      Message("user", "a");
      head_headers = "X-Loom-Session: kept\r\n";
      head_limit = 65 - head_prompt.size();
      if (history == History::kPinned) {
        const int pin = Send("", head_headers, "/v1/checkpoints/base");
        ASSERT_NO_FATAL_FAILURE(Accept(pin, interface, &connection));
        ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
        const auto response = Read(pin);
        ASSERT_EQ(response.find("HTTP/1.1 201"), 0u) << response;
        head_headers += "X-Loom-Checkpoint: base\r\n";
      }
    }
    const auto initial = *interface.telemetry.counters;
    const uint64_t head_id = initial.requests + 2;

    // One row retains 28 positions while its only network credit is held.
    // The other row must serve fitting tails, not be occupied by a blocked
    // request's host preparation. These are real transport and native loans.
    StalledClient stalled;
    ASSERT_NO_FATAL_FAILURE(
        stalled.Send(server_, Request(Message("user", "abxa"), 25)));
    loom_serve_http_claim_t* active = nullptr;
    ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface, &active));
    ASSERT_NO_FATAL_FAILURE(AdvanceToQuiescence(interface));
    ASSERT_EQ(interface.telemetry.counters->output_tokens,
              initial.output_tokens + 1);
    stalled.WaitUntilSendCreditExhausted();
    ASSERT_EQ(loom_serve_text_model_pool_usage(model_).available,
              history == History::kFresh ? 36u : 32u);

    const int head = Send(Request(head_messages, head_limit), head_headers);
    loom_serve_http_claim_t* head_connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(head, interface, &head_connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceToQuiescence(interface));
    ASSERT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 1u);
    for (size_t i = 0; i < budget; ++i) {
      const int tail = Send(Request(Message("user", "a"), 4));
      ASSERT_NO_FATAL_FAILURE(Accept(tail, interface, &connection));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
        return interface.telemetry.counters->completed ==
                   initial.completed + i + 1 &&
               quiescent();
      }));
      EXPECT_EQ(Content(Read(tail)), Oracle::Complete("a", 4));
      EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 1u);
      EXPECT_EQ(interface.snapshot(interface.runtime.self).active_requests, 1u);
      EXPECT_FALSE(stalled.HasSendCredit());
    }

    // A new arrival cannot replenish the oldest request's overtake budget.
    const int extra = Send(Request(Message("user", "b"), 4));
    ASSERT_NO_FATAL_FAILURE(Accept(extra, interface, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceToQuiescence(interface));
    bool progress = false;
    IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self, 0,
                                                     &progress));
    EXPECT_FALSE(progress);
    EXPECT_TRUE(quiescent());
    EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 2u);
    EXPECT_EQ(interface.telemetry.counters->completed,
              initial.completed + budget);

    // Existing telemetry identifies the exact policy choices and proves the
    // unchanged oldest input was prepared once despite all intervening work.
    uint64_t cursor = 0;
    uint64_t prepared_head = 0, bypasses = 0;
    const auto end =
        loom_runtime_telemetry_stream_head(interface.telemetry.stream);
    while (cursor < end) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                   &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (std::string(record.event->name) == "prepared" &&
          record.request == head_id) {
        loom_service_text_admission_record_t preparation;
        memcpy(&preparation, record.data.words, sizeof(preparation));
        EXPECT_EQ(preparation.retained_tokens,
                  history == History::kFresh ? 0u : 4u);
        EXPECT_EQ(preparation.retained_tokens + preparation.appended_tokens,
                  head_prompt.size());
        ++prepared_head;
      }
      if (std::string(record.event->name) == "admit" &&
          record.request > head_id) {
        loom_service_text_admission_record_t admission;
        memcpy(&admission, record.data.words, sizeof(admission));
        ++bypasses;
        EXPECT_EQ(admission.queue_rank, 1u);
        EXPECT_EQ(admission.overtakes, bypasses);
        EXPECT_EQ(admission.overtake_budget, budget);
      }
    }
    EXPECT_EQ(prepared_head, 1u);
    EXPECT_EQ(bypasses, budget);

    if (action == OverlapAction::kStop) {
      ASSERT_NO_FATAL_FAILURE(
          AdvanceUntil(interface, idle, LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
      EXPECT_EQ(interface.telemetry.counters->cancelled, 3u);
      EXPECT_TRUE(Read(head, /*allow_empty=*/true).empty());
      EXPECT_TRUE(Read(extra, /*allow_empty=*/true).empty());
      ASSERT_NO_FATAL_FAILURE(stalled.Close());
    } else {
      if (action == OverlapAction::kDisconnect) {
        const linger reset = {1, 0};
        ASSERT_EQ(
            setsockopt(head, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)), 0);
        ASSERT_EQ(close(head), 0);
        iree_notification_await(
            loom_serve_http_server_notification(server_),
            [](void* self) {
              return !loom_serve_http_claim_is_open(
                  static_cast<loom_serve_http_claim_t*>(self));
            },
            head_connection, iree_infinite_timeout());
        ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
          return interface.telemetry.counters->completed ==
                     initial.completed + budget + 1 &&
                 quiescent();
        }));
        EXPECT_FALSE(stalled.HasSendCredit());
      }
      std::string response;
      std::thread reader([&] {
        response = stalled.Read();
        stalled.Close();
      });
      stalled.WaitUntilSendCreditAvailable();
      EXPECT_NO_FATAL_FAILURE(AdvanceUntil(interface, idle));
      reader.join();
      EXPECT_EQ(Content(response), Oracle::Complete("abxa", 25));
      if (action == OverlapAction::kComplete) {
        const auto response = Read(head);
        EXPECT_EQ(Content(response), Oracle::Complete(head_prompt, head_limit));
        EXPECT_NE(response.find(history == History::kPinned ||
                                        history == History::kCached
                                    ? "\"cached_tokens\":4}"
                                    : "\"cached_tokens\":0}"),
                  std::string::npos);
      }
      EXPECT_EQ(Content(Read(extra)), Oracle::Complete("b", 4));
      EXPECT_EQ(interface.telemetry.counters->completed,
                initial.completed + budget +
                    (action == OverlapAction::kComplete ? 3 : 2));
      EXPECT_EQ(interface.telemetry.counters->cancelled,
                action == OverlapAction::kDisconnect ? 1u : 0u);
    }
    EXPECT_EQ(interface.telemetry.counters->failed, 0u);
    EXPECT_EQ(interface.telemetry.counters->rejected, 0u);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }

  void CheckBorrowedProbeCancellation(OverlapAction action) {
    auto options = ServiceOptions();
    options.admission_overtakes = 2;
    options.pending_capacity = 2;
    loom_serve_text_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                    host_allocator_, &value));
    auto destroy = [](loom_serve_text_service_t* service) {
      loom_serve_text_service_free(service, IREE_STATUS_OK);
    };
    std::unique_ptr<loom_serve_text_service_t, decltype(destroy)> service(
        value, destroy);
    const auto interface = loom_serve_text_service_interface(value);
    Observe(interface);
    auto quiescent = [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
             std::string(interface.snapshot(interface.runtime.self).phase) ==
                 "idle";
    };
    StalledClient stalled;
    ASSERT_NO_FATAL_FAILURE(
        stalled.Send(server_, Request(Message("user", "abxa"), 25)));
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(AcceptLoopback(interface, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceToQuiescence(interface));
    const int head = Send(Request(Message("user", std::string(32, 'a')), 33),
                          "X-Loom-Session: recycled\r\n");
    loom_serve_http_claim_t* head_connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(head, interface, &head_connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceToQuiescence(interface));
    const int tail = Send(Request(Message("user", "a"), 4));
    if (action == OverlapAction::kDisconnect) {
      loom_serve_http_claim_t* tail_connection = nullptr;
      const loom_serve_http_request_t* tail_request = nullptr;
      IREE_ASSERT_OK(http_.TakeRequest(tail, &tail_connection, &tail_request));
      const int replacement = Send(Request(Message("user", "bx"), 4),
                                   "X-Loom-Session: recycled\r\n");
      loom_serve_http_claim_t* replacement_connection = nullptr;
      const loom_serve_http_request_t* replacement_request = nullptr;
      IREE_ASSERT_OK(http_.TakeRequest(replacement, &replacement_connection,
                                       &replacement_request));
      {
        // Hold preparation across the actual transport disconnect. The owner
        // cancels the unborrowed head and reuses its exact queue credit/name
        // while the selected tail still owns an outstanding CPU borrow.
        loom_runtime::testing::WorkerGate gate(
            loom_runtime_host_executor(host_));
        interface.http.accept(interface.http.self, tail_connection, 0);
        bool progress = false;
        IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self,
                                                         0, &progress));
        EXPECT_TRUE(progress);
        EXPECT_TRUE(
            interface.runtime.vtable->is_pending(interface.runtime.self));
        EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests,
                  2u);
        const linger reset = {1, 0};
        ASSERT_EQ(
            setsockopt(head, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)), 0);
        ASSERT_EQ(close(head), 0);
        iree_notification_await(
            loom_serve_http_server_notification(server_),
            [](void* self) {
              return !loom_serve_http_claim_is_open(
                  static_cast<loom_serve_http_claim_t*>(self));
            },
            head_connection, iree_infinite_timeout());
        IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self,
                                                         0, &progress));
        EXPECT_TRUE(progress);
        EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
        EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests,
                  1u);
        EXPECT_TRUE(
            interface.runtime.vtable->is_pending(interface.runtime.self));
        interface.http.accept(interface.http.self, replacement_connection, 0);
        EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests,
                  2u);
        EXPECT_EQ(interface.telemetry.counters->rejected, 0u);
      }
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
        return !interface.snapshot(interface.runtime.self).queued_requests &&
               quiescent();
      }));
      EXPECT_EQ(Content(Read(tail)), Oracle::Complete("a", 4));
      EXPECT_EQ(Content(Read(replacement)), Oracle::Complete("bx", 4));
    } else {
      ASSERT_NO_FATAL_FAILURE(Accept(tail, interface, &connection));
      bool progress = false;
      IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self,
                                                       0, &progress));
      EXPECT_TRUE(progress);
      ASSERT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
      EXPECT_EQ(interface.snapshot(interface.runtime.self).queued_requests, 2u);
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface,
        [&] {
          return !interface.runtime.vtable->is_pending(
                     interface.runtime.self) &&
                 !interface.runtime.vtable->is_active(interface.runtime.self) &&
                 !interface.snapshot(interface.runtime.self).queued_requests;
        },
        LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
    if (action == OverlapAction::kStop) {
      EXPECT_TRUE(Read(head, /*allow_empty=*/true).empty());
      EXPECT_TRUE(Read(tail, /*allow_empty=*/true).empty());
    }
    EXPECT_EQ(interface.telemetry.counters->completed,
              action == OverlapAction::kDisconnect ? 2u : 0u);
    EXPECT_EQ(interface.telemetry.counters->cancelled,
              action == OverlapAction::kDisconnect ? 2u : 3u);
    EXPECT_EQ(interface.telemetry.counters->failed, 0u);
    EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
    ASSERT_NO_FATAL_FAILURE(stalled.Close());
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }

 private:
};

TEST_F(AdmissionServiceTest, FifoHoldsFittingTailUntilOldestCanProgress) {
  CheckBackfill(0, OverlapAction::kComplete);
}

TEST_F(AdmissionServiceTest, OneOvertakeThenOldestMakesProgress) {
  CheckBackfill(1, OverlapAction::kComplete);
}

TEST_F(AdmissionServiceTest, CohortOvertakesThenOldestMakesProgress) {
  CheckBackfill(2, OverlapAction::kComplete);
}

TEST_F(AdmissionServiceTest, CancellingOldestReleasesExhaustedBudget) {
  CheckBackfill(2, OverlapAction::kDisconnect);
}

TEST_F(AdmissionServiceTest, StopRetiresParkedInputsAndActiveReservations) {
  CheckBackfill(2, OverlapAction::kStop);
}

TEST_F(AdmissionServiceTest, RowEvictionReplaysTheAlreadyPreparedInput) {
  CheckBackfill(2, OverlapAction::kComplete, History::kRetained);
}

TEST_F(AdmissionServiceTest,
       LogicalReservationDenialDoesNotActivateParameters) {
  const auto before = loom_serve_text_model_pool_usage(model_);
  auto* row = loom_serve_text_model_row(model_, 0);
  loom_serve_text_reserve_result_t result;
  loom_runtime_execution_frontier_t frontier;
  IREE_ASSERT_OK(loom_serve_text_row_submit_reserve(
      row, LOOM_SERVE_TEXT_RESERVE_FRESH, nullptr, 96, &result, &frontier));
  EXPECT_EQ(result, LOOM_SERVE_TEXT_RESERVE_STATE_CAPACITY);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).available,
            before.available);
  EXPECT_EQ(loom_serve_text_row_position(row), 0u);
  EXPECT_EQ(loom_serve_text_model_parameter_activity(model_).activations, 0u);
  EXPECT_EQ(loom_serve_text_model_parameter_activity(model_).read_bytes, 0u);
  EXPECT_FALSE(loom_runtime_residency_is_pinned(
      loom_serve_text_model_residency(model_)));

  // The unchanged cold model remains usable through the real HTTP lifecycle.
  Start();
  EXPECT_EQ(Content(Read(Send(Request(Message("user", "abxa"), 4)))),
            Oracle::Complete("abxa", 4));
}

TEST_F(AdmissionServiceTest,
       PinnedHistorySurvivesOvertakesWithoutRepreparation) {
  CheckBackfill(2, OverlapAction::kComplete, History::kPinned);
}

TEST_F(AdmissionServiceTest,
       DetachedHistorySurvivesOvertakesWithoutRepreparation) {
  CheckBackfill(2, OverlapAction::kComplete, History::kCached);
}

TEST_F(AdmissionServiceTest, CancellingOldestPreservesBorrowedTailPreparation) {
  CheckBorrowedProbeCancellation(OverlapAction::kDisconnect);
}

TEST_F(AdmissionServiceTest, StopRetiresBorrowedTailPreparation) {
  CheckBorrowedProbeCancellation(OverlapAction::kStop);
}

class TapAdmissionServiceTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void SetUp() override {
    SourceTextServiceTest::SetUp();
    // Clone fixture control.loom and emit one 4-byte F32 record per input token
    // so generative tap_capture satisfies (token_count * dim * sizeof(float)).
    std::ifstream in(directory_ + "/control.loom");
    std::stringstream buf;
    buf << in.rdbuf();
    std::string ctrl = buf.str();
    const std::string old_fn_marker =
        "func.def public @capture_epoch(%state: buffer, %count: i32, %plan: buffer) -> (buffer) {";
    const size_t fn_pos = ctrl.find(old_fn_marker);
    ASSERT_NE(fn_pos, std::string::npos);
    const size_t fn_end = ctrl.find("\nfunc.def @plan_capacity", fn_pos);
    ASSERT_NE(fn_end, std::string::npos);
    const std::string new_fn =
        "func.def public @capture_epoch(%state: buffer, %count: i32, %plan: buffer) -> (buffer) {\n"
        "  %origin = index.constant 0 : offset\n"
        "  %c0 = index.constant 0 : index\n"
        "  %c1 = index.constant 1 : index\n"
        "  %bounded = scalar.assume %count [range(%count, 1, 2147483647)] : i32\n"
        "  %spans = index.cast %bounded : i32 to index\n"
        "  %plan_extent = func.call @plan_capacity(%plan) : (buffer) -> (index)\n"
        "  %requests = buffer.view %plan[%origin] : buffer -> view<[%plan_extent]x9xi32>\n"
        "  %zero_i64 = scalar.constant 0 : i64\n"
        "  %total_init = scf.for %i = [%c0 to %spans step %c1](%acc = %zero_i64 : i64) -> (i64) {\n"
        "    %req_i = index.assume %i [lt(%i, %plan_extent)] : index\n"
        "    %tok_len32 = view.load %requests[%req_i, 0] : view<[%plan_extent]x9xi32> -> i32\n"
        "    %tok_len = scalar.extui %tok_len32 : i32 to i64\n"
        "    %next = scalar.addi %acc, %tok_len : i64\n"
        "    scf.yield %next : i64\n"
        "  }\n"
        "  %record_bytes = scalar.constant 24 : i64\n"
        "  %bytes64 = scalar.muli %total_init, %record_bytes : i64\n"
        "  %bounded_bytes = scalar.assume %bytes64 [range(%bytes64, 24, 103079215056)] : i64\n"
        "  %length = index.cast %bounded_bytes : i64 to offset\n"
        "  %storage = buffer.alloca<private> align(8) %length : buffer\n"
        "  %total_recs = scalar.divui %bounded_bytes, %record_bytes : i64\n"
        "  %rec_count = index.cast %total_recs : i64 to index\n"
        "  %records = buffer.view %storage[%origin] : buffer -> view<[%rec_count]x3xi64>\n"
        "  %four = scalar.constant 4 : i64\n"
        "  %cursor_final = scf.for %i = [%c0 to %spans step %c1](%cursor = %c0 : index) -> (index) {\n"
        "    %span = index.cast %i : index to i64\n"
        "    %req_i = index.assume %i [lt(%i, %plan_extent)] : index\n"
        "    %tok_len32 = view.load %requests[%req_i, 0] : view<[%plan_extent]x9xi32> -> i32\n"
        "    %tok_bounded = scalar.assume %tok_len32 [range(%tok_len32, 1, 2147483647)] : i32\n"
        "    %tok_n = index.cast %tok_bounded : i32 to index\n"
        "    %next_cursor = scf.for %t = [%c0 to %tok_n step %c1](%pos = %cursor : index) -> (index) {\n"
        "      %p = index.assume %pos [ge(%pos, %c0), lt(%pos, %rec_count)] : index\n"
        "      view.store %span, %records[%p, 0] : i64, view<[%rec_count]x3xi64>\n"
        "      view.store %zero_i64, %records[%p, 1] : i64, view<[%rec_count]x3xi64>\n"
        "      view.store %four, %records[%p, 2] : i64, view<[%rec_count]x3xi64>\n"
        "      %np = index.add %pos, %c1 : index\n"
        "      scf.yield %np : index\n"
        "    }\n"
        "    scf.yield %next_cursor : index\n"
        "  }\n"
        "  func.return %storage : buffer\n"
        "}\n";
    ctrl.replace(fn_pos, fn_end - fn_pos, new_fn);
    tap_control_path_ =
        iree::testing::MakeTempFilePath("tap_control", ".loom");
    {
      std::ofstream out(tap_control_path_, std::ios::binary | std::ios::trunc);
      out.write(ctrl.data(), static_cast<std::streamsize>(ctrl.size()));
    }
    auto options = ModelOptions();
    options.sources.control = iree_make_cstring_view(tap_control_path_.c_str());
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
    IREE_ASSERT_OK(loom_serve_tap_store_create(
        &tap_options_, iree_allocator_system(), &tap_store_));
  }

  void TearDown() override {
    if (!torn_down_) {
      SourceTextServiceTest::TearDown();
  torn_down_ = true;
      torn_down_ = true;
    }
    loom_serve_tap_store_destroy(tap_store_);
    tap_store_ = nullptr;
    if (!tap_control_path_.empty()) {
      std::remove(tap_control_path_.c_str());
    }
  }

  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.row_count = 2;
    options.span_capacity = 2;
    options.pool_capacity = 64;
    options.checkpoint_capacity = 2;
    options.enable_capture = true;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.row_count = 2;
    options.tap_store = tap_store_;
    options.tap_layer = tap_layer_;
    options.scheduling_quantum = scheduling_quantum_;
    return options;
  }

  static std::string TapRequest(const std::string& prompt, size_t max_tokens,
                                bool stream = false) {
    return "{\"model\":\"fixture-text\",\"stream\":" +
           std::string(stream ? "true" : "false") +
           ",\"tap_capture\":true,\"max_tokens\":" +
           std::to_string(max_tokens) + ",\"messages\":[" +
           Message("user", prompt) + "]}";
  }

  loom_serve_tap_store_options_t tap_options_ = {};
  uint32_t tap_layer_ = 24u;
  iree_duration_t scheduling_quantum_ = 0;
  std::string tap_control_path_;
  bool torn_down_ = false;
  loom_serve_tap_store_t* tap_store_ = nullptr;
};

TEST_F(TapAdmissionServiceTest, RejectsZeroTapLayer) {
  tap_layer_ = 0u;
  Start(16);
  const std::string no_layer = Read(Send(TapRequest("abxa", 1)));
  EXPECT_EQ(no_layer.find("HTTP/1.1 409 "), 0u) << no_layer;
  EXPECT_NE(no_layer.find("FAILED_PRECONDITION"), std::string::npos)
      << no_layer;
  EXPECT_EQ(loom_serve_tap_store_entry_count(tap_store_), 0u);
}

TEST_F(TapAdmissionServiceTest, RejectsCheckpointBackedTapCapture) {
  tap_layer_ = 24u;
  Start(16);
  const std::string seed = Read(Send(
      Request(Message("user", "abxa"), 1), "X-Loom-Session: seed\r\n"));
  ASSERT_EQ(seed.find("HTTP/1.1 200 "), 0u) << seed;
  const std::string ckpt =
      Read(Send("", "X-Loom-Session: seed\r\n", "/v1/checkpoints/cp0", "POST"));
  ASSERT_EQ(ckpt.find("HTTP/1.1 201 "), 0u) << ckpt;
  const std::string bad =
      Read(Send(TapRequest("baxa", 1), "X-Loom-Checkpoint: cp0\r\n"));
  EXPECT_EQ(bad.find("HTTP/1.1 400 "), 0u) << bad;
  EXPECT_NE(bad.find("INVALID_ARGUMENT"), std::string::npos) << bad;
  EXPECT_EQ(loom_serve_tap_store_entry_count(tap_store_), 0u);
}

TEST_F(TapAdmissionServiceTest,
       ConcurrentDecodeWithSchedulingQuantumDoesNotSplitTapEpoch) {
  scheduling_quantum_ = 1;  // Force aggressive quantum shrinking if contended.
  Start(16);
  const int decode_client = Send(Request(Message("user", "abxa"), 8));
  const int tap_client = Send(TapRequest("abxabb", 1));
  const std::string decode_resp = Read(decode_client);
  const std::string tap_resp = Read(tap_client);
  ASSERT_EQ(decode_resp.find("HTTP/1.1 200 "), 0u) << decode_resp;
  ASSERT_EQ(tap_resp.find("HTTP/1.1 200 "), 0u) << tap_resp;
  EXPECT_NE(tap_resp.find("X-Loom-Tap-Id: tap_"), std::string::npos)
      << tap_resp;
  EXPECT_EQ(loom_serve_tap_store_entry_count(tap_store_), 1u);
}

TEST_F(TapAdmissionServiceTest, TapStorePutFailureStagesHttpJsonError) {
  loom_serve_tap_store_destroy(tap_store_);
  tap_options_.max_total_bytes = 1;
  IREE_ASSERT_OK(loom_serve_tap_store_create(
      &tap_options_, iree_allocator_system(), &tap_store_));
  Start(16);
  const std::string resp = Read(Send(TapRequest("abxa", 1)));
  ASSERT_EQ(resp.find("HTTP/1.1 500 "), 0u) << resp;
  EXPECT_NE(resp.find("loom_output_error"), std::string::npos) << resp;
  EXPECT_EQ(loom_serve_tap_store_entry_count(tap_store_), 0u);
}

TEST_F(TapAdmissionServiceTest, ServiceFreeInvalidatesStoredTapEntries) {
  Start(16);
  const std::string resp = Read(Send(TapRequest("abxa", 1)));
  ASSERT_EQ(resp.find("HTTP/1.1 200 "), 0u) << resp;
  EXPECT_NE(resp.find("X-Loom-Tap-Id: tap_"), std::string::npos) << resp;
  EXPECT_EQ(loom_serve_tap_store_entry_count(tap_store_), 1u);
  // Simulate registry retirement (S1-02): TearDown calls
  // loom_serve_text_service_free(), which must invalidate model entries.
  SourceTextServiceTest::TearDown();
  torn_down_ = true;
  EXPECT_EQ(loom_serve_tap_store_entry_count(tap_store_), 0u);
}

}  // namespace
