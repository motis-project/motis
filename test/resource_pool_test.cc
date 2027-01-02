#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <optional>
#include <utility>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "ctx/cancel.h"
#include "ctx/ctx.h"

#include "motis/ctx_data.h"
#include "motis/raptor_features.h"
#include "motis/resource_pool.h"

using namespace motis;

// Scenario: 200 ctx operations on 8 worker threads share a pool of 2
// resources. Each operation acquires a resource 10 times and, while holding
// it, waits for a child operation (so the holder suspends and other operations
// run on its worker thread). Operations that find the pool empty wait for a
// release.
// Expected: a resource is never handed out twice, there are never more than 2
// holders, and all 200 * 10 acquisitions happen: sched.run() returns as soon as
// no operation is runnable, so a lost wakeup would leave acquisitions short.
TEST(motis, resource_pool_operations) {
  auto pool = resource_pool<std::atomic_bool>{};
  pool.add();
  pool.add();
  auto holders = std::atomic_uint{0U};
  auto acquisitions = std::atomic_uint{0U};

  auto sched = ctx::scheduler<ctx_data>{};
  for (auto i = 0U; i != 200U; ++i) {
    sched.post_void_io(
        ctx_data{},
        [&]() {
          for (auto j = 0U; j != 10U; ++j) {
            auto const r = pool.acquire();
            EXPECT_FALSE(r->exchange(true));
            EXPECT_LE(++holders, 2U);
            ctx_call(ctx_data{}, []() { return 0; })->val();
            --holders;
            r->store(false);
            ++acquisitions;
          }
        },
        CTX_LOCATION);
  }
  sched.run(8U);

  EXPECT_EQ(2000U, acquisitions);
}

// Scenario: one worker thread, one resource. The holder starts the requests 1,
// 2 and 3, which all have to wait (the worker takes the most recently started
// operation first, therefore they are started in reverse order and `resume`,
// which continues the holder, comes last). Then the holder releases the
// resource and immediately requests it again as number 4, before any of the
// waiting requests had a chance to run.
// Expected: the resource goes to the requests in the order of their arrival,
// the holder does not overtake the ones that were already waiting.
TEST(motis, resource_pool_first_come_first_served) {
  auto pool = resource_pool<int>{};
  pool.add();
  auto order = std::vector<int>{};

  auto sched = ctx::scheduler<ctx_data>{};
  sched.post_void_io(
      ctx_data{},
      [&]() {
        auto held = std::optional<resource_pool<int>::lease>{};
        held.emplace(pool);

        auto const resume = ctx_call(ctx_data{}, []() { return 0; });
        for (auto const i : {3, 2, 1}) {
          ctx_call(ctx_data{}, ([&pool, &order, i]() {
                     auto const r = pool.acquire();
                     order.push_back(i);
                     return 0;
                   }));
        }
        resume->val();
        EXPECT_TRUE(order.empty());

        held.reset();
        held.emplace(pool);
        order.push_back(4);
      },
      CTX_LOCATION);
  sched.run(1U);

  EXPECT_EQ((std::vector{1, 2, 3, 4}), order);
}

// Scenario: one worker thread, one resource, held by an operation that starts
// two requests, which both have to wait (started in reverse order, see
// resource_pool_first_come_first_served). The time limit of request 1 expires
// while it waits, request 2 has no time limit.
// Expected: request 1 fails with a timeout as soon as it is its turn and does
// not keep the resource: request 2 gets it.
TEST(motis, resource_pool_cancelled_while_waiting) {
  auto pool = resource_pool<int>{};
  pool.add();
  auto is_cancelled = false;
  auto has_resource = false;

  auto sched = ctx::scheduler<ctx_data>{};
  sched.post_void_io(
      ctx_data{},
      [&]() {
        auto held = std::optional<resource_pool<int>::lease>{};
        held.emplace(pool);

        auto const resume = ctx_call(ctx_data{}, []() { return 0; });
        ctx_call(ctx_data{}, ([&]() {
                   auto const r = pool.acquire();
                   EXPECT_TRUE(is_cancelled);
                   has_resource = true;
                   return 0;
                 }));
        ctx_call(ctx_data{}, ([&]() {
                   ctx::set_timeout(std::chrono::seconds{0});
                   EXPECT_THROW(pool.acquire(), ctx::cancelled_exception);
                   EXPECT_FALSE(has_resource);
                   is_cancelled = true;
                   return 0;
                 }));
        resume->val();
        EXPECT_FALSE(is_cancelled);

        held.reset();
      },
      CTX_LOCATION);
  sched.run(1U);

  EXPECT_TRUE(is_cancelled);
  EXPECT_TRUE(has_resource);
}

// Scenario: pool without resources, like the pools of features that are turned
// off. Expected: it has no resource for any request, and a request fails
// instead of waiting forever.
TEST(motis, resource_pool_empty) {
  auto const pool = resource_pool<int>{};
  EXPECT_FALSE(pool.has_features(0U));
  EXPECT_ANY_THROW(pool.acquire());
}

// Scenario: one plain resource (features 0) and one with feature 1.
// Expected: a request without special needs gets the plain one first and the
// other one only when the plain one is taken. A request for a feature that no
// resource has fails instead of waiting forever.
TEST(motis, resource_pool_prefers_first_matching) {
  auto pool = resource_pool<unsigned>{};
  pool.add(0U) = 0U;
  pool.add(1U) = 1U;

  {
    auto const first = pool.acquire();
    EXPECT_EQ(0U, *first);
    auto const second = pool.acquire();
    EXPECT_EQ(1U, *second);
  }
  {
    auto const special = pool.acquire(1U);
    EXPECT_EQ(1U, *special);
  }
  EXPECT_TRUE(pool.has_features(1U));
  EXPECT_FALSE(pool.has_features(2U));
  EXPECT_ANY_THROW(pool.acquire(2U));
}

// Scenario: one worker thread, one plain resource and one with feature 1, both
// held by the same operation. Three requests wait in this order:
//   1: needs feature 1, 2: no special needs, 3: no special needs
// (started in reverse order, see resource_pool_first_come_first_served).
// The holder returns the plain resource first and then the one with feature 1.
// Expected: request 1 cannot use the plain resource, so it goes to request 2,
// the next one in line. The resource with feature 1 then goes to request 1 and
// not to request 3, which arrived later: request 3 has to wait until one of the
// others is done. (Whether 1 or 2 runs first is up to the scheduler.)
TEST(motis, resource_pool_hands_over_to_first_matching_waiter) {
  auto pool = resource_pool<unsigned>{};
  pool.add(0U) = 0U;
  pool.add(1U) = 1U;
  auto order = std::vector<std::pair<int, unsigned>>{};

  auto sched = ctx::scheduler<ctx_data>{};
  sched.post_void_io(
      ctx_data{},
      [&]() {
        auto plain = std::optional<resource_pool<unsigned>::lease>{};
        plain.emplace(pool);
        auto special = std::optional<resource_pool<unsigned>::lease>{};
        special.emplace(pool, 1U);

        auto const resume = ctx_call(ctx_data{}, []() { return 0; });
        for (auto const& [i, needed] :
             {std::pair{3, 0U}, std::pair{2, 0U}, std::pair{1, 1U}}) {
          ctx_call(ctx_data{}, ([&pool, &order, i, needed]() {
                     auto const r = pool.acquire(needed);
                     order.emplace_back(i, *r);
                     return 0;
                   }));
        }
        resume->val();
        EXPECT_TRUE(order.empty());

        plain.reset();
        special.reset();
      },
      CTX_LOCATION);
  sched.run(1U);

  ASSERT_EQ(3U, order.size());
  auto const find = [&](int const request) {
    return utl::find_if(order,
                        [&](auto const& x) { return x.first == request; });
  };
  EXPECT_EQ(1U, find(1)->second);
  EXPECT_EQ(0U, find(2)->second);
  EXPECT_LT(find(1), find(3));
}

// Which raptor states can run multi-criteria (kRaptorMc) / via (kRaptorVias)
// queries: plain states come first because they are the smallest ones, then
// multi-criteria, then via states. If there are too few states for separate
// ones, states get both features.
TEST(motis, raptor_state_features) {
  constexpr auto const kBoth = kRaptorMc | kRaptorVias;

  EXPECT_EQ((std::vector{0U, 0U, kRaptorMc, kRaptorMc, kRaptorVias}),
            get_raptor_features({.total_ = 5U, .mc_ = 2U, .via_ = 1U}));
  EXPECT_EQ((std::vector{kBoth}),
            get_raptor_features({.total_ = 1U, .mc_ = 1U, .via_ = 1U}));
  EXPECT_EQ((std::vector{kRaptorMc, kBoth}),
            get_raptor_features({.total_ = 2U, .mc_ = 2U, .via_ = 1U}));
  EXPECT_EQ((std::vector{kBoth, kBoth, kBoth}),
            get_raptor_features({.total_ = 3U, .mc_ = 3U, .via_ = 3U}));
  // The state with both features is last: a via query takes the via state and
  // leaves both multi-criteria states to multi-criteria queries.
  EXPECT_EQ((std::vector{kRaptorMc, kRaptorVias, kBoth}),
            get_raptor_features({.total_ = 3U, .mc_ = 2U, .via_ = 2U}));
}

// GPU states are in a resource_pool like the CPU states, which hands out the
// first free state that fits. Therefore:
//   - bi-criteria states come first, so that bi-criteria queries leave the
//     multi-criteria states to the queries that need them, and
//   - the GPUs take turns, so that parallel queries use all of them.
// None of them can run via queries: those run on the CPU.
// Each state: features, number on its GPU, GPU.
TEST(motis, gpu_states_order) {
  constexpr auto const kBiCriteria = 0U;

  // GPU 0: 3 states, 1 of them multi-criteria
  // GPU 1: 2 states, 1 of them multi-criteria
  EXPECT_EQ((std::vector<gpu_state>{{kBiCriteria, 0U, 0U},
                                    {kBiCriteria, 0U, 1U},
                                    {kBiCriteria, 1U, 0U},
                                    {kRaptorMc, 1U, 1U},
                                    {kRaptorMc, 2U, 0U}}),
            get_gpu_states({{.total_ = 3U, .mc_ = 1U, .via_ = 0U},
                            {.total_ = 2U, .mc_ = 1U, .via_ = 0U}}));

  // Two GPUs with two states each, all of them multi-criteria
  EXPECT_EQ((std::vector<gpu_state>{{kRaptorMc, 0U, 0U},
                                    {kRaptorMc, 0U, 1U},
                                    {kRaptorMc, 1U, 0U},
                                    {kRaptorMc, 1U, 1U}}),
            get_gpu_states({{.total_ = 2U, .mc_ = 2U, .via_ = 0U},
                            {.total_ = 2U, .mc_ = 2U, .via_ = 0U}}));

  // No state fits into the memory of GPU 0: GPU 1 keeps its number
  EXPECT_EQ((std::vector<gpu_state>{{kRaptorMc, 0U, 1U}}),
            get_gpu_states({{.total_ = 0U, .mc_ = 0U, .via_ = 0U},
                            {.total_ = 1U, .mc_ = 1U, .via_ = 0U}}));
}
