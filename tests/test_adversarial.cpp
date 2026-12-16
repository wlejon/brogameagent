// Adversarial / fuzz / concurrency regression tests for brogameagent.
// Exercises degenerate nav grids/hex grids, NaN sort comparators, GenericMcts
// OOB/NaN/Dirichlet edges, ToT null callbacks, corrupt replay/NN blobs, and
// multi-threaded TSan stress on BatchedInferenceServer, GridTrainer, and
// root-parallel MCTS.

#include "brogameagent/action_mask.h"
#include "brogameagent/agent.h"
#include "brogameagent/generic_mcts.h"
#include "brogameagent/grid/best_crop.h"
#include "brogameagent/grid/generic_recorder.h"
#include "brogameagent/hex_nav.h"
#include "brogameagent/mcts.h"
#include "brogameagent/nav_grid.h"
#include "brogameagent/observation.h"
#include "brogameagent/replay_reader.h"
#include "brogameagent/simulation.h"
#include "brogameagent/tot_reasoning.h"
#include "brogameagent/world.h"

#ifdef BROGAMEAGENT_HAS_NN
#include "brogameagent/grid/harness.h"
#include "brogameagent/learn/gumbel.h"
#include "brogameagent/learn/inference_server.h"
#include "brogameagent/nn/net.h"
#include "brogameagent/nn/net_tx.h"
#include "brogameagent/nn/policy_value_net.h"
#endif

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace brogameagent;

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: "      \
                      << (msg) << "\n";                                        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

static void test_navgrid_degenerate() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    NavGrid g0(0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    CHECK(g0.width() >= 1 && g0.height() >= 1, "NavGrid(0,0,0,0,0) must have >=1x1");
    CHECK(!g0.hasGridLOS({-kInf, kNan}, {kInf, kInf}), "hasGridLOS Inf/NaN must return false");

    NavGrid gNeg(10.0f, 10.0f, -5.0f, -5.0f, -2.0f);
    CHECK(gNeg.width() >= 1 && gNeg.height() >= 1, "NavGrid negative span/cellSize");

    NavGrid gNan(kNan, kInf, -kInf, kNan, kNan);
    CHECK(gNan.width() >= 1 && gNan.height() >= 1, "NavGrid NaN/Inf bounds");

    NavGrid gHuge(0.0f, 0.0f, 1e9f, 1e9f, 1e-3f);
    CHECK(gHuge.width() <= 4096 && gHuge.height() <= 4096, "NavGrid huge bounds capped");

    NavGrid gOk(0.0f, 0.0f, 20.0f, 20.0f, 1.0f);
    gOk.setCellCost(5.0f, 5.0f, kNan);
    CHECK(!gOk.isWalkable(5.0f, 5.0f), "NaN cell cost marks blocked");
    CHECK(!gOk.hasGridLOS({-1e30f, 0.0f}, {1e30f, 0.0f}), "hasGridLOS huge coords safe");
    auto p = gOk.findPathEx({kNan, 0.0f}, {kInf, kNan});
    CHECK(p.points.empty(), "findPathEx with NaN start returns empty");
}

static void test_hexnav_degenerate() {
    HexNav h0(0);
    CHECK(h0.size() == 1, "HexNav(0) clamps to 1");
    HexNav hNeg(-100);
    CHECK(hNeg.size() == 1, "HexNav(-100) clamps to 1");

    HexNav hSmall(8);
    // Huge radius must not overflow 3 * r * (r + 1) + 1.
    const auto& clr = hSmall.buildClearance("huge_r", 100000000, nullptr, nullptr, nullptr, 0);
    CHECK(clr.size() == static_cast<size_t>(hSmall.cells()), "buildClearance huge radius safe");
}

static void test_world_nan_and_zero_agents() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // 0-agent world + simulation lifecycle.
    {
        World empty;
        empty.tick(0.016f);
        Simulation sim(empty);
        for (int i = 0; i < 5; ++i) sim.step(0.016f);
    }

    // Rapid create/destroy lifecycles.
    for (int iter = 0; iter < 50; ++iter) {
        World w;
        Agent a;
        a.unit().id = 1;
        a.unit().teamId = 0;
        a.unit().hp = 100.0f;
        a.unit().maxHp = 100.0f;
        a.setPosition(0.0f, 0.0f);
        w.addAgent(&a);
        w.tick(0.016f);
    }

    // 30+ agents with NaN / Inf positions to stress introsort comparators.
    World w;
    std::vector<std::unique_ptr<Agent>> agents;
    {
        auto self = std::make_unique<Agent>();
        self->unit().id = 1;
        self->unit().teamId = 0;
        self->unit().hp = 100.0f;
        self->unit().maxHp = 100.0f;
        self->unit().attackRange = 10.0f;
        self->setPosition(0.0f, 0.0f);
        w.addAgent(self.get());
        agents.push_back(std::move(self));
    }

    for (int i = 0; i < 36; ++i) {
        auto ag = std::make_unique<Agent>();
        ag->unit().id = 2 + i;
        ag->unit().teamId = (i % 3 == 0) ? 0 : 1;
        ag->unit().hp = 100.0f;
        ag->unit().maxHp = 100.0f;
        float x = static_cast<float>(i), z = 0.0f;
        if (i % 4 == 0) { x = kNan; z = 0.0f; }
        else if (i % 4 == 1) { x = kInf; z = -kInf; }
        ag->setPosition(x, z);
        w.addAgent(ag.get());
        agents.push_back(std::move(ag));
    }

    auto near = w.enemiesInRange(*agents[0], 100.0f);
    (void)near;
    float obs[observation::TOTAL]{};
    observation::build(*agents[0], w, obs);
    float mask[action_mask::TOTAL]{};
    int ids[action_mask::N_ENEMY_SLOTS]{};
    action_mask::build(*agents[0], w, mask, ids);
}

static void test_generic_mcts_adversarial() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // 0 / negative actions.
    {
        mcts::GenericEnv e0;
        e0.num_actions = 0;
        mcts::GenericMcts m0(e0);
        CHECK(m0.search() == -1, "GenericMcts num_actions=0 returns -1");
        CHECK(m0.root_visits().empty(), "GenericMcts root_visits empty for num_actions=0");

        mcts::GenericEnv eNeg;
        eNeg.num_actions = -5;
        mcts::GenericMcts mNeg(eNeg);
        CHECK(mNeg.search() == -1, "GenericMcts num_actions<0 returns -1");
        CHECK(mNeg.root_visits().empty(), "GenericMcts root_visits empty for num_actions<0");
    }

    // Missing callbacks.
    {
        mcts::GenericEnv empty;
        empty.num_actions = 3;
        mcts::GenericMcts m(empty);
        CHECK(m.search() == -1, "GenericMcts missing callbacks returns -1");
    }

    // Out-of-range legal actions + NaN priors/rewards/values + extreme Dirichlet alpha.
    {
        int state = 0;
        mcts::GenericEnv env;
        env.num_actions = 4;
        env.snapshot_fn = [&]() -> std::any { return state; };
        env.restore_fn  = [&](const std::any& s) { state = std::any_cast<int>(s); };
        env.legal_actions_fn = [&]() -> std::vector<int> {
            return {-7, 2, 99, 2, 3}; // OOB + duplicate; action 0 is illegal!
        };
        env.step_fn = [&](int a) -> mcts::GenericStepResult {
            state += a;
            return {kNan, state > 10};
        };
        env.observe_fn = [&]() -> std::vector<float> { return {static_cast<float>(state)}; };

        mcts::GenericMcts m(env);
        m.set_prior_fn([&](const std::vector<float>&, const std::vector<int>&) {
            return std::vector<float>{kNan, kInf, -1.0f, kNan};
        });
        m.set_value_fn([&](const std::vector<float>&) { return kNan; });

        // iterations=0 must still return a legal action (2 or 3), never illegal 0.
        mcts::GenericMctsConfig cfg;
        cfg.iterations = 0;
        cfg.dirichlet_alpha = -1.0f;
        cfg.dirichlet_epsilon = 0.25f;
        m.set_config(cfg);
        int a0 = m.search();
        CHECK(a0 == 2 || a0 == 3, "GenericMcts iterations=0 picks only legal action");

        // Run iterations with tiny / NaN / negative Dirichlet alpha.
        for (float alpha : {0.0f, -2.0f, kNan, 1e-9f, 0.3f}) {
            m.reset();
            cfg.iterations = 16;
            cfg.dirichlet_alpha = alpha;
            cfg.dirichlet_epsilon = 0.25f;
            m.set_config(cfg);
            int a = m.search();
            CHECK(a == 2 || a == 3, "GenericMcts adversarial search returns legal action");
        }
    }
}

static void test_tot_reasoning_adversarial() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    reasoning::TotSearchConfig cfg;
    cfg.branchingFactor = 3;
    cfg.maxDepth = 3;
    cfg.mctsIterations = 8;

    // Null stepGen must not throw std::bad_function_call.
    auto t0 = reasoning::searchTreeOfThoughts("p", nullptr, nullptr, cfg);
    CHECK(t0.empty(), "ToT null stepGen returns empty");

    // NaN rewards & critic.
    auto stepGen = [&](const std::string&, const std::vector<reasoning::ThoughtStep>&, int a) {
        reasoning::ThoughtStep s;
        s.text = "step" + std::to_string(a);
        s.reward = kNan;
        s.isTerminal = false;
        return s;
    };
    auto critic = [&](const std::string&, const std::vector<reasoning::ThoughtStep>&) {
        return kNan;
    };
    auto t1 = reasoning::searchTreeOfThoughts("p", stepGen, critic, cfg);
    CHECK(t1.size() == 3, "ToT with NaN rewards/critic completes cleanly");
}

static void test_best_crop_and_replays() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    grid::BestCropConfig cfg;
    cfg.capacity = 16;
    cfg.seed_top_k = 4;
    grid::BestCrop bc(cfg);
    for (int i = 0; i < 40; ++i) {
        float sc = static_cast<float>(i);
        if (i % 5 == 0) sc = kNan;
        else if (i % 5 == 1) sc = kInf;
        else if (i % 5 == 2) sc = -kInf;
        bc.push(std::any(i), {i}, sc, i % 4);
    }
    auto sorted = bc.sorted();
    CHECK(sorted.size() == 16, "BestCrop pruned to capacity with NaNs");
    std::mt19937_64 rng(42);
    auto seed = bc.seed(rng);
    CHECK(seed.snapshot.has_value(), "BestCrop seed valid with NaNs");

    // Corrupt replay files.
    const std::string tmpPath = "/tmp/bga_adversarial_corrupt.bin";
    const std::vector<std::vector<uint8_t>> blobs = {
        {},
        {0x01, 0x02, 0x03},
        std::vector<uint8_t>(128, 0xFF),
        {'B', 'G', 'A', 'R', 1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF},
        {'B', 'G', 'G', 'R', 'D', '0', '1', 0, 1, 0, 0, 0, 0xFF, 0xFF},
    };
    for (const auto& b : blobs) {
        {
            std::ofstream f(tmpPath, std::ios::binary | std::ios::trunc);
            if (!b.empty()) f.write(reinterpret_cast<const char*>(b.data()),
                                    static_cast<std::streamsize>(b.size()));
        }
        ReplayReader rr;
        CHECK(!rr.open(tmpPath), "ReplayReader rejects corrupt blob");
        grid::GenericReplayReader gr;
        CHECK(!gr.open(tmpPath), "GenericReplayReader rejects corrupt blob");
    }
    std::remove(tmpPath.c_str());
}

static void test_mcts_parallel_tsan() {
    auto makeWorld = []() {
        auto w = std::make_unique<World>();
        auto a1 = std::make_unique<Agent>();
        a1->unit().id = 1; a1->unit().teamId = 0; a1->unit().hp = 100.0f; a1->unit().maxHp = 100.0f;
        a1->unit().moveSpeed = 5.0f; a1->unit().attackRange = 5.0f;
        a1->setPosition(0.0f, 0.0f);
        auto a2 = std::make_unique<Agent>();
        a2->unit().id = 2; a2->unit().teamId = 1; a2->unit().hp = 100.0f; a2->unit().maxHp = 100.0f;
        a2->unit().moveSpeed = 5.0f; a2->unit().attackRange = 5.0f;
        a2->setPosition(4.0f, 0.0f);
        w->addAgent(a1.get());
        w->addAgent(a2.get());
        return std::tuple{std::move(w), std::move(a1), std::move(a2)};
    };

    std::vector<decltype(makeWorld())> storage;
    std::vector<World*> ptrs;
    for (int i = 0; i < 3; ++i) {
        storage.push_back(makeWorld());
        ptrs.push_back(std::get<0>(storage.back()).get());
    }
    ptrs.push_back(nullptr); // must be safely ignored

    mcts::MctsConfig cfg;
    cfg.iterations = 12;
    cfg.rollout_horizon = 4;
    mcts::ParallelSearchStats st{};
    (void)mcts::root_parallel_search(ptrs, 1, cfg, nullptr, nullptr,
                                     mcts::OpponentPolicy{}, &st);
    CHECK(st.num_threads == 4, "root_parallel_search ran across workers");

    mcts::ParallelSearchStats dst{};
    (void)mcts::root_parallel_search_decoupled(ptrs, 1, 2, cfg, nullptr, nullptr, &dst);
    CHECK(dst.num_threads == 4, "root_parallel_search_decoupled ran across workers");
}

#ifdef BROGAMEAGENT_HAS_NN
static void test_nn_corrupt_checkpoints() {
    nn::SingleHeroNet shn;
    nn::SingleHeroNet::Config shCfg{};
    shCfg.enc.hidden = 8; shCfg.enc.embed_dim = 4;
    shCfg.trunk_hidden = 8; shCfg.value_hidden = 8;
    shn.init(shCfg);

    nn::PolicyValueNet pvn;
    nn::PolicyValueNet::Config pvCfg{};
    pvCfg.in_dim = 6; pvCfg.num_actions = 4; pvCfg.hidden = {8}; pvCfg.value_hidden = 8;
    pvn.init(pvCfg);

    nn::SingleHeroNetTX tx;
    nn::SingleHeroNetTX::Config txCfg{};
    txCfg.d_model = 8; txCfg.d_ff = 16; txCfg.num_heads = 2; txCfg.num_blocks = 1;
    txCfg.trunk_hidden = 8; txCfg.value_hidden = 8;
    tx.init(txCfg);

    // Corrupt blobs: empty, tiny, bad magic, valid magic+version but truncated,
    // valid magic+version with huge negative/overflowing tensor dims.
    std::vector<uint8_t> shTrunc = shn.save();
    shTrunc.resize(12);
    std::vector<uint8_t> pvTrunc = pvn.save();
    pvTrunc.resize(16);
    std::vector<uint8_t> txTrunc = tx.save();
    txTrunc.resize(12);

    std::vector<uint8_t> shHuge = shn.save();
    shHuge.resize(16);
    int32_t huge = 100000000;
    std::memcpy(shHuge.data() + 8, &huge, sizeof(huge));
    std::memcpy(shHuge.data() + 12, &huge, sizeof(huge));

    auto expectThrow = [](auto fn, const char* msg) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        CHECK(threw, msg);
    };

    for (const auto& blob : std::vector<std::vector<uint8_t>>{{}, {1, 2, 3}, shTrunc, shHuge}) {
        expectThrow([&]() { shn.load(blob); }, "SingleHeroNet::load rejects corrupt blob");
    }
    for (const auto& blob : std::vector<std::vector<uint8_t>>{{}, {1, 2, 3}, pvTrunc}) {
        expectThrow([&]() { pvn.load(blob); }, "PolicyValueNet::load rejects corrupt blob");
    }
    for (const auto& blob : std::vector<std::vector<uint8_t>>{{}, {1, 2, 3}, txTrunc}) {
        expectThrow([&]() { tx.load(blob); }, "SingleHeroNetTX::load rejects corrupt blob");
    }
}

static void test_inference_server_tsan() {
    nn::PolicyValueNet net;
    nn::PolicyValueNet::Config cfg{};
    cfg.in_dim = 8; cfg.num_actions = 4; cfg.hidden = {8}; cfg.value_hidden = 8;
    net.init(cfg);

    learn::BatchedInferenceServer::Config scfg;
    scfg.max_batch_size = 8;
    scfg.max_wait_micros = 200;
    learn::BatchedInferenceServer server(&net, scfg);

    std::atomic<bool> done{false};
    std::thread poller([&]() {
        int last = 0;
        while (!done.load(std::memory_order_acquire)) {
            int cur = server.batches_run();
            if (cur >= last) last = cur;
            std::this_thread::yield();
        }
    });

    std::vector<std::thread> clients;
    for (int t = 0; t < 4; ++t) {
        clients.emplace_back([&, t]() {
            std::vector<float> obs(8, static_cast<float>(t) * 0.1f);
            for (int k = 0; k < 20; ++k) {
                auto r = server.evaluate(obs);
                CHECK(r.logits.size() == 4, "inference server logits size");
            }
        });
    }
    for (auto& th : clients) th.join();
    done.store(true, std::memory_order_release);
    poller.join();
    CHECK(server.batches_run() > 0, "inference server ran batches");
}

static void test_grid_trainer_tsan() {
    grid::GridTrainerConfig cfg;
    cfg.net.in_dim = 6;
    cfg.net.num_actions = 4;
    cfg.net.hidden = {8};
    cfg.net.value_hidden = 8;
    cfg.buffer_capacity = 64;
    cfg.trainer.batch = 4;
    cfg.trainer.publish_every = 2;
    cfg.steps_per_tick = 1;

    grid::GridTrainer trainer(cfg);
    trainer.start();
    trainer.start(); // idempotent double-start

    std::atomic<bool> stopObs{false};
    std::thread observer([&]() {
        while (!stopObs.load(std::memory_order_acquire)) {
            (void)trainer.poll_events();
            (void)trainer.stats();
            (void)trainer.weights().snapshot();
            std::this_thread::yield();
        }
    });

    std::vector<std::thread> producers;
    for (int p = 0; p < 2; ++p) {
        producers.emplace_back([&, p]() {
            for (int i = 0; i < 30; ++i) {
                learn::GenericSituation s;
                s.obs.assign(6, static_cast<float>(p + i) * 0.01f);
                s.policy_target.assign(4, 0.25f);
                s.value_target = 0.5f;
                trainer.ingest_situation(std::move(s));

                grid::EpisodeSummary ep;
                ep.total_return = (i % 7 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                               : static_cast<float>(i);
                ep.depth = 3;
                ep.failed = (i % 2 == 0);
                ep.start_snapshot = std::any(i);
                ep.action_prefix = {0, 1};
                trainer.ingest_episode(std::move(ep));
            }
        });
    }
    for (auto& th : producers) th.join();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stopObs.store(true, std::memory_order_release);
    observer.join();
    trainer.stop();
    trainer.stop(); // idempotent double-stop
}

static void test_gumbel_nan() {
    mcts::Node root;
    auto c = std::make_unique<mcts::Node>();
    c->visits = 5;
    c->total_value = std::numeric_limits<float>::quiet_NaN();
    c->action.move_dir = static_cast<mcts::MoveDir>(99);
    c->action.attack_slot = 99;
    c->action.ability_slot = 99;
    root.children.push_back(std::move(c));

    float tm[9]{}, ta[6]{}, tb[9]{};
    learn::gumbel_improved_policy(root, tm, ta, tb);
    for (float v : tm) CHECK(std::isfinite(v), "gumbel move target finite");
    for (float v : ta) CHECK(std::isfinite(v), "gumbel attack target finite");
    for (float v : tb) CHECK(std::isfinite(v), "gumbel ability target finite");
}
#endif

int main() {
    test_navgrid_degenerate();
    test_hexnav_degenerate();
    test_world_nan_and_zero_agents();
    test_generic_mcts_adversarial();
    test_tot_reasoning_adversarial();
    test_best_crop_and_replays();
    test_mcts_parallel_tsan();
#ifdef BROGAMEAGENT_HAS_NN
    test_nn_corrupt_checkpoints();
    test_inference_server_tsan();
    test_grid_trainer_tsan();
    test_gumbel_nan();
#endif
    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " adversarial checks failed.\n";
        return 1;
    }
    std::cout << "ALL ADVERSARIAL CHECKS PASSED.\n";
    return 0;
}
