# brogameagent

[![CI](https://github.com/wlejon/brogameagent/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brogameagent/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/brogameagent/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brogameagent/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A C++20 game-AI library for navigation, local avoidance, MCTS planners, and an
autograd-free neural stack with ExIt self-improvement (no Python, libtorch, or
ONNX). Part of the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md).

Inside [bro](https://github.com/wlejon/bro), `brogameagent_api` exposes the
library as `bro.ai.game`. The library splits into a CPU **core** (on
[bromath](https://github.com/wlejon/bromath) and optional `recastnavigation`)
and a **neural layer** on [brotensor](https://github.com/wlejon/brotensor).

## Capabilities

| Subsystem | Key components |
|---|---|
| **Movement** | `NavGrid` (2D A\* + LOS + `flowField`), `HexNav` (weighted odd-r hex A\*/Dijkstra), `NavMesh` (Recast 3D static/dynamic), `steering`, `AvoidanceSim` (2D ORCA), `perception` |
| **Planners** | `Mcts`, `DecoupledMcts`, `TeamMcts`, `TacticMcts` / `LayeredPlanner`, `OptionMcts`, `Commander`, `InfoSetMcts`, `GenericMcts`, `tot_reasoning` (Tree-of-Thought MCTS) |
| **Circuits** | Autograd-free `Linear`, `GRUCell`, `TransformerEncoder`, `SetTransformerEncoder`, `DeepSetsEncoder`, `SingleHeroNet*`, `PolicyValueNet` |
| **Learning** | `ExItTrainer`, `GenericExItTrainer`, lock-free `WeightsHandle`, `BatchedInferenceServer`, Gumbel policy improvement |
| **Substrates** | Deterministic MOBA combat `World` (snapshot/restore, `.bgar` replays) and domain-neutral `grid/` harness |

## Quick Start

Minimal pathfinding and combat step (adapted from
[examples/02_nav_and_combat.cpp](examples/02_nav_and_combat.cpp)):

```cpp
#include "brogameagent/agent.h"
#include "brogameagent/nav_grid.h"
#include "brogameagent/world.h"

using namespace brogameagent;

NavGrid grid(-5, -5, 5, 5, /*cellSize=*/0.5f);
AABB wall{-0.5f, -3.0f, 0.5f, 3.0f};
grid.addObstacle(wall, /*padding=*/0.5f);

World world;
world.addObstacle(wall);

Agent hero, enemy;
hero.unit().id = 1;  hero.unit().teamId = 0;  hero.setPosition(-4.0f, 0.0f);
enemy.unit().id = 2; enemy.unit().teamId = 1; enemy.setPosition(4.0f, 0.0f);
hero.setNavGrid(&grid);
world.addAgent(&hero);
world.addAgent(&enemy);

hero.setTarget(enemy.x() - 1.0f, enemy.z());
while (!hero.atTarget()) world.tick(0.05f);
world.resolveAttack(hero, enemy.unit().id);
```

Run the bundled CLI tools (all emit TSV on stdout):

```sh
replay_query info <file.bgar>
mcts_bench   duel --episodes 10 --iterations 200
nn_check     --verbose
nn_exit      --iters 5 --episodes 20 --out-prefix run
```

## Building

A plain clone resolves sibling dependencies (`bromath`, `brotensor`, `bronze`,
`brass`) from `../<name>` or fetches them at configure:

```sh
cmake -S . -B build && cmake --build build --config Release
ctest --test-dir build -C Release
```

Key CMake options (vcpkg `recastnavigation` setup and dependency rules live in
[docs/reference.md](docs/reference.md#build-and-dependencies)):

| Option | Default | Effect |
|---|---|---|
| `BROGAMEAGENT_WITH_NN` | `ON` | Build `nn/`, `learn/`, and `grid/harness`; `OFF` drops `brotensor` completely |
| `BROGAMEAGENT_WITH_CUDA` / `_METAL` | `OFF` | GPU dispatch via `brotensor` (mutually exclusive; forces `WITH_NN=ON`) |
| `BROGAMEAGENT_WITH_VULKAN` | `OFF` | Vulkan/AMD GPU dispatch via `brotensor` (forces `WITH_NN=ON`) |
| `BROGAMEAGENT_WITH_NAVMESH` | `ON` top-level / `OFF` sub | 3D `NavMesh` via `recastnavigation` (soft-disables if absent) |
| `BROGAMEAGENT_ENABLE_API` | `ON` | Build `brogameagent_api` (`bro.ai.game`) via `bronze` + `brass` |
| `BROGAMEAGENT_TOOLS` / `_EXAMPLES` / `_TESTS` | `ON` (active when top-level) | CLI tools, examples, and test binaries |

CI builds and tests the CPU configuration on Windows (MSVC), Linux (GCC,
Clang), and macOS (arm64); GPU paths are tested on hardware.

## Documentation

- [docs/reference.md](docs/reference.md): full subsystem/API reference,
  `NavGrid` & `NavMesh`, ORCA avoidance, combat sim, ExIt loop, CLI tools,
  `.bgar`/`.bgnn` formats, and test suites.
- [examples/README.md](examples/README.md): 15 progressive C++ examples from
  `World` basics through multi-agent MCTS and the `grid/` harness.

## License

MIT, see [LICENSE](LICENSE).
