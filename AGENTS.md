# AGENTS.md

## Role & Boundaries

`brogameagent` is a C++20 static game-AI library covering navigation (`NavGrid` + `flowField`, `HexNav`, polygon `NavMesh`), steering, 2D ORCA avoidance, perception, MCTS planners (including Tree-of-Thought `tot_reasoning.h`), and an optional autograd-free neural + ExIt learning stack. Consumed standalone or via `add_subdirectory` (e.g. `bro`).

- **Strict core / NN split:** `src/nn/*`, `src/learn/*`, and `src/grid/harness.cpp` are the *only* consumers of `brotensor`. Core navigation, steering, avoidance, perception, MCTS, `tot_reasoning`, and grid observation/recording must stay strictly `brotensor`-free so `BROGAMEAGENT_WITH_NN=OFF` builds cleanly without `brotensor`.
- **Ops live in `brotensor`:** Never reintroduce tensor storage or per-op math here; add missing CPU/GPU ops in `../brotensor` (see `../brotensor/AGENTS.md`).
- `brogameagent_api` (`src/api/`) owns the Bronze JavaScript binding (`bro.ai.game`).

## Build & Test

Linux / macOS (Ninja):
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

Windows (MSVC):
```powershell
cmake -S . -B build
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

- Test binaries land under `build/tests/` (Ninja) or `build/tests/Release/` (MSVC).
- `brogameagent_test` uses the custom `TEST(name)` / `CHECK` harness in `tests/test_common.h` (not GoogleTest).
- Core-only tests build even with `BROGAMEAGENT_WITH_NN=OFF`: `brogameagent_avoidance_test`, `brogameagent_hex_nav_test`, `brogameagent_nav_grid_field_test`, `brogameagent_replay_reader_test`, `brogameagent_simulation_test`, `test_tot_reasoning`, `brogameagent_adversarial_test`, plus `brogameagent_nav_mesh_test` and `brogameagent_nav_mesh_core_test` (when `BROGAMEAGENT_WITH_NAVMESH=ON`).
- API tests (`brogameagent_test_api`, `_restored`, `_cycles`, `_gate` + `_gcstress` variants) run when `BROGAMEAGENT_ENABLE_API=ON` and `BRASS_HOST_BACKEND` is available.
- GPU dispatch tests under `tests/gpu/` build when `CUDA`/`METAL`/`VULKAN` is enabled; `tools/nn_check` runs finite-difference gradient checks.

## CMake Targets & Options

**Targets:** `brogameagent` (`brogameagent::brogameagent`), `brogameagent_api`, CLI tools (`replay_query`, `mcts_bench`, `nn_*`), examples (`example_01_*`..`example_15_*`), and test executables.

| Option | Default | Notes |
|---|---|---|
| `BROGAMEAGENT_WITH_NN` | `ON` | Build `nn/` + `learn/` + `grid/harness.cpp` (`BROGAMEAGENT_HAS_NN=1`); `OFF` drops `brotensor`. |
| `BROGAMEAGENT_WITH_CUDA` / `_METAL` | `OFF` | GPU dispatch via `brotensor` (mutually exclusive; forces `WITH_NN=ON`). |
| `BROGAMEAGENT_WITH_VULKAN` | `OFF` | Additive Vulkan/AMD GPU dispatch via `brotensor` (forces `WITH_NN=ON`). |
| `BROGAMEAGENT_WITH_NAVMESH` | `ON` | Polygon `NavMesh` (`BROGAMEAGENT_HAS_NAVMESH=1`), dependency-free. |
| `BROGAMEAGENT_ENABLE_API` | `ON` | Build `brogameagent_api` (`bronze` + `brass`). |
| `BROGAMEAGENT_INSTALL` | `${PROJECT_IS_TOP_LEVEL}` | Generate CMake install/export targets. |
| `BROGAMEAGENT_TOOLS` / `_EXAMPLES` | `${PROJECT_IS_TOP_LEVEL}` | Build CLI tools / example executables. |
| `BROGAMEAGENT_TESTS` | `ON` | Build tests (top-level builds only). |

## Directory Map

| Path | Contents |
|---|---|
| `include/brogameagent/` | Public headers (`nav_grid.h` + `flowField`, `hex_nav.h`, `nav_mesh.h`, `steering.h`, `avoidance.h`, `perception.h`, `world.h`, `mcts*.h`, `tot_reasoning.h`, `api.h`) |
| `include/brogameagent/grid/`, `nn/`, `learn/` | Tile-grid harness, autograd-free circuits/nets, ExIt/Gumbel/batched inference |
| `src/` | Core implementation, `src/navmesh/` (behind `NavMesh`), `src/nn/`, `src/learn/`, `src/grid/`, `src/api/` (`brogameagent_api`) |
| `tests/`, `tests/gpu/` | `test_common.h`, core/NN/API tests, and GPU dispatch tests |
| `tools/`, `examples/` | TSV CLI tools (`replay_query`, `mcts_bench`, `nn_*`) and 15 tutorial examples |

## Load-Bearing Invariants

- **Neural layer conventions:** Autograd-free (explicit `forward`/`backward`), factored policy heads (`MoveDir × AttackSlot × AbilitySlot`), legal-action masking in forward and backward, device migration via `Tensor::to(d)` + `device_`, explicit `.zero()` after `brotensor::Tensor::resize()`, and lock-free `WeightsHandle` version checks.
- **Clean boundaries & partial paths:** `nav_mesh.h` leaks no `src/navmesh/` types (pimpl). `NavGrid::findPath` / `NavMesh::findPath` clamp unreachable goals to closest reachable points (`findPathEx` exposes `partial` and `requireFullPath`).
- **Determinism & formats:** Pathfinding (`HexNav` tie-order, `NavGrid`), `NavMesh` bakes and paths (bit-identical across platforms: only `+ - * /`, `sqrt`, `floor`, `ceil` in `src/navmesh/`, compiled with `-ffp-contract=off`), ORCA (`(distance, index)` ordering), and MCTS are deterministic. Bump version fields on `.bgar` (`replay_format.h`) and `.bgnn` schema changes.
- **Ecosystem rules:** Keep every source file strictly `< 1,000` lines. Edit sibling repos in `../<name>`, never under `build/_deps/`. Dependencies resolve via `cmake/bro_deps.cmake` (siblings track `main`, no sibling commit pins).
