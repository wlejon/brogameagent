# brogameagent Reference

Technical reference for brogameagent's subsystems, build options, navigation,
avoidance, combat simulation, ExIt training loop, CLI tools, binary formats,
and test suites.

## Subsystems

### Movement

- `NavGrid`: 2D A\* with path smoothing, grid LOS checks, and `NavGrid::flowField`
  (weighted Dijkstra integration/flow fields over stored or override cell costs).
- `HexNav` (`hex_nav.h`): weighted A\* / Dijkstra and distance/flow fields over
  pointy-top odd-r hex grids using embedder-authored step-cost and clearance
  tables, with exact deterministic tie-break ordering.
- `NavMesh`: Recast-baked polygon navmesh supporting slopes, bridges,
  multi-level interiors, off-mesh links, and runtime dynamic obstacles.
- `steering`: `seek`, `arrive`, `flee`, `pursue`, `evade`, `followPath`.
- `AvoidanceSim`: 2D ORCA with priorities, layer/mask filtering, and elevation
  filtering.
- `perception`: LOS, FOV, aim, and lead-aim.

### Planners

- Single-hero `Mcts`
- Simultaneous-move `DecoupledMcts`
- Cooperative `TeamMcts`
- Hierarchical `TacticMcts` / `LayeredPlanner`
- Options-based `OptionMcts` / `TeamOptionMcts`
- Role-based `Commander`
- Partial-observability `InfoSetMcts` (with `Belief` / `Observability`)
- `root_parallel_search`
- Domain-agnostic `GenericMcts<State, Action>`
- Tree-of-Thought MCTS reasoning (`tot_reasoning.h`: `makeTotEnv`,
  `searchTreeOfThoughts`)

### Neural Circuits

Eager, autograd-free layers with hand-coded backward passes:

- Primitives: `Linear`, `Relu`, `Tanh`, `LayerNorm`, `Embedding`, `GRUCell`
- Attention & sets: `MultiHeadAttention`, `TransformerBlock`,
  `TransformerEncoder`, `SetTransformerEncoder`, `DeepSetsEncoder`
- Composed modules: `DeepSetsAutoencoder`, `ForwardModelHead`, `EnsembleNet`,
  and factored / categorical / distributional heads
- Prebuilt nets: `SingleHeroNet` (DeepSets, ~14K params), `SingleHeroNetST`
  (set-transformer), `SingleHeroNetTX` (per-stream transformer, also a
  `learn::BatchedNet`), and `PolicyValueNet`

### Learning

- `ExItTrainer` consumes MCTS-derived policy/value targets and hot-swaps
  weights through a `WeightsHandle` so the game never pauses for training.
- `GenericExItTrainer` + `GenericReplayBuffer` provide the same loop for non-combat
  tasks.
- `BatchedInferenceServer` lets many search threads share one forward pass.
- Additional primitives: `gumbel_improved_policy`, `GumbelNoisePrior`,
  contrastive losses, and a `ForwardModelHead` skeleton for MuZero-shaped
  extensions.

### Substrates

- Deterministic MOBA-style combat sim: snapshot/restore, projectiles,
  abilities, and `.bgar` replays.
- Domain-neutral tile-grid harness (`grid/`): best-crop curriculum, failure
  tape, BC ingest, observation window, frame stack, and reward shaping.
- New substrates plug in via `mcts::IEvaluator` / `IPrior` or `GenericMcts`;
  nothing in the planner or learning stack is combat-specific.

## Build and Dependencies

A plain clone is all it takes. Every sibling dependency (`bromath`,
`brotensor`, and `bronze` with `brass`) is declared via `bro_dependency()`
(`cmake/bro_deps.cmake`) and resolves in the ecosystem order:

1. An existing target wins (`bro` adds them first).
2. A working tree beside this one (`../bromath`, `../brotensor`, `../bronze`,
   ...). Override any dependency with `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`.
3. The head of its `main` branch, fetched at configure.

`bronze` and `brass` compile inside this build tree because the JavaScript
binding (`src/api/`, `brogameagent_api`, exposed as `bro.ai.game`) must be
compiled against the same `bronze` as the program that loads it. Pass
`-DBROGAMEAGENT_ENABLE_API=OFF` to skip the binding.

### CMake Options

| Option | Default | Effect |
|---|---|---|
| `BROGAMEAGENT_WITH_NN` | `ON` | Build `nn/`, `learn/`, and `grid/harness.cpp` (`BROGAMEAGENT_HAS_NN=1`), the only users of `brotensor`. `OFF` drops that dependency entirely. Forced `ON` by any GPU option (`CUDA`, `METAL`, `VULKAN`). |
| `BROGAMEAGENT_WITH_CUDA` / `_METAL` | `OFF` | GPU dispatch through brotensor. Mutually exclusive. |
| `BROGAMEAGENT_WITH_VULKAN` | `OFF` | Vulkan dispatch through brotensor, beside either of the above. The AMD GPU path. |
| `BROGAMEAGENT_WITH_NAVMESH` | `ON` standalone, `OFF` as a subdirectory | Polygon `NavMesh` via `recastnavigation`. |
| `BROGAMEAGENT_ENABLE_API` | `ON` | Build `brogameagent_api` (`bro.ai.game`) via `bronze` and `brass`. |
| `BROGAMEAGENT_INSTALL` | top-level | Generate CMake install and package-config export targets. |
| `BROGAMEAGENT_TOOLS` / `_EXAMPLES` / `_TESTS` | top-level (`_TESTS` `ON`) | CLI tools, examples, test binaries. |

### Optional Recast NavMesh

`recastnavigation` is the only external dependency. Standalone builds turn it on
but soft-disable (with a `STATUS` message) when `find_package(recastnavigation)`
comes up empty, so consumers without vcpkg still build:

```sh
vcpkg install recastnavigation
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
```

When enabled the library defines `BROGAMEAGENT_HAS_NAVMESH=1` on its interface.
`nav_mesh.h` exposes no Recast/Detour types, so it ships either way; only the
implementation gates.

### Build Outputs

The build produces the static library, tests, `replay_query`, `mcts_bench`, the
NN CLIs (`nn_check`, `nn_train_value`, `nn_exit`, `nn_pretrain_ae`, plus
`nn_pretrain_ae_gpu` / `nn_exit_gpu` on GPU builds), and the examples under
`examples/` (see [examples/README.md](../examples/README.md)).

## Navigation

`NavGrid(minX, minZ, maxX, maxZ, cellSize)` rasterizes padded AABB obstacles
into walkable cells, runs 8-directional A\*, and smooths the result with LOS
checks. `obstacles()` returns the raw boxes so the same walls can be bridged
into `World::addAvoidanceObstacle`, keeping ORCA consistent with what A\* paths
around.

`NavMesh` is the 3D counterpart for worlds a flat grid cannot represent.
`bake()` takes a y-up triangle soup (CCW from above); Detour answers `findPath`
(funnel-straightened), `nearestPoint`, `raycast`, and seeded `randomPoint`.
Recast/Detour stay behind a pimpl. Two bake modes:

- **Static**: one Detour tile. Supports the detail mesh, `saveTo()` /
  `loadFrom()` (cache the bake; it is the expensive part), and bake-time
  off-mesh links (jumps, drops, ladders, teleporters; the Godot
  `NavigationLink` analog). Paths mark link takeoffs with
  `NavMeshPath::kLinkStart` so followers can play an animation.
- **Dynamic-obstacle**: tiled bake via `dtTileCache`. `addObstacle` (cylinder),
  `addBoxObstacle` (axis-aligned or Y-rotated), and `removeObstacle` queue
  changes; `update()` rebuilds one touched tile per call and `generation()`
  bumps when the surface settles so followers know to re-plan. Trades away the
  detail mesh, serialization, and off-mesh links.

Both clamp an unreachable goal to the closest reachable point rather than
failing; the `findPathEx` variants report `partial` and accept
`requireFullPath=true` for hard-fail semantics.

## Local Avoidance

`AvoidanceSim` implements ORCA (van den Berg, Guy, Lin & Manocha) in the XZ
plane: one half-plane per neighbor and obstacle segment, then a small 2D LP for
the admissible velocity closest to the preferred one, falling back to a 3D LP
that minimizes the worst violation in dense crowds. Obstacle constraints are
never relaxed. Per-agent knobs beyond radius, speed, and horizons:

- **`priority`** (`0..1`): how avoidance effort splits across a pair. The
  lower-priority agent corrects more; shares sum to 1, preserving ORCA's
  reciprocal guarantee, and equal priorities reproduce the plain 50/50 solver
  bit-for-bit.
- **`layers` / `mask`**: A avoids B only when `(A.mask & B.layers) != 0`,
  filtered during neighbor gathering, so avoidance is per-side.
- **`height` + `setElevation`**: non-overlapping vertical spans are ignored, so
  bridge traffic does not dodge tunnel traffic. The solve stays 2D.
- **`setResponsive(false)`**: still avoided by everyone else, never solved
  itself; for units keeping scripted movement.

Deterministic: identical inputs give bit-identical velocities.
`World::setAvoidanceEnabled(true)` inserts the filter between an agent's desired
velocity and integration.

## Combat Sim

A `World` holds `Agent*`s, obstacles, projectiles, registered abilities, an
event log, and a deterministic `mt19937_64`. Each `Agent` owns a `Unit` (HP,
mana, cooldowns, ability slots), position/velocity, and an aim yaw/pitch
decoupled from movement yaw. Agents drive either scripted (`setTarget` +
`update`, A\*-pathed seek-arrive) or by policy (`applyAction`, continuous
control with accel/turn-rate clamps).

- **Observation / mask / reward**: `observation::build` (self block, K enemies,
  K allies, nearest-first, egocentric), `action_mask::build` (attack + ability
  legality, aligned to the observation's slot order), `RewardTracker::consume`
  (damage dealt/taken, kills, deaths, distance, from the event log).
- **Combat**: `resolveAttack`, `resolveAbility`, `spawnProjectile` (`Single` /
  `Pierce` / `AoE`, optional homing).
- **Capabilities**: a `Capability` is one tool an agent can invoke (`MoveTo`,
  `LaneWalk`, `BasicAttack`, `CastAbility`, `Flee`, `Hold` ship built in) with
  `gate` / `start` / `advance` / `cancel`; a `CapabilitySet` is the per-agent
  bag; a `Policy` picks which to start each think tick (see
  `examples/13_capabilities_demo.cpp`).
- **Snapshot / restore**: `World::snapshot()` / `restore()` captures all
  resettable state, enabling fork-N-futures planning; `VecSimulation` steps N
  independent worlds for batched rollouts.
- **Recorder**: streaming `.bgar` writer; `recordFrame` per tick auto-slices
  the event log into per-frame deltas. On close it appends a frame index and
  footer so readers random-access any frame in O(1).

## ExIt Loop

MCTS is the expert, the net is the apprentice. Each iteration generates episodes
with the current net as prior + evaluator, captures `(obs, mask, π̂, discounted
return)` from the search tree via `learn::SearchTrace`, trains on the replay
buffer, evaluates against a frozen opponent, and publishes weights through
`WeightsHandle`. The tree's visit distribution is the policy target; the
eventual return is the value target. `tools/nn_exit.cpp` is the end-to-end
implementation.

Key design choices:

- Policies are **factored** (`MoveDir × AttackSlot × AbilitySlot`), not a flat
  joint softmax.
- Legal-action masking is built into both forward and backward passes, so
  the trainer never post-filters.
- Every circuit hand-codes its own backward pass, so the whole stack
  single-steps in a debugger.

## CLI Tools

```sh
replay_query   info|roster|frame|step|agent|events|dps|dump <file.bgar>
mcts_bench     duel|team [--episodes N --iterations M --budget-ms T ...]
nn_check       [--verbose]                                  # finite-diff gradient checks
nn_train_value [--episodes N --steps S --out F.bgnn ...]
nn_exit        [--iters K --episodes N --eval E --out-prefix P ...]
nn_pretrain_ae --out F.bgnn [--epochs N --batch B ...]
```

GPU builds (`BROGAMEAGENT_WITH_CUDA`, `_METAL`, or `_VULKAN`) also build
`nn_pretrain_ae_gpu` and `nn_exit_gpu`. All tools emit TSV on stdout for piping
into `awk`, `csvkit`, `pandas`, etc.

## File Formats

Both formats are packed-POD, little-endian, with magic + version headers;
include the headers directly so schema changes fail at compile time:

- **`.bgar`** replays (`replay_format.h`): file header, roster, stream of frames
  (agent states, projectiles, damage events), then frame index and 16-byte
  footer.
- **`.bgnn`** weights: magic, version, then `rows`/`cols`/`float[]` per weight
  tensor in net save order. `WeightsHandle` publishes these atomically;
  `NeuralEvaluator` / `NeuralPrior` reload when the version advances.

## Tests & CI

- `tests/test_main.cpp`: nav grid, steering, perception, agent integration and
  clamps, combat and projectiles, snapshot/restore, observation and mask layout,
  `Simulation` / `VecSimulation` determinism, `Mcts` semantics (legal actions,
  side-effect freedom, time budget, `advance_root` reuse), and recorder/reader
  round-trip.
- Core-only suites (build with `BROGAMEAGENT_WITH_NN=OFF`):
  - `brogameagent_avoidance_test`: ORCA solver + `World` integration (crossing
    crowds, priorities, layers, elevation, obstacles, determinism).
  - `brogameagent_hex_nav_test`: weighted hex-grid A\*/Dijkstra, clearance,
    fields, and components against a linear-scan reference.
  - `brogameagent_nav_grid_field_test`: `NavGrid::flowField` and stored cell
    costs.
  - `brogameagent_replay_reader_test`: `.bgar` and generic grid replay readers
    against corrupt counts and offsets.
  - `brogameagent_simulation_test`: `Simulation` `addPolicy` / `removePolicy`
    reentrancy during `step()`.
  - `test_tot_reasoning`: Tree-of-Thought MCTS reasoning (`tot_reasoning.h`).
  - `brogameagent_adversarial_test`: adversarial, fuzz, and concurrency regression tests (core + optional NN).
  - `brogameagent_nav_mesh_test`: bake, slopes, stacked levels, off-mesh links,
    queries, save/load, dynamic obstacles (gated on `BROGAMEAGENT_WITH_NAVMESH`).
- NN-side suites: `brogameagent_test` (`test_main.cpp` + subsystem TUs),
  `nn_check` (finite-difference gradient checks against every circuit's analytic
  backward, non-zero exit on failure), `brogameagent_transformer_test`,
  `brogameagent_adam_test`, and `brogameagent_single_hero_net_tx_test`.
- GPU & API suites: `tests/gpu/` exercises per-layer host↔device migration and
  the batched inference / MCTS server paths (op-level CPU↔GPU parity is tested
  in `brotensor`). `brogameagent_test_api`, `brogameagent_test_api_restored`,
  `brogameagent_test_api_cycles`, and `brogameagent_test_api_gate` (plus their
  `_gcstress` variants under `BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1`) exercise
  the JavaScript binding.

CI builds and tests the default CPU configuration on a plain clone across Linux
(GCC and Clang), Windows (MSVC), and macOS (arm64), reporting coverage of
`include/brogameagent/` and `src/` in each run's summary. GPU paths are tested
on hardware.
