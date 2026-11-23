# Training curricula

A course supplies its goal, a rollout plan and a reward hook through
`curriculum.Course`. The collector calls `plan(stage_name)` before it
starts the worlds. A plan chooses each world's seed and whether to generate
a fresh world or restore a saved one. `prepare_world_start` copies a saved
world into the rollout server directory, leaving the source save intact.

The learner calls `reward(world, episodes, role, cutoff)` after preparing
the recorded episodes and before PPO computes targets. The hook updates the
episodes in place. The optional cutoff is a Unix timestamp. A course that
uses only the existing replay rewards can supply a hook that leaves the
episodes unchanged.

- `iron_pickaxe/` contains the v8 course from `experiment/iron`, including
  its collection, replay and learning code. The course keeps its own
  reward and translates historical `iron_goal` completion records at the
  replay boundary.
- `iron_armor/` and `diamond/` train a full set of iron or diamond armor.
- `navigation/` trains named POI navigation on the surface and underground.
- `food/` trains animal hunting, furnace cooking, foraging and hunger recovery (`food_supply`).

## Iron pickaxe

The course retains the AMD v8 runtime. On a host provisioned for that
experiment, run from the repository root:

```bash
python -m curriculum.iron_pickaxe.cycle runs/<run-directory>
```

The run directory holds `parents/{task,thinking}/checkpoint.json` and the
corresponding `adapter/` directories. The cycle writes its stage outputs
there. `course.py` selects world starts from the existing stone and
underground checkpoint-pool manifests. It also defines the seeds for fresh
worlds. The collector uses the v8 Minecraft server assets and the
`mc-agent-api` backend from `experiment/iron`. Set
`AIMC_MC_AGENT_API_ENTRY` if the installed backend's `src/index.js` is
outside the repository root. The cycle still expects the AMD ROCm/vLLM
runtime and the original model and Interrupt adapter assets.

## Iron and diamond armor

Use the same rollout and PPO cycle with a separate run directory for each course:

```bash
python -m curriculum.iron_pickaxe.cycle runs/iron-armor-run --course iron_armor --eula /path/to/eula.txt
python -m curriculum.iron_pickaxe.cycle runs/diamond-armor-run --course diamond --eula /path/to/eula.txt
```

The two courses use the same AMD model, backend and parent-checkpoint
layout as the iron-pickaxe course. The cycle starts four worlds per stage.
Stages 22 and 23 each cover the four different missing-piece cases.
Stages 24 and 25 combine crafting and material-processing practice with
acquisition starts in naturally generated worlds. The diamond acquisition
starts supply an iron pickaxe. The iron course includes a raw-iron smelting
start and a stone-pickaxe mining start.

An optional `starts.json` in the run directory supplies saved worlds for the
later acquisition slots. Use a `checkpoints` array whose entries contain
`tag`, integer `seed`, and the saved player's offline `username`. The save
defaults to `<tag>/world` relative to the manifest, or specify `source`.
`difficulty` and `kind` label the start. Entries marked `"valid": false`
are skipped. Use saves with the intended equipment and location already
present, for example an iron pickaxe and a surveyed deep cave for diamond.

Starter items are supplied once before any model decision. The harness checks
holdings after actions and ends the world when its inventory and equipment
contain all four distinct pieces at once. The learner credits newly held
pieces, new material progress up to the full recipe cost, and completion.
Inherited items establish the starting baseline. Armor rewards replace
general advancement and tool-success credit for these courses while
retaining error and death costs. Each world stores objective evidence in
`events.jsonl` and attributed rewards in `armor-reward.json`.

## Navigation

```bash
python -m curriculum.iron_pickaxe.cycle runs/navigation-run --course navigation --eula /path/to/eula.txt
```

Each stage has four worlds: a surface record-and-return trip, a named
surface destination among multiple POIs, a named underground destination,
and an underground record-and-return trip via the surface entrance.
Later stages add a second model-recorded surface POI and use a bent tunnel. The owned Minecraft server builds the
practice routes during setup. Task controls all movement during the rollout.

A POI stores an exact name, dimension, and XYZ standing cell. Task can save
the current grounded location with `record_poi`; Thinking and Task can
read the same records with `list_pois`. `navigate_to_poi` resolves the
name to the existing full-XYZ pathfinder. Points are scoped to one rollout.
To produce a new location for an existing place, record a new name.

The course records each of the requested save, intermediate arrival,
and final arrival once. Final arrival requires a live, grounded player in
the recorded dimension and within 1.5 blocks of the standing point, with
a vertical error of at most one block. A return trip first has to reach the
designated intermediate POI. Objective observations go to `events.jsonl`;
PPO reward attribution goes to `navigation-reward.json`.

The collection-only A100 evaluation of the AMD v8 final actors is a separate
entry point. Put the verified v13 Task and v12 Thinking checkpoints plus the
paired Interrupt adapter under the selected run directory's `checkpoints/`,
then invoke:

```bash
python -m curriculum.iron_armor.evaluate runs/iron-armor-a100-fresh-20261123 --eula /path/to/eula.txt
```

This runs four fresh Survival worlds in parallel with empty inventories and
a 25-minute limit per world. Use a provisioned A100 host with the two pinned
base models, vLLM, the Java assets, and the `mc-agent-api` dependencies.
Checkpoints and rollout outputs live in the run directory.

## Food

```bash
python -m curriculum run food runs/food-run --eula /path/to/eula.txt
```

Stages 22–23 practice cooking raw meat, crafting bread under hunger, and
hunting nearby animals (`skill_hunt_food` + furnace `smelt` / `skill_safe_camp`).
Stages 24–25 add natural survival foraging worlds and support optional saved
worlds via `starts.json`. Objective evidence is recorded to `events.jsonl` and
PPO reward attribution to `food-reward.json`.

## Unified Curriculum Manager

All scenario courses (`iron_pickaxe`, `food`, `iron_armor`, `diamond`,
`navigation`) as well as standalone RL trainers (`interrupt_combat`,
`survival_alternating`) are managed through a single CLI:

```bash
# List all registered scenarios and backends
python -m curriculum list

# Preview stage world plans & verify zero blind-seed leakage
python -m curriculum plan food --all-stages

# Launch (or dry-run) any single scenario
python -m curriculum run iron_armor runs/iron-armor-run --eula /path/to/eula.txt --dry-run

# Run or validate a multi-scenario progression schedule with automatic checkpoint handoff
python -m curriculum pipeline curriculum/schedules/default-survival-progression.json runs/curriculum-prog --dry-run
```

## Shared Engine & Runtime Config

All rollout collection, episode replay preparation, and PPO updates live in the
course-agnostic `curriculum/engine/` package (`cycle.py`, `collect.py`,
`learn.py`, `runtime.py`). Machine-specific paths, model directories, vLLM
ports, GPU memory fractions, and stage lists are configured via
`RuntimeConfig` (`--runtime <file.json>` or `AIMC_*` environment variables,
see `curriculum/engine/runtime.example.json`) instead of being hardcoded in
scenario scripts.

## Mixed-Course Anti-Forgetting Training (`mix:...`)

Any combination of cycle courses can be mixed in one PPO stage so new skills
can be trained alongside regression worlds from earlier mastered courses:

```bash
# 3 iron_armor worlds + 1 iron_pickaxe regression world per stage
python -m curriculum plan mix:iron_armor=3,iron_pickaxe=1 --stage 22-thinking
python -m curriculum run mix:iron_armor=3,iron_pickaxe=1 runs/armor-mix --eula /path/to/eula.txt --runtime curriculum/engine/runtime.example.json
```
