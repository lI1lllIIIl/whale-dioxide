# AIMC Competition Final Deployment Configuration (2026-12-05)

This document summarizes the final production configuration used in the official 8-hour AIMC Minecraft survival competition (`merged/wave45-v16r3-dual-interrupt`).

## Architecture Overview

1. **Dual-Mode 9B LoRA Planner & Executor (`Qwen3.5-9B`)**
   - Served via vLLM OpenAI-compatible API (`--gpu-memory-utilization 0.72` on a 48 GiB GPU to leave ~13 GiB headroom for the co-located 0.8B PPO interrupt model).
   - LoRA adapters: `hybrid-thinking` and `hybrid-task`.
   - Configured in `configs/harness/hybrid-dual.json` with `curriculum/diamond_boots/prompt.txt`.

2. **Real-Time 5 Hz Combat Interrupt Bridge (`Qwen3.5-0.8B` Dual-Checkpoint PPO)**
   - Server: `scripts/experiments/tick_interrupt/serve.py` hosting two PPO checkpoints simultaneously on GPU 0 (TCP port `19612`):
     - Base checkpoint (unarmed/no-shield survival & evasion)
     - Combat checkpoint (sword + off-hand shield combat)
   - Client adapter: `harness/official_interrupt.py` (opt-in via `AIMC_OFFICIAL_INTERRUPT_ENDPOINT=127.0.0.1:19612`), translating PPO actions into official `mc-agent-api` calls (`/control`, `/look`, `/posture {"shield": true}`, `/attack`, `/equip`, `/eat`) with automatic fallback to `skill_escape_and_heal`.

3. **Anti-Xray Compliant Fast Observation**
   - `AIMC_FAST_SECTION_LOCAL_MAP=1` uses official `/get_section` + parallel read-only `_observe()` (`harness/game.py`), reducing observation latency to ~10 ms median over WAN without any ore-scanning `/get_block` calls.

4. **Production Harness Hardening (Waves 1-45 + Live Match Fixes)**
   - Off-hand shield defense via `/look` + `/posture {"shield": true}` (fixing `/use_item` `missing_item` for slot 45).
   - 3-tier zero-pickaxe underground escape isolated from `InterruptManager`.
   - Mountain-ceiling breakout above `Y=64` (`_has_solid_ceiling` up to `Y=112`) and buried underground cave-water staircase yo-yo elimination.
   - Automatic `stone_pickaxe` crafting (`_ensure_disposable_dig_pickaxe`) to preserve `diamond_pickaxe` durability strictly for obsidian.
   - Sealed 1x1 sunken-pit water caching (`_dig_1x1_safe_pit`) with 3-block away-from-lava alcove digging to unlock `story/lava_bucket` without extinguishing lava.
   - Neutral non-adjacent enderman (`>3.0m`) filtering and low-HP (`>=4.0`) sealed-corridor rock breakout.

## Reproducing the Stack

### 1. Start 9B vLLM Server (GPU 0, port 19611)
```bash
vllm serve <BASE_QWEN3_5_9B_PATH> \
  --host 127.0.0.1 --port 19611 \
  --gpu-memory-utilization 0.72 \
  --enable-lora \
  --lora-modules hybrid-thinking=<THINKING_LORA_PATH> hybrid-task=<TASK_LORA_PATH>
```

### 2. Start 0.8B Dual-Checkpoint PPO Interrupt Server (GPU 0, port 19612)
```bash
source scripts/env.sh
"$AIMC_PYTHON" -u -m scripts.experiments.tick_interrupt.serve \
  --host 127.0.0.1 --port 19612 \
  --base-model models/Qwen3.5-0.8B \
  --checkpoint <BASE_SURVIVAL_CHECKPOINT_PT> \
  --combat-checkpoint <COMBAT_SHIELD_CHECKPOINT_PT>
```

### 3. Start Continuous Competition Runner
```bash
export AIMC_FAST_SECTION_LOCAL_MAP=1
export AIMC_OFFICIAL_INTERRUPT_ENDPOINT=127.0.0.1:19612
python3 -u scripts/competition/run_competition.py \
  --run-dir runs/competition-live \
  --api-url https://apiin.nmo.net.cn/api/v1 \
  --vllm-url http://127.0.0.1:19611 \
  --token-file /path/to/your_api_token \
  --username <YOUR_BOT_USERNAME> \
  --episode-minutes 600
```

## Verification Summary

- Core harness & wave unit tests: **256 / 256 PASS** (`python3 -m unittest tests/test_*.py`).
- Live official match scored advancements achieved (**11 scored / 15 total**):
  `story/mine_stone`, `story/upgrade_tools`, `story/smelt_iron`, `story/iron_tools`,
  `story/obtain_armor`, `story/mine_diamond`, `story/shiny_gear`, `adventure/kill_a_mob`,
  `story/form_obsidian`, `story/enter_the_nether`, `story/lava_bucket`.
