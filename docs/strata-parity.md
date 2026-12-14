# Strata → llama.cpp feature parity inventory

Branch `feat/strata-parity` (fork `rwkeyes/llama.cpp`, based on upstream `b7eeced`, 2026-12-12).
Purpose: track which capabilities that made Strata worth keeping are already in llama.cpp, and what
still has to be ported. Status verified against the source of `tools/server` and the built
`llama-server --help` on boston (Vulkan, AMD RX 7900 XTX).

## Already present upstream (no port needed)

| Strata feature | llama.cpp equivalent | Evidence |
|---|---|---|
| per-request `reasoning_budget_tokens` + `reasoning_budget_message` | present | `tools/server/server-common.cpp:1695-1705` |
| Anthropic `/v1/messages` endpoint | present | `tools/server/server.cpp:219` (`routes.post_anthropic_messages`) |
| conversation/prompt reuse across turns | slot prompt cache | `server-context.cpp:355-389` (`prompt_save`/`prompt_load`), `--cache-reuse` |
| prompt state save/restore | `--slot-save-path` | `llama-server --help` |
| Prometheus telemetry | `/metrics` | `tools/server/server.cpp:200` |
| multi-slot serving | `-np/--parallel N` | `llama-server --help` |
| KV cache quantization / context sizing | `-ctk/-ctv`, `--kv-unified-per-slot` | `llama-server --help` |
| expert offload to CPU RAM | `--n-cpu-moe N`, `-ot/--override-tensor` | `llama-server --help` |
| server-wide thinking cap | `--reasoning-budget N` | `llama-server --help` |

## Genuinely missing (the work)

1. **SSD-backed expert streaming with a VRAM expert cache** for models that exceed VRAM+RAM.
   Strata keeps a ranked expert cache in VRAM (e.g. 10,240 experts = 17.4 GiB on 24 GB) driven by an
   expert profile, pins the PLE table in RAM, and streams misses from disk. llama.cpp has only mmap
   plus `--n-cpu-moe`/`-ot`; a model larger than RAM falls back to OS page cache with no ranking,
   no pinning, and no prefetch. This is the reason Strata was kept.
2. **MTP drafter support for `qwen4exp`** (Strata `--mtp DIR --spec N`, verify windows, suffix/lookup
   drafts). llama.cpp has no MTP path for this architecture, so single-stream Luce ran at ~100 tok/s
   without spec vs Strata's 102.7 tok/s with drafts — small, but the mechanism is absent.
3. **Per-request status/telemetry endpoint** (`/v1/status` with slot/serving detail) — llama.cpp
   exposes only aggregate `/metrics`.

## Measured baselines to hold the port against

- Same weights (Luce IQ4_NL), same GPU (RX 7900 XTX 24 GB), 500 synthetic prompts, budget 300,
  max_tokens 1536: llama.cpp 4-slot 213 tok/s aggregate (309/500 passed) vs Strata 131-136 tok/s
  (313-315/500). Quality is identical across engines; throughput is llama.cpp's advantage.
- The >RAM case has not been benchmarked on llama.cpp yet: it is the target of item 1.
