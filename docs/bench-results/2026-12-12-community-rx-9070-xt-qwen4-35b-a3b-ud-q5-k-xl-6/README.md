# Community benchmark on AMD Radeon RX 9070 XT

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 1 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 9070 XT, 32 GiB VRAM
- CPU: AMD EPYC 7452 32-Core Processor (32 cores, 64 threads); installed RAM: 123.4 GiB; storage: sda     WDC WD2000FYYZ-01UL1B2     sata; sdb     TOSHIBA DT01ACA050         sata; nvme1n1 UMIS RPJTJ128RDE1MWY       nvme; nvme0n1 HUANINFOX PCIe 4.0 SSD 2TB nvme
- OS: Linux 7.0.0-48-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.78, commit not a git checkout; engine 0.1.78
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: Qwen4-35B-A3B-UD-Q5_K_XL
- Context: 1048576 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 1` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 1 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 1 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 1 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 3 | not measured | 95.0 (93.7-115.7) | 0.33 (0.32-0.35) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 1 | 3748.3 (3748.3-3748.3) | not measured | 1.11 (1.11-1.11) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 1 | 4064.0 (4064.0-4064.0) | not measured | 4.00 (4.00-4.00) |
| agent session, follow-up turns | 15595 (15595-15595) at the last turn | see below | up to 64 | 1 | see below | 113.3 (107.9-115.1) | 0.95 (0.58-1.40) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.32 s (0.32-0.32). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1904.4 | 0.32 | 100.3 |
| 1 | 5688 | 559 | 5129 | 3787.2 | 1.396 | 109.6 |
| 2 | 7217 | 5747 | 1470 | 2705.2 | 0.58 | 114.1 |
| 3 | 10501 | 7270 | 3231 | 3279.9 | 1.024 | 115.1 |
| 4 | 12623 | 10555 | 2068 | 2870.2 | 0.759 | 113.3 |
| 5 | 15595 | 12669 | 2926 | 3210.8 | 0.953 | 107.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 19 s.
