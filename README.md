# FixOnce

[![CI](https://github.com/zhangir777/fixonce/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangir777/fixonce/actions/workflows/ci.yml)

Support agents that share one memory. When one agent or one person repairs a fault, every other agent can repair it the next time.

![T-017 solved with a fix that a person taught on T-004](docs/desk.jpg)

In the screenshot, the web agent could not solve T-004, so a person wrote down the repair. Later the phone agent got the same fault in T-017. It found that fix, checked the logs to confirm it, and applied it in 2 steps.

## How it works

1. A ticket arrives by email, phone or web. The agent searches the team memory first.
2. If a known fix matches, the agent runs the one check written in the fix. It applies the repair only if the check confirms it. The same symptom can have different causes.
3. If nothing matches, the agent reads the help center, runs the diagnostic tools and looks for the cause.
4. If the evidence points nowhere, the agent stops and asks a person.
5. A new fix is a draft. It reaches the other agents only after a person approves it.

Memory is a local SQLite file, or [Meko](https://mekodata.ai) if you have a key. The model is any one of Groq or Gemini. Without a key, a rule-based agent runs the same flow.

Stack: Python 3.12, aiohttp, MCP, plain HTML and JavaScript.

## Run

```
uv sync
uv run fixonce serve --offline      # no keys needed, open http://127.0.0.1:8080
```

With a language model:

```
copy .env.example .env              # fill GROQ_API_KEY or GEMINI_API_KEY
uv run fixonce serve
```

With Meko: put `MEKO_API_KEY` into `.env`, then run `uv run fixonce setup` once. It creates a datapack and uploads the help center.

With Docker: `docker build -t fixonce .`, then `docker run -p 8080:8080 fixonce`.

## Benchmark

The same tickets are played twice, with the shared memory and without it. "Repeats" are tickets whose fault already appeared earlier in the run.

**Language model, 8 tickets** (Qwen 3.8 27B on Groq, [full table](docs/benchmark-llm.md)). This is a small sample: 4 faults, each seen twice, played once. Groq's free tier allows 100 requests a day per model, so the full set did not fit.

| | repeats, memory on | repeats, memory off |
|---|---|---|
| tickets | 4 | 4 |
| solved by the agent | 4 | 3 |
| handed to a person | 0 | 1 |
| steps (mean) | 2 | 3.25 |
| tokens (mean) | 2429 | 4218 |

In both benchmarks the approver and the specialist are simulated.

**Rule-based agent, all 34 tickets** ([full table](docs/benchmark-offline.md)). It runs every check before it acts, so the step count shows the most that memory can save.

| | repeats, memory on | repeats, memory off |
|---|---|---|
| tickets | 22 | 22 |
| solved by the agent | 22 | 14 |
| handed to a person | 0 | 8 |
| steps (mean) | 2.05 | 6 |

Memory also has a cost: with it, the agent applied one wrong repair in 34 tickets. The health check caught it. Without memory there were none.

```
uv run fixonce bench --offline      # rule-based agent, all tickets
uv run fixonce bench --faults 4     # language model, 8 tickets
```

## Test

```
uv run pytest -q
```

## Limits

- Parcelly, its tickets and its faults are made up. Four of the twelve faults are missing from the help center on purpose, so only a person can solve them the first time.
- In the benchmark, the person who approves fixes and the person who solves hard tickets are simulated.
- The tests use a fake Meko server. The real service was checked by hand on 25 December 2026 with the rule-based agent: after 12 approved fixes, 33 of 34 tickets reused one, 1 went to a person and 1 wrong action was tried. The fixes in that check were learned from the same set of tickets.
- The repairs act on a simulated product, not on a real system.
- The desk has no login. Run it on your own machine only.

## Hire me

I build AI agents, bots and automations: [Upwork](https://www.upwork.com/freelancers/~012c68804f9b4d4550), [Fiverr](https://www.fiverr.com/akhmetov_zhangi), Telegram [@ZhangirAkhmetov](https://t.me/ZhangirAkhmetov).
