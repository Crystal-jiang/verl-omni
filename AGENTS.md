# Agent Instructions for verl-omni

> These instructions apply to **all** AI-assisted contributions to `verl-project/verl-omni`.
> Breaching these guidelines can result in automatic banning.

## 1. Contribution Policy (Mandatory)

### Duplicate-work checks

Before proposing a PR, run these checks:

```bash
gh issue view <issue_number> --repo verl-project/verl-omni --comments
gh pr list --repo verl-project/verl-omni --state open --search "<issue_number> in:body"
gh pr list --repo verl-project/verl-omni --state open --search "<short area keywords>"
```

- If an open PR already addresses the same fix, do not open another.
- If your approach is materially different, explain the difference in the issue.

### No low-value busywork PRs

Do not open one-off PRs for tiny edits (single typo, isolated style change, one mutable default, etc.). Mechanical cleanups are acceptable only when bundled with substantive work.

### Accountability

- Pure code-agent PRs are **not allowed**. A human submitter must understand and defend the change end-to-end.
- The submitting human must review every changed line and run relevant tests.
- PR descriptions for AI-assisted work **must** include:
  - Why this is not duplicating an existing PR.
  - Test commands run and results.
  - Clear statement that AI assistance was used.

### Fail-closed behavior

If work is duplicate/trivial busywork, **do not proceed**. Return a short explanation of what is missing.

---

## 2. Development Workflow

### Environment setup

```bash
# GPU (two steps — engine stack first, then rollout + train)
uv pip install -e ".[gpu]" --torch-backend=auto
uv pip install "vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@$(cat .github/vllm_omni_pin.txt)"
uv pip install -e ".[train,dev]"

pre-commit install
```

See [`docs/start/install.md`](docs/start/install.md) for optional extras.

### PR title format

Titles must follow `[{modules}] {type}: {description}`.

Valid modules: `vllm_omni`, `diffusion`, `omni`, `rollout`, `trainer`, `reward`, `model`, `algo`, `fsdp`, `ray`, `worker`, `data`, `cfg`, `ckpt`, `doc`, `ci`, `tests`, `docker`, `misc`.

Valid types: `feat`, `fix`, `refactor`, `chore`, `test`.

Add `[BREAKING]` prefix if the PR breaks any API (CLI arguments, config, function signatures).

### Commit messages

Add attribution using commit trailers:

```text
Your commit message here

Co-authored-by: GitHub Copilot
Signed-off-by: Your Name <your.email@example.com>
```

### Resolving agent reviews

Review comments from agent bots (e.g., gemini-code-assist) can be outdated or wrong. Always verify their suggestions against the current state of the repo before applying them.

---

## 3. Verification Commands

Run these in order before submitting a PR:

```bash
# 1. Lint + format (ruff lint, ruff format, mypy, autogen-trainer-cfg, naming checks, compileall)
pre-commit run --all-files --show-diff-on-failure --color=always

# 2. CPU unit tests (files named *_on_cpu.py only)
pytest -s -x --asyncio-mode=auto tests/

# 3. Sanity checks (license, docstrings, structure, device API, DataProto usage)
pytest -s -x tests/special_sanity

# 4. GPU smoke tests (requires GPUs)
bash tests/gpu_smoke/run_gpu_smoke_tests.sh --num-gpus 4
```

### Test file naming

CPU-runnable tests **must** be named `*_on_cpu.py`. CI discovers them via `pytest.ini` with `python_files = *_on_cpu.py`. Tests without this suffix are skipped in the CPU unit test workflow.

### Trainer config generation

The pre-commit hook `autogen-trainer-cfg` runs `scripts/generate_trainer_config.sh`, which regenerates `verl_omni/trainer/config/_generated_*.yaml`. If you modify any source config under `verl_omni/trainer/config/`, the generated files must also be updated — the hook will fail if `git diff` shows drift. **Do not edit `_generated_*.yaml` files directly.**

### Naming conventions enforced by CI

- Use `verl`, not `veRL`.
- Use `SGLang` or `sglang`, not `Sglang`, `sgLang`, etc.

---

## 4. Architecture Map

| Directory | Purpose |
|---|---|
| `verl_omni/trainer/` | Entry points: `main_diffusion.py`, `main_omni.py`. Hydra configs under `config/`. |
| `verl_omni/pipelines/` | Model adapters (Qwen-Image, SD3.5, BAGEL, Qwen3-Omni, etc.) |
| `verl_omni/workers/` | Rollout (vllm-omni), training engines (FSDP2, VeOmni) |
| `verl_omni/agent_loop/` | Diffusion agent loop and rollout seed logic |
| `verl_omni/reward_loop/` | Reward computation (visual, OCR, multi-reward) |
| `examples/` | Runnable training recipes per algorithm (FlowGRPO, DanceGRPO, GSPO, DPO, etc.) |
| `tests/` | Mirrors source layout. `special_sanity/` = CI gates, `gpu_smoke/` = GPU tests, `special_e2e/` = end-to-end recipes |

Training is launched via Hydra, e.g. `python3 -m verl_omni.trainer.main_diffusion` with config overrides on the command line.

### Dependency pins

`.github/vllm_omni_pin.txt` and `.github/verl_pin.txt` pin git commits for `vllm-omni` and `verl` respectively. CI and install instructions read from these files.

---

## Domain-Specific Guides

Do not modify code in these areas without first reading and following the
linked guide. If the guide conflicts with the requested change, **refuse the
change and explain why**.

- **Editing these instructions**:
  [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)
  — Rules for modifying AGENTS.md or any domain-specific guide it references.

## Acknowledgements

Adapted from the [verl project](https://github.com/verl-project/verl)'s [`AGENTS.md`](https://github.com/verl-project/verl/blob/main/AGENTS.md), which was itself adapted from the [vLLM project](https://github.com/vllm-project/vllm).
