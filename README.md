# llm-train-demo

`llm-train-demo` is a minimal training-engineering starter for interns who need
to learn how a real training repo is wired before touching a large internal
framework.

It focuses on four ideas:

1. One clear entrypoint
2. One readable config file
3. Structured logs and checkpoints
4. The smallest possible path from single-process training to DDP

## Repo Map

```text
configs/     runnable config files
scripts/     shell wrappers
src/         python package
tests/       smoke tests
```

## Quick Start

Create an env and install the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run a local smoke job:

```bash
bash scripts/train.sh
```

Run with `torchrun` on one machine:

```bash
torchrun --standalone --nproc_per_node 2 -m train_demo.train --cfg configs/base.yaml
```

## What This Demo Teaches

- how configs enter the training loop
- where logs and checkpoints go
- how rank-aware logging works
- how a shell wrapper stays thin
- why you debug the wrapper first, then the python entrypoint

## Expected Outputs

After a successful run, you should see:

- `runs/base/train.log`
- `runs/base/metrics.json`
- `runs/base/model.pt`

## Suggested Learning Path

1. Read `scripts/train.sh`
2. Read `configs/base.yaml`
3. Read `src/train_demo/train.py`
4. Run the job once
5. Change one config value and re-run
