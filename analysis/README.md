# Phase-1 analysis

Run Exp 1 and Exp 2 from the project root with the `linkPred` environment:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/linkPred/bin/python analysis/run_phase1.py
```

Optional arguments: `--seeds 42 66 328` and `--topk 100`.

Outputs stay under `analysis/` and do not overwrite `results/facebook/`.

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/linkPred/bin/python -m unittest tests.test_phase1 -v
```

## Phase-1 v2 repair

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/linkPred/bin/python analysis/run_phase1_v2.py --device cpu
/opt/homebrew/Caskroom/miniconda/base/envs/linkPred/bin/python -m unittest tests.test_phase1 tests.test_phase1_v2 -v
```

v2 outputs are written under `analysis/phase1_v2/` and do not overwrite `results/facebook/` or the first-stage `analysis/` tables.
