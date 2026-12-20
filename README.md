# ml-hygiene

A zero-dependency linter for machine-learning projects. It finds reproducibility problems, data leakage and repository hygiene issues before they cost you a week of confusing results.

- One file (`mlhygiene.py`), Python standard library only, Python 3.8+.
- Runs on Python files, Jupyter notebooks, requirements files, `.gitignore`, and the git-tracked file list.
- 13 checks, each with an id, a severity, `file:line` and a one-line fix.
- Text or JSON output, a 0-100 hygiene score, and CI-friendly exit codes.

## Install

There is nothing to install. Copy `mlhygiene.py` into your project (or anywhere), or clone the repo:

```bash
git clone https://github.com/algebrainx/ml-hygiene.git
python ml-hygiene/mlhygiene.py path/to/your/project
```

## Example

```text
$ python mlhygiene.py .
ml-hygiene 0.1.0 - scanned 4 file(s) in /work/churn-model

notebooks/eda.ipynb:1  warn   MLH-009  1 code cell(s) with committed outputs
    fix: Clear outputs before committing: jupyter nbconvert --clear-output --inplace or nbstripout.
requirements.txt:1  warn   MLH-007  2 unpinned ML package(s) and no lockfile: torch, numpy
    fix: Pin with == (pip freeze / pip-compile) or commit a lockfile (uv.lock, poetry.lock, ...).
src/logging_setup.py:2  error  MLH-012  hard-coded secret 7f3a***5b
    fix: Rotate the key, remove it from history, and read it from an environment variable.
src/train.py:1  warn   MLH-001  project imports 'numpy' but never sets a random seed
    fix: Seed once at startup: random.seed, np.random.seed, torch.manual_seed (or a set_seed helper).
src/train.py:13  error  MLH-003  fit_transform before train_test_split on line 14 (data leakage)
    fix: Split first, then fit transformers on the training part only (or use a Pipeline).
src/train.py:14  warn   MLH-002  train_test_split() called without random_state
    fix: Pass random_state=<int> so splits and models are reproducible.
src/train.py:17  info   MLH-006  hard-coded CUDA device without availability check
    fix: Use device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') and .to(device).
src/train.py:21  error  MLH-004  torch.load without weights_only=True
    fix: Use torch.load(..., weights_only=True) or safetensors; never unpickle untrusted files.

3 error(s), 9 warning(s), 2 info
hygiene score: 8/100
```

(Output shortened here; the real run lists every finding.)

## Usage

```text
python mlhygiene.py [path] [--format text|json] [--fail-on error|warn|none] [--exclude GLOB] [--ignore IDS] [--select IDS]
python mlhygiene.py --files FILE [FILE ...]
```

| Option | Meaning |
| --- | --- |
| `path` | Project directory or a single file. Default: `.` |
| `--format text\|json` | Human-readable report (default) or machine-readable JSON. |
| `--fail-on error\|warn\|none` | Exit 1 if a finding of this severity or higher exists. Default `error`. `info` never fails. |
| `--exclude GLOB` | Skip matching paths (repeatable), e.g. `--exclude "legacy/*"`. |
| `--files` | Treat the arguments as a list of files and check only those (no project-level checks). Used by the pre-commit hook. |
| `--ignore IDS` | Drop these check ids from the report and the exit code, e.g. `--ignore MLH-005,MLH-008` (repeatable, case-insensitive). |
| `--select IDS` | Report only these check ids. |
| `--list-checks` | Print all check ids and exit. |

Exit codes: `0` ok, `1` findings at or above `--fail-on`, `2` bad path.

File selection: if the path is inside a git repository, `git ls-files` (tracked plus untracked-not-ignored) is used. Otherwise the tree is walked, skipping `.git`, `node_modules`, `venv`, `.venv`, `__pycache__`, `dist`, `build` and similar. Put extra globs, one per line, into a `.mlhygieneignore` file at the project root.

Suppress a finding on a single line with a trailing comment:

```python
model = KMeans(n_clusters=3)  # mlhygiene:ignore
model = KMeans(n_clusters=3)  # mlhygiene:ignore MLH-002
```

## Checks

| Id | Severity | What it finds |
| --- | --- | --- |
| MLH-001 | warn | Project imports torch/numpy/sklearn/tensorflow/random but never sets a seed. |
| MLH-002 | warn | `train_test_split`, shuffled `KFold`, `ShuffleSplit`, `RandomForest*`, `KMeans`, ... without `random_state`. |
| MLH-003 | error | Leakage: a scaler/encoder/imputer/PCA/vectorizer is fit before the first `train_test_split`, or `fit_transform` is called on a test/validation variable. Also on notebook code cells. |
| MLH-004 | error | `torch.load` without `weights_only=True`, `pickle.load(s)`, `joblib.load`, `dill`/`cloudpickle` loads. |
| MLH-005 | warn | Hard-coded absolute paths (`C:\Users`, `/home/<user>`, `/Users/<user>`). |
| MLH-006 | info | Hard-coded `.cuda()` / `.to("cuda")` with no availability check in the file. |
| MLH-007 | warn | Unpinned ML packages in `requirements*.txt` and no lockfile. |
| MLH-008 | info | No Python version pinned (ML projects only). |
| MLH-009 | warn | Notebook has committed outputs, execution counts set, or is larger than 1 MB. |
| MLH-010 | warn / error | Large or model-like binary tracked in git without LFS or DVC (error above 50 MB). |
| MLH-011 | warn | `.gitignore` lacks `data/`, `checkpoints/`, `wandb/`, `mlruns/`, `*.ckpt`, `.ipynb_checkpoints` (ML projects only). |
| MLH-012 | error | Hard-coded W&B / Hugging Face / OpenAI-style keys and tokens. Values are masked in the report. |
| MLH-013 | warn | File runs `optimizer.step()` with torch but never calls `model.eval`, `no_grad` or `inference_mode`. |

Score: `100 - (15 per error + 5 per warning + 1 per info)`, floored at 0.

## pre-commit

The repo ships a [pre-commit](https://pre-commit.com) hook (`.pre-commit-hooks.yaml`, id `ml-hygiene`). Add it to your `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/algebrainx/ml-hygiene
    rev: main   # pin a tag or commit SHA in real use
    hooks:
      - id: ml-hygiene
        # args: [--fail-on, warn]
```

pre-commit installs the tool into its own environment (the repo has a minimal `pyproject.toml` exposing the `mlhygiene` command) and calls `mlhygiene --files <staged files>`. In `--files` mode only the listed files get the per-file checks (pickle, secrets, leakage, notebooks, requirements ...) and project-level checks (missing seed, `.gitignore`, Python version, large tracked files) are skipped, because a handful of staged files cannot answer them. Run those with `python mlhygiene.py .` in CI. `.mlhygieneignore` and `--exclude` still apply. Verified with `pre-commit try-repo`.

## CI usage

GitHub Actions:

```yaml
- uses: actions/checkout@v4
- uses: actions/setup-python@v5
  with:
    python-version: "3.12"
- run: python mlhygiene.py . --fail-on error
```

Any CI: `python mlhygiene.py . --format json > mlhygiene.json` and inspect `findings`.

JSON shape:

```json
{"tool": "ml-hygiene", "version": "0.1.0", "score": 85, "counts": {"error": 1, "warn": 0, "info": 0},
 "findings": [{"id": "MLH-004", "severity": "error", "file": "a.py", "line": 2,
               "message": "pickle.load can execute arbitrary code", "fix": "..."}]}
```

## Limitations

This is a heuristic linter, not a data-flow analyser. Expect some false positives and misses.

- MLH-003 works within one file and by variable naming; leakage across modules or through helper functions is not seen. Transformers are recognised by class name (`*Scaler`, `*Encoder`, `*Imputer`, `PCA`, `*Vectorizer`, ...) or variable name.
- MLH-001 counts any seed call or a `seed = <number>` assignment anywhere in the project, or a `seed:` key in a config file. It cannot tell whether the seed is actually used.
- MLH-002 only looks at a fixed list of common scikit-learn / XGBoost / LightGBM names and skips calls that pass `**kwargs`.
- MLH-004 flags every `pickle.load` and `joblib.load`, even on files you produced yourself; suppress those lines deliberately.
- MLH-010 flags files over 5 MB, and model/data extensions (`.pt`, `.ckpt`, `.csv`, `.parquet`, ...) from 100 KB up, to keep tiny test fixtures quiet. It needs a git repository and reads `.gitattributes` from the scanned root only.
- Notebook findings report the cell number and the line within the cell. Magic lines (`%`, `!`) are ignored.
- Strings and comments are removed before code checks via `tokenize`; on files that do not tokenize (e.g. Python 2), a simpler fallback is used.
- Only Python, notebooks, `requirements*.txt` and common text/config formats are inspected.

## Development

```bash
python -m unittest discover -s tests
python mlhygiene.py . --fail-on error   # the repo lints itself
```

## Docker

A ready-made image is published on the GitHub Container Registry:

```sh
docker run --rm -v "$PWD:/work" ghcr.io/algebrainx/ml-hygiene .
```

The image contains only Python and this tool, runs as a non-root user and needs no network access.

**Windows:** in PowerShell write `${PWD}` instead of `$PWD`. In Git Bash set `MSYS_NO_PATHCONV=1` and mount `$(pwd -W)`, otherwise Docker may mount an empty folder.
Build it yourself with `docker build -t ml-hygiene .`.

## License

MIT, see [LICENSE](LICENSE). Deutsche Kurzfassung: [README.de.md](README.de.md).
