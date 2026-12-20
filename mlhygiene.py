#!/usr/bin/env python3
"""ml-hygiene: a zero-dependency linter for ML project hygiene.

Finds reproducibility, data-leakage and repository-hygiene problems in
machine-learning projects. Python standard library only (3.8+).

Usage:
    python mlhygiene.py [path] [--format text|json] [--fail-on error|warn|none]
                        [--exclude GLOB] [--list-checks]
    python mlhygiene.py --files FILE [FILE ...]     (per-file checks only; pre-commit)

Suppress a finding on one line with a trailing comment:  # mlhygiene:ignore
(optionally restricted:  # mlhygiene:ignore MLH-002).
"""
from __future__ import print_function

import argparse
import ast
import bisect
import fnmatch
import io
import json
import os
import re
import subprocess
import sys
import tokenize

__version__ = "0.1.0"

SEV_RANK = {"info": 0, "warn": 1, "error": 2}
SEV_WEIGHT = {"error": 15, "warn": 5, "info": 1}

# id -> (severity, title, one-line fix)
CHECKS = {
    "MLH-001": ("warn", "No random seed set",
                "Seed once at startup: random.seed, np.random.seed, torch.manual_seed (or a set_seed helper)."),
    "MLH-002": ("warn", "Randomised call without random_state",
                "Pass random_state=<int> so splits and models are reproducible."),
    "MLH-003": ("error", "Data leakage: fit on test data or before the split",
                "Split first, then fit transformers on the training part only (or use a Pipeline)."),
    "MLH-004": ("error", "Unsafe deserialisation (arbitrary code execution)",
                "Use torch.load(..., weights_only=True) or safetensors; never unpickle untrusted files."),
    "MLH-005": ("warn", "Hard-coded absolute path",
                "Use a relative path, pathlib relative to the project, or a config/env variable."),
    "MLH-006": ("info", "Hard-coded CUDA device",
                "Use device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') and .to(device)."),
    "MLH-007": ("warn", "Unpinned ML dependencies and no lockfile",
                "Pin with == (pip freeze / pip-compile) or commit a lockfile (uv.lock, poetry.lock, ...)."),
    "MLH-008": ("info", "No Python version pinned",
                "Add .python-version, requires-python in pyproject.toml, runtime.txt or a Dockerfile."),
    "MLH-009": ("warn", "Notebook hygiene (outputs, execution counts, size)",
                "Clear outputs before committing: jupyter nbconvert --clear-output --inplace or nbstripout."),
    "MLH-010": ("warn", "Large binary artifact tracked in git without LFS/DVC",
                "Track it with git lfs (git lfs track '*.ext') or DVC, and git rm --cached the file."),
    "MLH-011": ("warn", ".gitignore misses ML artifact entries",
                "Add the listed patterns to .gitignore."),
    "MLH-012": ("error", "Hard-coded secret or API token",
                "Rotate the key, remove it from history, and read it from an environment variable."),
    "MLH-013": ("warn", "Training loop without model.eval / no_grad / inference_mode",
                "Call model.eval and wrap evaluation in torch.no_grad() or torch.inference_mode()."),
}

SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "dist", "build",
             ".tox", ".mypy_cache", ".pytest_cache", ".eggs", "site-packages", ".ipynb_checkpoints"}

ML_SEED_MODULES = {"torch", "numpy", "sklearn", "tensorflow", "random"}
ML_PROJECT_MODULES = {"torch", "numpy", "sklearn", "tensorflow", "keras", "jax", "xgboost",
                      "lightgbm", "transformers", "pandas", "scipy", "catboost"}
ML_PACKAGES = {
    "torch", "torchvision", "torchaudio", "tensorflow", "tensorflow-gpu", "tensorflow-cpu", "keras",
    "numpy", "scipy", "pandas", "scikit-learn", "sklearn", "transformers", "xgboost", "lightgbm",
    "catboost", "jax", "jaxlib", "datasets", "accelerate", "peft", "diffusers", "tokenizers",
    "opencv-python", "pytorch-lightning", "lightning", "wandb", "mlflow", "onnx", "onnxruntime",
    "sentence-transformers", "safetensors", "timm",
}
LOCKFILES = {"poetry.lock", "pipfile.lock", "uv.lock", "pdm.lock", "conda-lock.yml",
             "requirements.lock", "pylock.toml"}
ARTIFACT_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".gguf", ".h5", ".onnx", ".pkl",
                 ".parquet", ".csv", ".npy", ".npz"}
BIG_FILE = 5 * 1024 * 1024
HUGE_FILE = 50 * 1024 * 1024
ARTIFACT_MIN = 100 * 1024
NB_MAX = 1024 * 1024
TEXT_MAX = 5 * 1024 * 1024

SECRET_EXTS = {".py", ".ipynb", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".env", ".sh",
               ".txt", ".md", ".bat", ".cmd", ".ps1", ".r", ".conf"}
CONFIG_EXTS = {".yaml", ".yml", ".toml", ".cfg", ".ini"}

SUPPRESS_RE = re.compile(r"mlhygiene:\s*ignore(?:[ \t]+((?:MLH-\d{3}[ \t,]*)+))?")


class Finding(object):
    def __init__(self, cid, file, line, message, cell=None):
        self.id = cid
        self.severity = CHECKS[cid][0]
        self.file = file
        self.line = line
        self.cell = cell
        self.message = message
        self.fix = CHECKS[cid][2]

    def to_dict(self):
        d = {"id": self.id, "severity": self.severity, "file": self.file,
             "line": self.line, "message": self.message, "fix": self.fix}
        if self.cell is not None:
            d["cell"] = self.cell
        return d


# --------------------------------------------------------------------------- source views

def _line_starts(text):
    starts = [0]
    for m in re.finditer("\n", text):
        starts.append(m.end())
    return starts


def blank_views(text):
    """Return (code, nocom): same-length views of text.

    code  - comments and string contents blanked (safe for structural regexes)
    nocom - only comments blanked (strings kept, for path checks)
    """
    code = list(text)
    nocom = list(text)

    def wipe(buf, s, e):
        for i in range(s, min(e, len(buf))):
            if buf[i] != "\n":
                buf[i] = " "

    starts = _line_starts(text)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        toks = None
    if toks is None:
        for m in re.finditer(r"#[^\n]*", text):
            wipe(code, m.start(), m.end())
            wipe(nocom, m.start(), m.end())
        return "".join(code), "".join(nocom)
    fstr_mid = getattr(tokenize, "FSTRING_MIDDLE", -1)
    for t in toks:
        if t.type not in (tokenize.COMMENT, tokenize.STRING, fstr_mid):
            continue
        s = starts[t.start[0] - 1] + t.start[1]
        e = starts[t.end[0] - 1] + t.end[1]
        wipe(code, s, e)
        if t.type == tokenize.COMMENT:
            wipe(nocom, s, e)
    return "".join(code), "".join(nocom)


class Src(object):
    """A Python source (a .py file or the concatenated code cells of a notebook)."""

    def __init__(self, rel, text, cellmap=None):
        self.rel = rel
        self.text = text
        self.cellmap = cellmap
        self.lines = text.split("\n")
        self.code, self.nocom = blank_views(text)
        self._starts = _line_starts(text)

    def line_of(self, off):
        return bisect.bisect_right(self._starts, off)

    def raw_line(self, vline):
        if 1 <= vline <= len(self.lines):
            return self.lines[vline - 1]
        return ""


def read_text(path, limit=TEXT_MAX):
    try:
        if os.path.getsize(path) > limit:
            return None
        with io.open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except (OSError, IOError):
        return None


def load_notebook(path):
    """Return (json_obj, Src) or (None, None)."""
    text = read_text(path, limit=64 * 1024 * 1024)
    if text is None:
        return None, None
    try:
        nb = json.loads(text)
    except ValueError:
        return None, None
    cells = nb.get("cells") if isinstance(nb, dict) else None
    if not isinstance(cells, list):
        return nb, None
    vlines, cellmap = [], []
    for ci, cell in enumerate(cells, 1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        s = cell.get("source", "")
        if isinstance(s, list):
            s = "".join(s)
        if not isinstance(s, str):
            continue
        lines = s.split("\n")
        whole_magic = bool(lines) and lines[0].lstrip().startswith("%%")
        for li, ln in enumerate(lines, 1):
            if whole_magic or ln.lstrip().startswith(("%", "!")):
                ln = ""
            vlines.append(ln)
            cellmap.append((ci, li))
        vlines.append("")
        cellmap.append((ci, 0))
    return nb, Src(None, "\n".join(vlines), cellmap)


# --------------------------------------------------------------------------- context

class Ctx(object):
    def __init__(self):
        self.findings = []
        self.first_ml_import = None   # (rel, vline, cell, module)
        self.seed_found = False
        self.project_is_ml = False

    def emit(self, src, vline, cid, message):
        raw = src.raw_line(vline)
        m = SUPPRESS_RE.search(raw)
        if m and (not m.group(1) or cid in m.group(1)):
            return
        cell = None
        line = vline
        if src.cellmap and 1 <= vline <= len(src.cellmap):
            cell, line = src.cellmap[vline - 1]
        self.findings.append(Finding(cid, src.rel, line, message, cell))

    def emit_plain(self, rel, line, cid, message, raw_line=""):
        m = SUPPRESS_RE.search(raw_line or "")
        if m and (not m.group(1) or cid in m.group(1)):
            return
        self.findings.append(Finding(cid, rel, line, message))


# --------------------------------------------------------------------------- python checks

def call_args(code, idx):
    """idx points just after '('. Return the argument text up to the matching ')'."""
    depth = 1
    i = idx
    n = len(code)
    while i < n:
        c = code[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return code[idx:i]
        i += 1
    return code[idx:]


IMPORT_RE = re.compile(r"^[ \t]*(?:from[ \t]+([A-Za-z_]\w*)|import[ \t]+([^\n;#]+))", re.M)


def imports_of(src):
    """Yield (vline, top_level_module)."""
    for m in IMPORT_RE.finditer(src.code):
        line = src.line_of(m.start())
        if m.group(1):
            yield line, m.group(1)
        else:
            for part in m.group(2).split(","):
                part = part.strip().split()
                if part:
                    yield line, part[0].split(".")[0]


_ALWAYS_RS = (
    "train_test_split ShuffleSplit StratifiedShuffleSplit GroupShuffleSplit RepeatedKFold "
    "RepeatedStratifiedKFold RandomForestClassifier RandomForestRegressor ExtraTreesClassifier "
    "ExtraTreesRegressor GradientBoostingClassifier GradientBoostingRegressor "
    "HistGradientBoostingClassifier HistGradientBoostingRegressor DecisionTreeClassifier "
    "DecisionTreeRegressor BaggingClassifier BaggingRegressor IsolationForest MLPClassifier "
    "MLPRegressor SGDClassifier SGDRegressor KMeans MiniBatchKMeans GaussianMixture TSNE "
    "RandomizedSearchCV make_classification make_regression make_blobs make_moons make_circles "
    "XGBClassifier XGBRegressor LGBMClassifier LGBMRegressor"
).split()
_SHUFFLE_RS = ["KFold", "StratifiedKFold"]
RS_RE = re.compile(r"(?<!def )(?<!class )\b(" +
                   "|".join(sorted(_ALWAYS_RS + _SHUFFLE_RS, key=len, reverse=True)) + r")\s*\(")

TRANSF = r"(?:Scaler|Encoder|Imputer|PCA|Vectorizer|Normalizer|Binarizer|Discretizer|SelectKBest|TruncatedSVD|Transformer)"
SPLIT_RE = re.compile(r"\btrain_test_split\s*\(")
FIT_ASSIGN_RE = re.compile(r"\b(\w+)\s*=\s*(?:[\w.]*\.)?\w*" + TRANSF + r"\w*\s*\(")
FIT_CALL_RE = re.compile(
    r"(?:(?P<cls>\b\w*" + TRANSF + r"\w*)\s*\([^()]*\)|(?P<var>\b\w+))"
    r"\s*\.\s*(?P<m>fit_transform|fit)\s*\(")
TRANSF_NAME_HINT = re.compile(r"scaler|encoder|imputer|pca|vectorizer|normaliz|tfidf|binariz", re.I)
TEST_TOKENS = {"test", "val", "valid", "validation", "holdout", "xtest", "xval", "xvalid", "ytest"}
UNSAFE_LOAD_RE = re.compile(
    r"\b(torch\.load|pickle\.loads?|cPickle\.loads?|dill\.loads?|cloudpickle\.loads?|joblib\.load)\s*\(")
SEED_RE = re.compile(
    r"\b(?:random\.seed|np\.random\.seed|numpy\.random\.seed|manual_seed|set_seed|seed_everything|"
    r"RandomState|enable_full_determinism|use_deterministic_algorithms)\b"
    r"|\bdefault_rng\s*\(\s*[^\s)]|\b(?:SEED|seed)\s*=\s*\d")
LOOP_OPT_RE = re.compile(r"\b\w*opt\w*\.step\s*\(", re.I)
EVAL_RE = re.compile(r"\.eval\s*\(\s*\)|\bno_grad\b|\binference_mode\b")
WIN_PATH = r"[A-Za-z]:[\\/]+Users[\\/]+"
HOME_PATH = r"(?<![\w.:/~-])/(?:home)/[\w.-]+(?:/|(?=[\"'\s]|$))"
MAC_PATH = r"(?<![\w.:/~-])/(?:Users)/[\w.-]+(?:/|(?=[\"'\s]|$))"
PATH_RE = re.compile("|".join([WIN_PATH, HOME_PATH, MAC_PATH]))


def _name_is_test(name):
    toks = set(name.lower().split("_"))
    return bool(toks & TEST_TOKENS)


def cuda_hits(src):
    """Lines with hard-coded CUDA use. ast based, regex fallback on SyntaxError."""
    hits = []
    try:
        tree = ast.parse(src.text)
    except (SyntaxError, ValueError):
        for m in re.finditer(r"\.cuda\s*\(\s*\)|\.to\s*\(\s*[\"']cuda", src.nocom):
            hits.append(src.line_of(m.start()))
        return hits
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "cuda":
            hits.append(node.lineno)
        elif node.func.attr == "to":
            vals = list(node.args[:1]) + [k.value for k in node.keywords if k.arg == "device"]
            for v in vals:
                if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value.startswith("cuda"):
                    hits.append(node.lineno)
    return hits


def check_python(src, ctx):
    code = src.code

    # imports / project facts
    mods = set()
    for line, mod in imports_of(src):
        mods.add(mod)
        if mod in ML_PROJECT_MODULES:
            ctx.project_is_ml = True
        if mod in ML_SEED_MODULES and ctx.first_ml_import is None:
            cell = None
            ln = line
            if src.cellmap:
                cell, ln = src.cellmap[line - 1]
            ctx.first_ml_import = (src, line, mod)
    if SEED_RE.search(src.nocom):
        ctx.seed_found = True

    # MLH-002 random_state
    for m in RS_RE.finditer(code):
        name = m.group(1)
        args = call_args(code, m.end())
        if re.search(r"\brandom_state\b", args) or "**" in args:
            continue
        if name in _SHUFFLE_RS and not re.search(r"\bshuffle\s*=\s*True\b", args):
            continue
        if name == "train_test_split" and re.search(r"\bshuffle\s*=\s*False\b", args):
            continue
        ctx.emit(src, src.line_of(m.start()), "MLH-002", "%s() called without random_state" % name)

    # MLH-003 leakage
    fitvars = set(m.group(1) for m in FIT_ASSIGN_RE.finditer(code))
    split = SPLIT_RE.search(code)
    split_line = src.line_of(split.start()) if split else None
    seen = set()
    for m in FIT_CALL_RE.finditer(code):
        var = m.group("var")
        is_transf = bool(m.group("cls")) or var in fitvars or bool(TRANSF_NAME_HINT.search(var or ""))
        meth = m.group("m")
        if meth == "fit" and not is_transf:
            continue
        if meth == "fit_transform" and not is_transf and not var:
            continue
        line = src.line_of(m.start())
        am = re.match(r"\s*([A-Za-z_]\w*)", code[m.end():])
        arg = am.group(1) if am else ""
        msg = None
        if arg and _name_is_test(arg):
            msg = "%s on test/validation data '%s' (data leakage)" % (meth, arg)
        elif is_transf and split_line is not None and line < split_line:
            msg = "%s before train_test_split on line %d (data leakage)" % (meth, split_line)
        if msg and (line, msg) not in seen:
            seen.add((line, msg))
            ctx.emit(src, line, "MLH-003", msg)

    # MLH-004 unsafe deserialisation
    for m in UNSAFE_LOAD_RE.finditer(code):
        name = m.group(1)
        args = call_args(code, m.end())
        if name == "torch.load":
            if re.search(r"\bweights_only\s*=\s*True\b", args) or "**" in args:
                continue
            ctx.emit(src, src.line_of(m.start()), "MLH-004", "torch.load without weights_only=True")
        else:
            ctx.emit(src, src.line_of(m.start()), "MLH-004", "%s can execute arbitrary code" % name)

    # MLH-005 absolute paths
    for i, line in enumerate(src.nocom.split("\n"), 1):
        pm = PATH_RE.search(line)
        if pm:
            ctx.emit(src, i, "MLH-005", "hard-coded absolute path '%s...'" % pm.group(0))

    # MLH-006 hard-coded cuda
    if not re.search(r"cuda\s*\.\s*is_available|\bis_available\s*\(", code):
        for line in sorted(set(cuda_hits(src))):
            ctx.emit(src, line, "MLH-006", "hard-coded CUDA device without availability check")

    # MLH-013 evaluation hygiene
    if "torch" in mods:
        sm = LOOP_OPT_RE.search(code)
        if sm and not EVAL_RE.search(code):
            ctx.emit(src, src.line_of(sm.start()), "MLH-013",
                     "training loop (optimizer.step) but no model.eval, no_grad or inference_mode in file")


# --------------------------------------------------------------------------- text / config checks

SECRET_PATTERNS = [
    re.compile(r"(?i)\b(?:WANDB_API_KEY|HF_TOKEN|HUGGING_?FACE_?(?:HUB_)?TOKEN|OPENAI_API_KEY|"
               r"ANTHROPIC_API_KEY|COHERE_API_KEY|REPLICATE_API_TOKEN|MISTRAL_API_KEY|"
               r"GOOGLE_API_KEY|COMET_API_KEY|NEPTUNE_API_TOKEN)\\?[\"']?\]?\s*[=:]\s*\\?[\"']([^\"'\s\\]{8,})"),
    re.compile(r"(?i)(?:\bapi_key|wandb\.login\(\s*key)\s*=\s*\\?[\"']([^\"'\s\\]{16,})"),
    re.compile(r"\b(hf_[A-Za-z0-9]{30,})\b"),
    re.compile(r"(?<![\w-])(sk-[A-Za-z0-9_-]{24,})"),
]
PLACEHOLDER_RE = re.compile(r"(?i)your|xxx|<|\.\.\.|\$\{|\$\(|changeme|placeholder|example|dummy|redacted|\*\*\*")


def mask(v):
    if len(v) <= 8:
        return v[:2] + "***"
    return v[:4] + "***" + v[-2:]


def looks_placeholder(v):
    return bool(PLACEHOLDER_RE.search(v)) or len(set(v)) <= 3


def check_secrets(rel, text, ctx):
    for i, line in enumerate(text.split("\n"), 1):
        if len(line) > 2000:
            continue
        for pat in SECRET_PATTERNS:
            m = pat.search(line)
            if not m:
                continue
            val = m.group(1)
            if looks_placeholder(val):
                continue
            ctx.emit_plain(rel, i, "MLH-012", "hard-coded secret %s" % mask(val), line)
            break


def check_config_paths(rel, text, ctx):
    for i, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("#"):
            continue
        pm = PATH_RE.search(line)
        if pm:
            ctx.emit_plain(rel, i, "MLH-005", "hard-coded absolute path '%s...'" % pm.group(0), line)


def norm_pkg(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def check_requirements(rel, text, ctx, has_lock):
    if has_lock:
        return
    bad = []
    first = None
    for i, raw in enumerate(text.split("\n"), 1):
        line = raw.split(" #")[0].strip()
        if not line or line.startswith(("#", "-", "git+", "http")) or " @ " in line:
            continue
        m = re.match(r"([A-Za-z0-9][A-Za-z0-9_.\-]*)", line)
        if not m:
            continue
        name = norm_pkg(m.group(1))
        if name in ML_PACKAGES and "==" not in line:
            if SUPPRESS_RE.search(raw):
                continue
            bad.append(name)
            if first is None:
                first = i
    if bad:
        shown = ", ".join(bad[:6]) + (", ..." if len(bad) > 6 else "")
        ctx.emit_plain(rel, first, "MLH-007", "%d unpinned ML package(s) and no lockfile: %s" % (len(bad), shown))


REQ_NAME_RE = re.compile(r"^(?:requirements[\w.\-]*|[\w\-]+-requirements)\.txt$", re.I)


def check_notebook_hygiene(rel, nb, size, ctx):
    if size > NB_MAX:
        ctx.emit_plain(rel, 1, "MLH-009", "notebook is %.1f MB (> 1 MB)" % (size / 1048576.0))
    cells = nb.get("cells") if isinstance(nb, dict) else None
    if not isinstance(cells, list):
        return
    outs = counts = 0
    for c in cells:
        if not isinstance(c, dict) or c.get("cell_type") != "code":
            continue
        if c.get("outputs"):
            outs += 1
        if c.get("execution_count") is not None:
            counts += 1
    if outs:
        ctx.emit_plain(rel, 1, "MLH-009", "%d code cell(s) with committed outputs" % outs)
    if counts:
        ctx.emit_plain(rel, 1, "MLH-009", "%d code cell(s) with execution_count set" % counts)


def check_gitignore(root, files, ctx):
    required = [("data/", "data"), ("checkpoints/", "checkpoints"), ("wandb/", "wandb"),
                ("mlruns/", "mlruns"), ("*.ckpt", "model.ckpt"), (".ipynb_checkpoints", ".ipynb_checkpoints")]
    text = read_text(os.path.join(root, ".gitignore"))
    pats = []
    if text is not None:
        for ln in text.split("\n"):
            ln = ln.strip()
            if not ln or ln.startswith(("#", "!")):
                continue
            ln = ln.lstrip("/")
            while ln.startswith("**/"):
                ln = ln[3:]
            pats.append(ln.rstrip("/"))
    missing = [label for label, sample in required
               if not any(fnmatch.fnmatch(sample, p) for p in pats if p)]
    if missing:
        where = ".gitignore" if text is not None else "(no .gitignore)"
        ctx.emit_plain(".gitignore", 1, "MLH-011", "%s missing: %s" % (where, ", ".join(missing)))


def check_python_version(root, files, ctx):
    names = [os.path.basename(f) for f in files]
    lower = [n.lower() for n in names]
    if any(n in (".python-version", "runtime.txt", ".tool-versions") or n.startswith("dockerfile")
           or n.endswith(".dockerfile") for n in lower):
        return
    probes = [("pyproject.toml", r"requires-python\s*="), ("setup.cfg", r"python_requires\s*="),
              ("setup.py", r"python_requires\s*="), ("pipfile", r"python_version\s*="),
              ("environment.yml", r"\bpython\s*[=<>]"), ("environment.yaml", r"\bpython\s*[=<>]")]
    for f in files:
        base = os.path.basename(f).lower()
        for fname, rx in probes:
            if base == fname:
                t = read_text(os.path.join(root, f))
                if t and re.search(rx, t):
                    return
    ctx.emit_plain(".", 0, "MLH-008", "no Python version pinned")


# --------------------------------------------------------------------------- git / files

def git_list(root, args):
    try:
        p = subprocess.run(["git"] + args, cwd=root, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    out = p.stdout.decode("utf-8", "replace")
    return [x for x in out.split("\0") if x]


def in_skip_dir(rel):
    parts = rel.split("/")[:-1]
    return any(p in SKIP_DIRS or p.endswith(".egg-info") for p in parts)


def read_ignore_file(root):
    t = read_text(os.path.join(root, ".mlhygieneignore")) or ""
    return [ln.strip() for ln in t.split("\n") if ln.strip() and not ln.strip().startswith("#")]


def excluded(rel, patterns):
    base = rel.rsplit("/", 1)[-1]
    parts = rel.split("/")
    for pat in patterns:
        p = pat.replace("\\", "/").strip().rstrip("/")
        if p.startswith("./"):
            p = p[2:]
        if not p:
            continue
        if (fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(base, p) or rel.startswith(p + "/")
                or any(fnmatch.fnmatch(x, p) for x in parts[:-1])):
            return True
    return False


def collect(root, patterns):
    """Return (files, tracked) as sorted relative posix paths; tracked is None without git."""
    tracked = git_list(root, ["ls-files", "-z"])
    listed = git_list(root, ["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    if listed is None:
        listed = []
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.endswith(".egg-info")]
            for fn in fns:
                listed.append(os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/"))
    files = sorted(set(f for f in listed
                       if not in_skip_dir(f) and not excluded(f, patterns)
                       and os.path.isfile(os.path.join(root, f))))
    if tracked is not None:
        tracked = sorted(set(f for f in tracked
                             if not excluded(f, patterns) and os.path.isfile(os.path.join(root, f))))
    return files, tracked


def lfs_patterns(root):
    t = read_text(os.path.join(root, ".gitattributes")) or ""
    pats = []
    for ln in t.split("\n"):
        parts = ln.split()
        if len(parts) >= 2 and "filter=lfs" in parts[1:]:
            pats.append(parts[0])
    return pats


def check_large_artifacts(root, tracked, ctx):
    if not tracked:
        return
    lfs = lfs_patterns(root)
    tset = set(tracked)
    for rel in tracked:
        full = os.path.join(root, rel)
        try:
            size = os.path.getsize(full)
        except OSError:
            continue
        ext = os.path.splitext(rel)[1].lower()
        if not (size > BIG_FILE or (ext in ARTIFACT_EXTS and size >= ARTIFACT_MIN)):
            continue
        base = rel.rsplit("/", 1)[-1]
        if any(fnmatch.fnmatch(base, p.lstrip("/")) or fnmatch.fnmatch(rel, p.lstrip("/")) for p in lfs):
            continue
        if (rel + ".dvc") in tset:
            continue
        parent = rel
        dvc = False
        while "/" in parent:
            parent = parent.rsplit("/", 1)[0]
            if (parent + ".dvc") in tset:
                dvc = True
                break
        if dvc:
            continue
        sev_big = size > HUGE_FILE
        f = Finding("MLH-010", rel, 0, "%.1f MB file tracked in git without LFS/DVC" % (size / 1048576.0))
        if sev_big:
            f.severity = "error"
        ctx.findings.append(f)


# --------------------------------------------------------------------------- scan

def scan(path, excludes=None, only=None):
    """Scan path. Returns (findings, files_scanned, root).

    ``only`` is an optional list of file paths (relative to ``path``, which must
    then be a directory). Just those files get the per-file checks; project-level
    checks (missing seed, .gitignore, python version, large tracked files) are
    skipped because a subset cannot answer them (this is what pre-commit passes).
    """
    path = os.path.abspath(path)
    ctx = Ctx()
    if only is not None:
        root = path
        patterns = list(excludes or []) + read_ignore_file(root)
        files = []
        for f in only:
            rel = os.path.relpath(os.path.abspath(os.path.join(root, f)), root).replace(os.sep, "/")
            if (rel.startswith("../") or in_skip_dir(rel) or excluded(rel, patterns)
                    or not os.path.isfile(os.path.join(root, rel))):
                continue
            files.append(rel)
        files = sorted(set(files))
        tracked = None
    elif os.path.isfile(path):
        root = os.path.dirname(path)
        files = [os.path.basename(path)]
        tracked = None
        patterns = list(excludes or [])
    else:
        root = path
        patterns = list(excludes or []) + read_ignore_file(root)
        files, tracked = collect(root, patterns)

    srcs = []
    lockfile = any(os.path.basename(f).lower() in LOCKFILES
                   for f in (os.listdir(root) if only is not None else files))
    reqs = []
    notebooks = False
    for rel in files:
        full = os.path.join(root, rel)
        ext = os.path.splitext(rel)[1].lower()
        base = os.path.basename(rel)
        if ext == ".py":
            text = read_text(full)
            if text is not None:
                src = Src(rel, text)
                check_python(src, ctx)
                srcs.append(src)
        elif ext == ".ipynb":
            notebooks = True
            nb, src = load_notebook(full)
            if nb is not None:
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                check_notebook_hygiene(rel, nb, size, ctx)
            if src is not None:
                src.rel = rel
                check_python(src, ctx)
                srcs.append(src)
        elif REQ_NAME_RE.match(base):
            reqs.append(rel)
        if ext in CONFIG_EXTS:
            t = read_text(full)
            if t is not None:
                check_config_paths(rel, t, ctx)
        if (ext in SECRET_EXTS or base.startswith(".env")) and not base.lower().startswith(
                (".env.example", ".env.sample", ".env.template")):
            t = read_text(full)
            if t is not None:
                check_secrets(rel, t, ctx)
        if ext in CONFIG_EXTS or ext == ".json":
            t = read_text(full)
            if t is not None and re.search(r"(?im)^\s*[\"']?seed[\"']?\s*[:=]\s*\d", t):
                ctx.seed_found = True

    for rel in reqs:
        t = read_text(os.path.join(root, rel))
        if t is None:
            continue
        check_requirements(rel, t, ctx, lockfile)
        for line in t.split("\n"):
            m = re.match(r"([A-Za-z0-9][A-Za-z0-9_.\-]*)", line.strip())
            if m and norm_pkg(m.group(1)) in ML_PACKAGES:
                ctx.project_is_ml = True

    if notebooks:
        ctx.project_is_ml = True

    # MLH-001 project-level
    if ctx.first_ml_import is not None and not ctx.seed_found and only is None:
        src, line, mod = ctx.first_ml_import
        ctx.emit(src, line, "MLH-001", "project imports '%s' but never sets a random seed" % mod)

    if ctx.project_is_ml and os.path.isdir(path) and only is None:
        check_gitignore(root, files, ctx)
        check_python_version(root, files, ctx)
    if tracked is not None and os.path.isdir(path) and only is None:
        check_large_artifacts(root, tracked, ctx)

    findings = sorted(ctx.findings, key=lambda f: (f.file, f.line or 0, f.id))
    return findings, len(files), root


def score_of(findings):
    return max(0, 100 - sum(SEV_WEIGHT[f.severity] for f in findings))


def counts_of(findings):
    c = {"error": 0, "warn": 0, "info": 0}
    for f in findings:
        c[f.severity] += 1
    return c


def format_text(findings, nfiles, root):
    out = ["ml-hygiene %s - scanned %d file(s) in %s" % (__version__, nfiles, root), ""]
    for f in findings:
        loc = f.file + (":%d" % f.line if f.line else "")
        if f.cell is not None:
            loc += " [cell %d]" % f.cell
        out.append("%s  %-5s  %s  %s" % (loc, f.severity, f.id, f.message))
        out.append("    fix: %s" % f.fix)
    if findings:
        out.append("")
    c = counts_of(findings)
    out.append("%d error(s), %d warning(s), %d info" % (c["error"], c["warn"], c["info"]))
    out.append("hygiene score: %d/100" % score_of(findings))
    return "\n".join(out)


def format_json(findings, nfiles, root):
    return json.dumps({
        "tool": "ml-hygiene", "version": __version__, "root": root, "files_scanned": nfiles,
        "score": score_of(findings), "counts": counts_of(findings),
        "findings": [f.to_dict() for f in findings],
    }, indent=2)


def parse_ids(values):
    """Turn ["MLH-001,mlh-002", "MLH-003"] into a set of upper-case ids; unknown ids are an error."""
    ids = set()
    for v in values:
        for part in v.split(","):
            part = part.strip().upper()
            if not part:
                continue
            if part not in CHECKS:
                raise ValueError("unknown check id: %s (see --list-checks)" % part)
            ids.add(part)
    return ids


def filter_findings(findings, select=(), ignore=()):
    """Keep findings whose id is in select (when given) and not in ignore."""
    return [f for f in findings if (not select or f.id in select) and f.id not in ignore]


def should_fail(findings, fail_on):
    if fail_on == "none":
        return False
    need = SEV_RANK["error" if fail_on == "error" else "warn"]
    return any(SEV_RANK[f.severity] >= need for f in findings)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlhygiene",
                                 description="Linter for ML reproducibility, data leakage and hygiene.")
    ap.add_argument("path", nargs="*", default=["."],
                    help="project directory or file (default: .); with --files, a list of files")
    ap.add_argument("--files", action="store_true",
                    help="treat the paths as a list of files (relative to the current directory) and "
                         "check only those, without project-level checks; used by pre-commit")
    ap.add_argument("--format", choices=["text", "json"], default="text")
    ap.add_argument("--fail-on", choices=["error", "warn", "none"], default="error",
                    help="exit 1 when a finding of this severity or higher exists (default: error)")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="glob of paths to skip (repeatable)")
    ap.add_argument("--ignore", action="append", default=[], metavar="IDS",
                    help="comma-separated check ids to drop from the report, e.g. MLH-005,MLH-008 (repeatable)")
    ap.add_argument("--select", action="append", default=[], metavar="IDS",
                    help="report only these check ids (comma-separated, repeatable)")
    ap.add_argument("--list-checks", action="store_true", help="print all check ids and exit")
    ap.add_argument("--version", action="version", version="ml-hygiene " + __version__)
    args = ap.parse_args(argv)

    try:
        ignore = parse_ids(args.ignore)
        select = parse_ids(args.select)
    except ValueError as e:
        print("mlhygiene: %s" % e, file=sys.stderr)
        return 2
    if args.list_checks:
        for cid in sorted(CHECKS):
            print("%s  %-5s  %s" % (cid, CHECKS[cid][0], CHECKS[cid][1]))
        return 0
    if args.files:
        paths = [p for p in args.path if p != "."] if args.path == ["."] else args.path
        findings, nfiles, root = scan(os.getcwd(), args.exclude, only=paths)
    else:
        if len(args.path) != 1:
            print("mlhygiene: expected one path (use --files for a list of files)", file=sys.stderr)
            return 2
        if not os.path.exists(args.path[0]):
            print("mlhygiene: path not found: %s" % args.path[0], file=sys.stderr)
            return 2
        findings, nfiles, root = scan(args.path[0], args.exclude)
    findings = filter_findings(findings, select, ignore)
    if args.format == "json":
        print(format_json(findings, nfiles, root))
    else:
        print(format_text(findings, nfiles, root))
    return 1 if should_fail(findings, args.fail_on) else 0


if __name__ == "__main__":
    sys.exit(main())
