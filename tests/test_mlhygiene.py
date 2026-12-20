import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mlhygiene  # noqa: E402

HAVE_GIT = shutil.which("git") is not None

# Assembled at runtime so no realistic-looking secret or personal path lives in this file.
FAKE_HF = "hf_" + "Zx9Kq" * 7
FAKE_SK = "sk-" + "Ab3dE" * 6
FAKE_WANDB = "".join(["7f3a9c1e5b"] * 4)
HOME_DIR = "/" + "home" + "/alice/data"
MAC_DIR = "/" + "Users" + "/bob/project"
WIN_DIR = "C:" + "\\\\" + "Users" + "\\\\carol\\\\data"


class Project(object):
    def __init__(self, files):
        self.dir = tempfile.mkdtemp(prefix="mlh_")
        for rel, content in files.items():
            self.write(rel, content)

    def write(self, rel, content):
        full = os.path.join(self.dir, rel)
        d = os.path.dirname(full)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        mode = "wb" if isinstance(content, bytes) else "w"
        kw = {} if isinstance(content, bytes) else {"encoding": "utf-8", "newline": "\n"}
        with open(full, mode, **kw) as f:
            f.write(content)

    def scan(self, excludes=None):
        return mlhygiene.scan(self.dir, excludes)[0]

    def ids(self, excludes=None):
        return [f.id for f in self.scan(excludes)]

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class Base(unittest.TestCase):
    def project(self, files):
        p = Project(files)
        self.addCleanup(p.cleanup)
        return p

    def has(self, files, cid):
        return cid in self.project(files).ids()


SEEDED_NP = "import numpy as np\nnp.random.seed(0)\n"


class TestSeed(Base):
    def test_001_positive(self):
        self.assertTrue(self.has({"a.py": "import numpy as np\nx = np.zeros(3)\n"}, "MLH-001"))

    def test_001_positive_random_only(self):
        self.assertTrue(self.has({"a.py": "import random\nprint(random.random())\n"}, "MLH-001"))

    def test_001_negative_seed(self):
        self.assertFalse(self.has({"a.py": SEEDED_NP}, "MLH-001"))

    def test_001_negative_set_seed_in_other_file(self):
        files = {"a.py": "import torch\n", "utils.py": "def set_seed(s):\n    pass\nset_seed(1)\n"}
        self.assertFalse(self.has(files, "MLH-001"))

    def test_001_negative_no_ml_imports(self):
        self.assertFalse(self.has({"a.py": "import os\nprint(os.name)\n"}, "MLH-001"))

    def test_001_import_in_string_ignored(self):
        self.assertFalse(self.has({"a.py": 'DOC = """\nimport numpy\n"""\n'}, "MLH-001"))

    def test_001_suppressed(self):
        self.assertFalse(self.has({"a.py": "import numpy as np  # mlhygiene:ignore\n"}, "MLH-001"))


class TestRandomState(Base):
    def test_002_positive_split(self):
        src = SEEDED_NP + "from sklearn.model_selection import train_test_split\n" \
                          "a, b = train_test_split(X, y, test_size=0.2)\n"
        self.assertTrue(self.has({"a.py": src}, "MLH-002"))

    def test_002_positive_forest_multiline(self):
        src = SEEDED_NP + "m = RandomForestClassifier(\n    n_estimators=10,\n)\n"
        self.assertTrue(self.has({"a.py": src}, "MLH-002"))

    def test_002_positive_kfold_shuffle(self):
        src = SEEDED_NP + "k = KFold(n_splits=5, shuffle=True)\n"
        self.assertTrue(self.has({"a.py": src}, "MLH-002"))

    def test_002_negative_with_random_state(self):
        src = SEEDED_NP + "m = RandomForestClassifier(n_estimators=10, random_state=1)\n" \
                          "a = train_test_split(X, y, random_state=0)\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-002"))

    def test_002_negative_kfold_without_shuffle(self):
        self.assertFalse(self.has({"a.py": SEEDED_NP + "k = KFold(n_splits=5)\n"}, "MLH-002"))

    def test_002_negative_kwargs_and_def(self):
        src = SEEDED_NP + "m = KMeans(**cfg)\ndef KMeans(x):\n    pass\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-002"))

    def test_002_suppressed(self):
        src = SEEDED_NP + "m = KMeans(3)  # mlhygiene:ignore MLH-002\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-002"))

    def test_002_suppress_other_id_does_not_apply(self):
        src = SEEDED_NP + "m = KMeans(3)  # mlhygiene:ignore MLH-004\n"
        self.assertTrue(self.has({"a.py": src}, "MLH-002"))


class TestLeakage(Base):
    HEAD = SEEDED_NP + "from sklearn.preprocessing import StandardScaler\n"

    def test_003_fit_before_split(self):
        src = self.HEAD + ("scaler = StandardScaler()\nX = scaler.fit_transform(X)\n"
                           "a, b = train_test_split(X, y, random_state=0)\n")
        p = self.project({"a.py": src})
        hits = [f for f in p.scan() if f.id == "MLH-003"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].line, 5)
        self.assertEqual(hits[0].severity, "error")

    def test_003_chained_constructor(self):
        src = self.HEAD + ("X = StandardScaler().fit_transform(X)\n"
                           "a, b = train_test_split(X, y, random_state=0)\n")
        self.assertTrue(self.has({"a.py": src}, "MLH-003"))

    def test_003_fit_transform_on_test(self):
        src = self.HEAD + ("a, X_test = train_test_split(X, random_state=0)\n"
                           "sc = StandardScaler()\nZ = sc.fit_transform(X_test)\n")
        self.assertTrue(self.has({"a.py": src}, "MLH-003"))

    def test_003_negative_correct_order(self):
        src = self.HEAD + ("X_train, X_test = train_test_split(X, random_state=0)\n"
                           "sc = StandardScaler()\nA = sc.fit_transform(X_train)\nB = sc.transform(X_test)\n")
        self.assertFalse(self.has({"a.py": src}, "MLH-003"))

    def test_003_negative_model_fit_before_split_name(self):
        src = self.HEAD + "model.fit(X, y)\na = train_test_split(X, y, random_state=0)\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-003"))

    def test_003_negative_no_split_in_file(self):
        src = self.HEAD + "sc = StandardScaler()\nsc.fit(X)\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-003"))

    def test_003_notebook_code_cells(self):
        cells = [
            "import numpy as np\nnp.random.seed(0)\nfrom sklearn.preprocessing import StandardScaler",
            "sc = StandardScaler()\nX = sc.fit_transform(X)",
            "a, b = train_test_split(X, random_state=0)",
        ]
        p = self.project({"nb.ipynb": notebook(cells)})
        hits = [f for f in p.scan() if f.id == "MLH-003"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].cell, 2)
        self.assertEqual(hits[0].line, 2)

    def test_003_notebook_magics_do_not_break(self):
        cells = ["%matplotlib inline\n!pip install foo\nimport numpy as np\nnp.random.seed(1)"]
        self.assertEqual(self.project({"nb.ipynb": notebook(cells)}).ids().count("MLH-003"), 0)


class TestUnsafeLoad(Base):
    def test_004_torch_load(self):
        self.assertTrue(self.has({"a.py": "import torch\nm = torch.load('m.pt')\n"}, "MLH-004"))

    def test_004_torch_load_weights_only_false(self):
        src = "import torch\nm = torch.load('m.pt', weights_only=False)\n"
        self.assertTrue(self.has({"a.py": src}, "MLH-004"))

    def test_004_pickle_and_joblib(self):
        src = "import pickle, joblib\na = pickle.load(f)\nb = joblib.load('m.joblib')\n"
        ids = self.project({"a.py": src}).ids()
        self.assertEqual(ids.count("MLH-004"), 2)

    def test_004_negative_weights_only(self):
        src = "import torch\nm = torch.load('m.pt', weights_only=True)\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-004"))

    def test_004_negative_in_string_or_comment(self):
        src = "x = 'torch.load(f)'\n# pickle.load(f)\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-004"))

    def test_004_suppressed(self):
        src = "import pickle\na = pickle.load(f)  # mlhygiene:ignore\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-004"))


class TestPaths(Base):
    def test_005_posix_home(self):
        self.assertTrue(self.has({"a.py": 'DATA = "%s/train.csv"\n' % HOME_DIR}, "MLH-005"))

    def test_005_mac_users(self):
        self.assertTrue(self.has({"a.py": 'P = "%s/x"\n' % MAC_DIR}, "MLH-005"))

    def test_005_windows(self):
        self.assertTrue(self.has({"a.py": 'P = "%s"\n' % WIN_DIR}, "MLH-005"))

    def test_005_yaml_config(self):
        self.assertTrue(self.has({"cfg.yaml": "data: %s/x\n" % HOME_DIR}, "MLH-005"))

    def test_005_negative_relative_and_url(self):
        src = 'P = "data/train.csv"\nU = "https://example.com/home/index"\n'
        self.assertFalse(self.has({"a.py": src}, "MLH-005"))

    def test_005_negative_comment(self):
        self.assertFalse(self.has({"a.py": "# was %s/x\nx = 1\n" % HOME_DIR}, "MLH-005"))


class TestCuda(Base):
    def test_006_cuda_call(self):
        self.assertTrue(self.has({"a.py": "m = model.cuda()\n"}, "MLH-006"))

    def test_006_to_cuda(self):
        self.assertTrue(self.has({"a.py": 'x = t.to("cuda")\ny = t.to(device="cuda:1")\n'}, "MLH-006"))

    def test_006_negative_device_variable(self):
        self.assertFalse(self.has({"a.py": "x = t.to(device)\n"}, "MLH-006"))

    def test_006_negative_availability_check(self):
        src = "import torch\nif torch.cuda.is_available():\n    m = model.cuda()\n"
        self.assertFalse(self.has({"a.py": src}, "MLH-006"))

    def test_006_regex_fallback_on_syntax_error(self):
        self.assertTrue(self.has({"a.py": "m = model.cuda()\ndef (:\n"}, "MLH-006"))


class TestRequirements(Base):
    def test_007_unpinned(self):
        f = self.project({"requirements.txt": "torch\nnumpy>=1.20\nrequests\n"}).scan()
        hit = [x for x in f if x.id == "MLH-007"]
        self.assertEqual(len(hit), 1)
        self.assertIn("torch", hit[0].message)
        self.assertNotIn("requests", hit[0].message)

    def test_007_requirements_dev_name(self):
        self.assertTrue(self.has({"requirements-dev.txt": "scikit-learn\n"}, "MLH-007"))

    def test_007_negative_pinned(self):
        self.assertFalse(self.has({"requirements.txt": "torch==2.1.0\nnumpy==1.26.0  # ok\n"}, "MLH-007"))

    def test_007_negative_lockfile(self):
        self.assertFalse(self.has({"requirements.txt": "torch\n", "uv.lock": "x"}, "MLH-007"))

    def test_007_negative_non_ml(self):
        self.assertFalse(self.has({"requirements.txt": "requests\nflask\n"}, "MLH-007"))


class TestPythonVersion(Base):
    ML = {"a.py": SEEDED_NP}

    def test_008_positive(self):
        self.assertTrue(self.has(dict(self.ML), "MLH-008"))

    def test_008_negative_python_version_file(self):
        files = dict(self.ML)
        files[".python-version"] = "3.11\n"
        self.assertFalse(self.has(files, "MLH-008"))

    def test_008_negative_pyproject(self):
        files = dict(self.ML)
        files["pyproject.toml"] = '[project]\nrequires-python = ">=3.9"\n'
        self.assertFalse(self.has(files, "MLH-008"))

    def test_008_negative_dockerfile(self):
        files = dict(self.ML)
        files["Dockerfile"] = "FROM python:3.11\n"
        self.assertFalse(self.has(files, "MLH-008"))

    def test_008_negative_non_ml_project(self):
        self.assertFalse(self.has({"a.py": "print(1)\n"}, "MLH-008"))


def notebook(cells, outputs=False, counts=False, pad=0):
    out = []
    for i, src in enumerate(cells, 1):
        out.append({
            "cell_type": "code", "metadata": {},
            "execution_count": i if counts else None,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": ["hi\n"]}] if outputs else [],
            "source": src.splitlines(True),
        })
    if pad:
        out.append({"cell_type": "markdown", "metadata": {}, "source": ["x" * pad]})
    return json.dumps({"cells": out, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


class TestNotebook(Base):
    def msgs(self, nb):
        return [f.message for f in self.project({"n.ipynb": nb}).scan() if f.id == "MLH-009"]

    def test_009_outputs(self):
        self.assertTrue(any("outputs" in m for m in self.msgs(notebook(["x = 1"], outputs=True))))

    def test_009_execution_count(self):
        self.assertTrue(any("execution_count" in m for m in self.msgs(notebook(["x = 1"], counts=True))))

    def test_009_size(self):
        self.assertTrue(any("MB" in m for m in self.msgs(notebook(["x = 1"], pad=1100000))))

    def test_009_negative_clean(self):
        self.assertEqual(self.msgs(notebook(["x = 1"])), [])

    def test_009_invalid_json_is_skipped(self):
        self.assertEqual(self.msgs("{not json"), [])


def git(cwd, *args):
    subprocess.check_call(["git"] + list(args), cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@unittest.skipUnless(HAVE_GIT, "git not available")
class TestLargeArtifacts(Base):
    def repo(self, files, sizes):
        p = self.project(files)
        for rel, size in sizes.items():
            full = os.path.join(p.dir, rel)
            d = os.path.dirname(full)
            if d and not os.path.isdir(d):
                os.makedirs(d)
            with open(full, "wb") as f:
                f.truncate(size)
        git(p.dir, "init", "-q")
        git(p.dir, "add", "-A", "-f")
        return p

    def hits(self, p):
        return [f for f in p.scan() if f.id == "MLH-010"]

    def test_010_warn_for_model_extension(self):
        p = self.repo({}, {"model.pt": 300 * 1024})
        h = self.hits(p)
        self.assertEqual([x.severity for x in h], ["warn"])

    def test_010_warn_for_big_file(self):
        p = self.repo({}, {"blob.bin": 6 * 1024 * 1024})
        self.assertEqual([x.severity for x in self.hits(p)], ["warn"])

    def test_010_error_above_50mb(self):
        p = self.repo({}, {"big.ckpt": 51 * 1024 * 1024})
        self.assertEqual([x.severity for x in self.hits(p)], ["error"])

    def test_010_negative_small_files(self):
        p = self.repo({"a.py": "x = 1\n"}, {"tiny.pt": 1000, "notes.bin": 1024 * 1024})
        self.assertEqual(self.hits(p), [])

    def test_010_negative_lfs(self):
        p = self.repo({".gitattributes": "*.pt filter=lfs diff=lfs merge=lfs -text\n"},
                      {"model.pt": 300 * 1024})
        self.assertEqual(self.hits(p), [])

    def test_010_negative_dvc(self):
        p = self.repo({"model.pt.dvc": "outs: []\n"}, {"model.pt": 300 * 1024})
        self.assertEqual(self.hits(p), [])

    def test_010_negative_untracked(self):
        p = self.project({"a.py": "x = 1\n"})
        git(p.dir, "init", "-q")
        with open(os.path.join(p.dir, "model.pt"), "wb") as f:
            f.truncate(300 * 1024)
        self.assertEqual(self.hits(p), [])

    def test_010_negative_without_git(self):
        p = self.project({"a.py": "x = 1\n"})
        with open(os.path.join(p.dir, "model.pt"), "wb") as f:
            f.truncate(300 * 1024)
        self.assertEqual(self.hits(p), [])


class TestGitignore(Base):
    ML = {"a.py": SEEDED_NP, ".python-version": "3.11\n"}

    def msg(self, gitignore):
        files = dict(self.ML)
        if gitignore is not None:
            files[".gitignore"] = gitignore
        h = [f for f in self.project(files).scan() if f.id == "MLH-011"]
        return h[0].message if h else None

    def test_011_missing_file(self):
        m = self.msg(None)
        self.assertIn("wandb", m)
        self.assertIn("mlruns", m)

    def test_011_lists_only_missing(self):
        m = self.msg("data/\nwandb/\n*.ckpt\n")
        self.assertIn("mlruns", m)
        self.assertIn("checkpoints", m)
        self.assertIn(".ipynb_checkpoints", m)
        self.assertNotIn("wandb", m)
        self.assertNotIn("*.ckpt", m)

    def test_011_negative_complete(self):
        gi = "/data/\ncheckpoints/\nwandb/\nmlruns/\n*.ckpt\n.ipynb_checkpoints/\n"
        self.assertIsNone(self.msg(gi))

    def test_011_not_for_non_ml_projects(self):
        self.assertFalse(self.has({"a.py": "print(1)\n"}, "MLH-011"))


class TestSecrets(Base):
    def test_012_wandb_env_assignment(self):
        p = self.project({"a.py": 'WANDB_API_KEY = "%s"\n' % FAKE_WANDB})
        h = [f for f in p.scan() if f.id == "MLH-012"]
        self.assertEqual(len(h), 1)
        self.assertEqual(h[0].severity, "error")
        self.assertNotIn(FAKE_WANDB, h[0].message)
        self.assertIn(FAKE_WANDB[:4] + "***" + FAKE_WANDB[-2:], h[0].message)

    def test_012_environ_form(self):
        src = 'import os\nos.environ["OPENAI_API_KEY"] = "%s"\n' % FAKE_SK
        self.assertTrue(self.has({"a.py": src}, "MLH-012"))

    def test_012_hf_token_anywhere(self):
        self.assertTrue(self.has({"run.sh": "huggingface-cli login --token %s\n" % FAKE_HF}, "MLH-012"))

    def test_012_api_key_sk(self):
        self.assertTrue(self.has({"a.py": 'client = X(api_key="%s")\n' % FAKE_SK}, "MLH-012"))

    def test_012_notebook_escaped_quotes(self):
        nb = notebook(['api_key = "%s"' % FAKE_SK])
        self.assertTrue(self.has({"n.ipynb": nb}, "MLH-012"))

    def test_012_negative_placeholders_and_env(self):
        src = ('WANDB_API_KEY = "your-key-here"\n'
               'k = os.environ["OPENAI_API_KEY"]\n'
               'api_key = os.getenv("X")\n'
               'HF_TOKEN = "<token>"\n')
        self.assertFalse(self.has({"a.py": src}, "MLH-012"))

    def test_012_negative_env_example(self):
        self.assertFalse(self.has({".env.example": 'OPENAI_API_KEY="%s"\n' % FAKE_SK}, "MLH-012"))

    def test_012_masking(self):
        self.assertEqual(mlhygiene.mask("abcdefghijkl"), "abcd***kl")


class TestEval(Base):
    TRAIN = ("import torch\nimport torch.nn as nn\n"
             "class N(nn.Module):\n    pass\n"
             "for x in loader:\n    loss.backward()\n    optimizer.step()\n")

    def test_013_positive(self):
        self.assertTrue(self.has({"a.py": self.TRAIN}, "MLH-013"))

    def test_013_negative_eval(self):
        self.assertFalse(self.has({"a.py": self.TRAIN + "model.eval()\n"}, "MLH-013"))

    def test_013_negative_no_grad(self):
        self.assertFalse(self.has({"a.py": self.TRAIN + "with torch.no_grad():\n    pass\n"}, "MLH-013"))

    def test_013_negative_inference_mode(self):
        self.assertFalse(self.has({"a.py": self.TRAIN + "@torch.inference_mode()\ndef f():\n    pass\n"},
                                  "MLH-013"))

    def test_013_negative_without_torch(self):
        self.assertFalse(self.has({"a.py": "optimizer.step()\n"}, "MLH-013"))


def run_cli(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mlhygiene.main(args)
    return code, buf.getvalue()


class TestCli(Base):
    def test_exit_error_default(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n"})
        self.assertEqual(run_cli([p.dir])[0], 1)

    def test_exit_zero_when_only_warnings_and_fail_on_error(self):
        p = self.project({"a.py": "import numpy\n"})
        self.assertEqual(run_cli([p.dir])[0], 0)

    def test_fail_on_warn(self):
        p = self.project({"a.py": "import numpy\n"})
        self.assertEqual(run_cli([p.dir, "--fail-on", "warn"])[0], 1)

    def test_fail_on_none(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n"})
        self.assertEqual(run_cli([p.dir, "--fail-on", "none"])[0], 0)

    def test_info_never_fails(self):
        p = self.project({"a.py": "m = model.cuda()\n"})
        self.assertEqual(run_cli([p.dir, "--fail-on", "warn"])[0], 0)

    def test_clean_project(self):
        p = self.project({"a.py": "print(1)\n"})
        code, out = run_cli([p.dir])
        self.assertEqual(code, 0)
        self.assertIn("hygiene score: 100/100", out)

    def test_missing_path(self):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self.assertEqual(mlhygiene.main(["/definitely/not/here"]), 2)

    def test_json_output(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n"})
        code, out = run_cli([p.dir, "--format", "json"])
        data = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(data["tool"], "ml-hygiene")
        self.assertEqual(data["counts"]["error"], 1)
        self.assertEqual(data["score"], 85)
        f = data["findings"][0]
        self.assertEqual((f["id"], f["severity"], f["file"], f["line"]), ("MLH-004", "error", "a.py", 2))
        self.assertTrue(f["fix"])

    def test_text_output_shape(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n"})
        out = run_cli([p.dir])[1]
        self.assertIn("a.py:2  error  MLH-004", out)
        self.assertIn("    fix: ", out)

    def test_score_floor(self):
        src = "import pickle\n" + "x = pickle.load(f)\n" * 10
        p = self.project({"a.py": src})
        self.assertEqual(json.loads(run_cli([p.dir, "--format", "json"])[1])["score"], 0)

    def test_exclude_flag_and_ignore_file(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n",
                          "sub/b.py": "import pickle\ny = pickle.load(f)\n"})
        self.assertEqual(p.ids(), ["MLH-004", "MLH-004"])
        self.assertEqual(p.ids(["sub"]), ["MLH-004"])
        self.assertEqual(p.ids(["*.py"]), [])
        p.write(".mlhygieneignore", "# comment\nsub/\n")
        self.assertEqual(p.ids(), ["MLH-004"])

    def test_skip_dirs(self):
        p = self.project({"venv/x.py": "import pickle\nx = pickle.load(f)\n",
                          "node_modules/y.py": "import pickle\nx = pickle.load(f)\n"})
        self.assertEqual(p.ids(), [])

    def test_single_file_path(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n"})
        code, _ = run_cli([os.path.join(p.dir, "a.py")])
        self.assertEqual(code, 1)

    def test_list_checks(self):
        code, out = run_cli(["--list-checks"])
        self.assertEqual(code, 0)
        for i in range(1, 14):
            self.assertIn("MLH-%03d" % i, out)


class TestFilesMode(Base):
    def setUp(self):
        self._cwd = os.getcwd()
        self.addCleanup(os.chdir, self._cwd)

    def test_only_listed_files_are_scanned(self):
        p = self.project({"bad.py": "import pickle\nx = pickle.load(f)\n",
                          "other.py": "import pickle\ny = pickle.load(f)\n"})
        findings, n, _ = mlhygiene.scan(p.dir, only=["bad.py"])
        self.assertEqual(n, 1)
        self.assertEqual({f.file for f in findings}, {"bad.py"})

    def test_project_level_checks_skipped(self):
        p = self.project({"train.py": "import numpy as np\nimport torch\n",
                          "requirements.txt": "torch\n", "poetry.lock": ""})
        ids = [f.id for f in mlhygiene.scan(p.dir, only=["train.py", "requirements.txt"])[0]]
        self.assertNotIn("MLH-001", ids)
        self.assertNotIn("MLH-007", ids)  # lockfile exists in the project root
        self.assertNotIn("MLH-008", ids)

    def test_missing_skipped_and_excluded_files_ignored(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n",
                          "venv/b.py": "import pickle\nx = pickle.load(f)\n"})
        findings, n, _ = mlhygiene.scan(p.dir, only=["gone.py", "venv/b.py", "../x.py"])
        self.assertEqual((n, findings), (0, []))
        findings, n, _ = mlhygiene.scan(p.dir, ["a.py"], only=["a.py"])
        self.assertEqual(n, 0)

    def test_cli_files_flag(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n", "ok.py": "x = 1\n"})
        os.chdir(p.dir)
        code, out = run_cli(["--files", "ok.py"])
        self.assertEqual(code, 0)
        code, out = run_cli(["--files", "ok.py", "a.py"])
        self.assertEqual(code, 1)
        self.assertIn("a.py", out)

    def test_cli_files_flag_without_files_is_ok(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\n"})
        os.chdir(p.dir)
        self.assertEqual(run_cli(["--files"])[0], 0)

    def test_ignore_and_select(self):
        p = self.project({"a.py": "import pickle\nx = pickle.load(f)\nimport numpy\n"})
        code, out = run_cli([p.dir, "--format", "json"])
        ids = {f["id"] for f in json.loads(out)["findings"]}
        self.assertIn("MLH-004", ids)
        self.assertIn("MLH-001", ids)
        code, out = run_cli([p.dir, "--format", "json", "--ignore", "mlh-004, MLH-008"])
        ids = {f["id"] for f in json.loads(out)["findings"]}
        self.assertNotIn("MLH-004", ids)
        self.assertIn("MLH-001", ids)
        self.assertEqual(code, 0)  # the only error was ignored
        code, out = run_cli([p.dir, "--format", "json", "--select", "MLH-001"])
        self.assertEqual({f["id"] for f in json.loads(out)["findings"]}, {"MLH-001"})

    def test_unknown_id_is_usage_error(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = mlhygiene.main(["--ignore", "MLH-999"])
        self.assertEqual(code, 2)
        self.assertIn("MLH-999", err.getvalue())

    def test_multiple_paths_without_files_flag_is_error(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = mlhygiene.main(["a.py", "b.py"])
        self.assertEqual(code, 2)


class TestPreCommitConfig(unittest.TestCase):
    def test_hook_definition(self):
        text = open(os.path.join(ROOT, ".pre-commit-hooks.yaml"), encoding="utf-8").read()
        self.assertIn("id: ml-hygiene", text)
        self.assertIn("language: python", text)
        self.assertIn("entry: mlhygiene --files", text)
        pp = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
        self.assertIn('mlhygiene = "mlhygiene:main"', pp)


class TestSelfScan(unittest.TestCase):
    def test_own_repo_has_no_errors_or_warnings(self):
        findings = mlhygiene.scan(ROOT)[0]
        bad = [(f.file, f.line, f.id) for f in findings if f.severity in ("error", "warn")]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
