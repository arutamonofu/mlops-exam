"""End-to-end test of the DVC pipeline: load -> preprocess -> train -> evaluate.

The test copies the pipeline (dvc.yaml, params.yaml, the code its stages depend
on) into an empty folder, puts a synthetic Titanic dataset into data/raw/ and
runs `dvc repro` there, exactly as a team member would. It needs no remote, no
keys and no network: the real data stays in B2, and the synthetic data has the
same columns, the same kinds of gaps and a known survival pattern.

What the pipeline must produce (the contract; change the constants below if the
team names things differently):

* at least four stages in a chain from data/raw: each stage after the first
  consumes something an earlier stage produced;
* MODEL, an ONNX classifier with the input "float_input", as
  mlops_exam.evaluation.create_submission expects;
* METRICS, a JSON object with accuracy, precision, recall and f1 in [0, 1], the
  keys of mlops_exam.evaluation.compute_metrics;
* SUBMISSION, a Kaggle submission: PassengerId and Survived for every test row.

Until dvc.yaml is in the repository the tests are skipped.
"""

import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DVC_YAML = ROOT / "dvc.yaml"

RAW_DATA = "data/raw"
MIN_STAGES = 4
MODEL = "models/model.onnx"
MODEL_INPUT = "float_input"
METRICS = "reports/metrics.json"
METRIC_NAMES = {"accuracy", "precision", "recall", "f1"}
SUBMISSION = "reports/submission.csv"

N_TRAIN = 800
N_TEST = 200
# The synthetic data is generated so that sex, class and age decide survival;
# on a hold-out fifth the notebook's pipeline scores 0.75-0.86, a majority guess 0.5.
MIN_ACCURACY = 0.65

pytestmark = pytest.mark.skipif(not DVC_YAML.exists(), reason="dvc.yaml is not in the repo yet")


# --- synthetic data -------------------------------------------------------

FEATURES = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked"]
SURNAMES = ["Smith", "Brown", "Andersson", "Sage", "Goodwin", "Johnson", "Carter", "Allison"]
GIVEN = {"female": ["Mary", "Anna", "Laina", "Helen"], "male": ["John", "William", "Karl", "Owen"]}


def make_passengers(n: int, first_id: int, seed: int, *, train: bool) -> list[dict]:
    """Titanic-like rows: families share a ticket, ~20% of ages and most cabins
    are missing, and women, children and the upper classes survive more often.
    Test rows also carry titles the training rows never show (Dona, Capt)."""
    rng = random.Random(seed)
    rows: list[dict] = []
    ticket = 1000 * (seed + 1)
    while len(rows) < n:
        size = rng.choices([1, 2, 3, 4, 6], weights=[60, 20, 10, 6, 4])[0]
        pclass = rng.choices([1, 2, 3], weights=[24, 21, 55])[0]
        surname = rng.choice(SURNAMES)
        ticket += 1
        fare = {1: 60.0, 2: 20.0, 3: 8.0}[pclass] * rng.uniform(0.6, 1.8) * size
        has_cabin = rng.random() < {1: 0.8, 2: 0.15, 3: 0.03}[pclass]
        cabin = rng.choice("ABCDE" if pclass == 1 else "DEFG") + str(rng.randint(1, 120))
        embarked = rng.choices(["S", "C", "Q"], weights=[72, 19, 9])[0]
        for member in range(min(size, n - len(rows))):
            sex = "female" if rng.random() < 0.36 else "male"
            child = size > 2 and member >= 2
            if child:
                title = "Miss" if sex == "female" else "Master"
            elif sex == "female":
                title = rng.choices(["Mrs", "Miss", "Mlle", "Ms"], weights=[50, 44, 3, 3])[0]
            else:
                title = rng.choices(["Mr", "Dr", "Rev"], weights=[94, 3, 3])[0]
            if not train and rng.random() < 0.03:
                title = rng.choice(["Dona", "Capt"])
            age = rng.uniform(1, 12) if child else rng.uniform(16, 70)
            score = 1.8 * (sex == "female") - 0.9 * (pclass - 2) + 1.5 * child - 0.6 * (size > 4)
            row = {
                "PassengerId": first_id + len(rows),
                "Pclass": pclass,
                "Name": f"{surname}, {title}. {rng.choice(GIVEN[sex])}",
                "Sex": sex,
                "Age": "" if rng.random() < 0.2 else round(age, 1),
                "SibSp": min(size - 1, 1) if not child else size - 3,
                "Parch": 0 if size == 1 else (2 if child else size - 2),
                "Ticket": str(ticket),
                "Fare": round(fare, 4),
                "Cabin": cabin if has_cabin else "",
                "Embarked": embarked,
            }
            if train:
                row["Survived"] = int(rng.random() < 1 / (1 + math.exp(-2.2 * (score - 0.6))))
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_raw_data(workspace: Path) -> list[dict]:
    """Synthetic train.csv and test.csv, with the gaps of the real files: two
    missing ports in train, one missing fare in test. Returns the test rows."""
    train = make_passengers(N_TRAIN, 1, seed=1, train=True)
    test = make_passengers(N_TEST, N_TRAIN + 1, seed=2, train=False)
    train[3]["Embarked"] = train[40]["Embarked"] = ""
    test[5]["Fare"] = ""
    raw = workspace / "data" / "raw"
    write_csv(raw / "train.csv", train, ["PassengerId", "Survived", *FEATURES])
    write_csv(raw / "test.csv", test, ["PassengerId", *FEATURES])
    return test


# --- running the pipeline -------------------------------------------------


def stages() -> dict[str, dict]:
    return yaml.safe_load(DVC_YAML.read_text(encoding="utf-8"))["stages"]


def paths(stage: dict, *keys: str) -> list[str]:
    """Paths listed under the given keys of a stage, without the options an
    output can carry (`- reports/metrics.json: {cache: false}`)."""
    return [
        next(iter(item)) if isinstance(item, dict) else item
        for key in keys
        for item in stage.get(key, [])
    ]


def outputs(stage: dict) -> list[str]:
    """Everything a stage writes: DVC lists metrics and plots apart from outs."""
    return paths(stage, "outs", "metrics", "plots")


def inside(path: str, output: str) -> bool:
    return path == output or path.startswith(output.rstrip("/") + "/")


def dvc(workspace: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run DVC in the workspace with this test's Python first on PATH, so that the
    stages' `python -m ...` commands use the project's environment and the code
    copied into the workspace."""
    env = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        "PYTHONPATH": str(workspace / "src"),
        "DVC_NO_ANALYTICS": "1",
    }
    return subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )


def build_workspace(workspace: Path) -> list[dict]:
    """Copy the pipeline and its code into an empty folder with synthetic data."""
    workspace.mkdir()
    shutil.copy2(DVC_YAML, workspace / "dvc.yaml")
    if (ROOT / "params.yaml").exists():
        shutil.copy2(ROOT / "params.yaml", workspace / "params.yaml")
    shutil.copytree(ROOT / "src", workspace / "src", ignore=shutil.ignore_patterns("__pycache__"))
    # Anything else a stage depends on that lives in the repo (configs, scripts),
    # but not the data, which the test provides.
    for stage in stages().values():
        for dep in paths(stage, "deps"):
            source, target = ROOT / dep, workspace / dep
            if dep.startswith("data/") or target.exists() or not source.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
    test_rows = write_raw_data(workspace)
    init = dvc(workspace, "init", "--no-scm")
    assert init.returncode == 0, init.stderr
    return test_rows


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[dict]]:
    """The pipeline reproduced once, shared by the checks below."""
    workspace = tmp_path_factory.mktemp("e2e") / "project"
    test_rows = build_workspace(workspace)
    result = dvc(workspace, "repro")
    assert result.returncode == 0, f"dvc repro failed:\n{result.stdout}\n{result.stderr}"
    return workspace, test_rows


# --- the checks -----------------------------------------------------------


def test_stages_form_a_chain_from_raw_data_to_the_submission() -> None:
    pipeline = list(stages().items())
    assert len(pipeline) >= MIN_STAGES
    first_name, first = pipeline[0]
    assert any(inside(dep, RAW_DATA) or inside(RAW_DATA, dep) for dep in paths(first, "deps")), (
        f"{first_name} does not read {RAW_DATA}"
    )
    produced: list[str] = outputs(first)
    for name, stage in pipeline[1:]:
        used = paths(stage, "deps")
        assert any(inside(dep, out) for dep in used for out in produced), (
            f"{name} does not depend on anything an earlier stage produces"
        )
        produced += outputs(stage)
    for artifact in (MODEL, METRICS, SUBMISSION):
        assert any(inside(artifact, out) for out in produced), f"no stage produces {artifact}"


@pytest.mark.slow
def test_repro_produces_model_metrics_and_submission(run: tuple[Path, list[dict]]) -> None:
    workspace, _ = run
    onnxruntime = pytest.importorskip("onnxruntime")
    session = onnxruntime.InferenceSession(str(workspace / MODEL))
    assert [model_input.name for model_input in session.get_inputs()] == [MODEL_INPUT]
    metrics = json.loads((workspace / METRICS).read_text(encoding="utf-8"))
    assert set(metrics) >= METRIC_NAMES
    for name in METRIC_NAMES:
        assert 0.0 <= metrics[name] <= 1.0, (name, metrics[name])


@pytest.mark.slow
def test_model_learns_the_survival_pattern(run: tuple[Path, list[dict]]) -> None:
    workspace, _ = run
    metrics = json.loads((workspace / METRICS).read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= MIN_ACCURACY, metrics


@pytest.mark.slow
def test_submission_answers_every_test_passenger(run: tuple[Path, list[dict]]) -> None:
    workspace, test_rows = run
    submission = read_csv(workspace / SUBMISSION)
    assert list(submission[0]) == ["PassengerId", "Survived"]
    assert [row["PassengerId"] for row in submission] == [str(r["PassengerId"]) for r in test_rows]
    # Includes the passenger without a fare and those with unseen titles.
    assert {row["Survived"] for row in submission} <= {"0", "1"}


@pytest.mark.slow
def test_nothing_left_to_reproduce(run: tuple[Path, list[dict]]) -> None:
    workspace, _ = run
    status = dvc(workspace, "status", "--json")
    assert status.returncode == 0, status.stderr
    assert json.loads(status.stdout) == {}


@pytest.mark.slow
def test_pipeline_is_reproducible(
    run: tuple[Path, list[dict]], tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A second run from scratch gives the same metrics and the same answers."""
    first, _ = run
    second = tmp_path_factory.mktemp("e2e-again") / "project"
    build_workspace(second)
    result = dvc(second, "repro")
    assert result.returncode == 0, result.stderr
    for artifact in (METRICS, SUBMISSION):
        assert (second / artifact).read_bytes() == (first / artifact).read_bytes(), artifact
