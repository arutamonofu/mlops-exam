import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from mlops_exam.preprocessing import build_preprocessor


def prepare_data(
    input_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    data = pd.read_csv(input_path)

    train, val = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify=data["Survived"],
    )

    X_train = train.drop(columns=["Survived", "PassengerId"])
    X_val = val.drop(columns=["Survived", "PassengerId"])

    preprocessor = build_preprocessor()

    train_features = preprocessor.fit_transform(X_train)
    val_features = preprocessor.transform(X_val)

    columns = [f"feature_{i}" for i in range(train_features.shape[1])]

    train_processed = pd.DataFrame(
        train_features,
        columns=columns,
    )
    val_processed = pd.DataFrame(
        val_features,
        columns=columns,
    )

    train_processed["Survived"] = train["Survived"].to_numpy()
    val_processed["Survived"] = val["Survived"].to_numpy()

    output_dir.mkdir(parents=True, exist_ok=True)

    train_processed.to_csv(output_dir / "train.csv", index=False)
    val_processed.to_csv(output_dir / "val.csv", index=False)

    joblib.dump(
        preprocessor,
        output_dir / "preprocessor.joblib",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--params",
        type=Path,
        default=Path("params.yaml"),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/train.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--random-state", type=int, default=None)

    args = parser.parse_args()

    prepare_params = {}
    if args.params.exists():
        loaded = yaml.safe_load(args.params.read_text(encoding="utf-8")) or {}
        prepare_params = loaded.get("prepare", {})

    test_size = (
        args.test_size
        if args.test_size is not None
        else float(prepare_params.get("test_size", 0.2))
    )
    random_state = (
        args.random_state
        if args.random_state is not None
        else int(prepare_params.get("random_state", 42))
    )

    prepare_data(
        args.input,
        args.output_dir,
        test_size,
        random_state,
    )


if __name__ == "__main__":
    main()
