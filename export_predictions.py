"""Export two held-out prediction samples for the Streamlit dashboard."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import load_model, prepare_data, read_s3_csv, split_data


def export(model_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]:
    data = prepare_data(read_s3_csv())
    _, X_test, _, _ = split_data(data)
    snapshots = data.loc[X_test.index, "snapshot_date"]
    dates = sorted(snapshots.dropna().unique())
    if len(dates) < 2:
        raise ValueError("Для сравнения нужны минимум две даты снимка")
    predictions = np.asarray(load_model(model_path).predict(X_test), dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("Модель вернула нечисловые прогнозы")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = (output_dir / "predictions_baseline.csv", output_dir / "predictions_current.csv")
    for snapshot, path in zip((dates[0], dates[-1]), paths):
        mask = snapshots.to_numpy() == snapshot
        pd.DataFrame({"prediction": predictions[mask]}).to_csv(path, index=False)
        print(f"{snapshot}: {mask.sum()} прогнозов -> {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model.pkl")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    export(args.model, args.output_dir)
