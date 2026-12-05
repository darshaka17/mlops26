"""One-shot batch training from S3 into the shared model volume."""

import json
import os
from pathlib import Path

from model_utils import evaluate, make_pipeline, prepare_data, read_s3_csv, save_model, split_data


def main() -> None:
    data = prepare_data(read_s3_csv())
    X_train, X_test, y_train, y_test = split_data(data)
    model = make_pipeline()
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    output = Path(os.getenv("MODEL_PATH", "/artifacts/model.pkl"))
    save_model(model, output)
    print(json.dumps({"rows": len(data), "train": len(X_train), "test": len(X_test), "metrics": metrics, "model_path": str(output)}), flush=True)


if __name__ == "__main__":
    main()
