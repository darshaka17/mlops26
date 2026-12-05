import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api import create_app
from model_utils import FEATURES, load_model, make_pipeline, prepare_data, read_s3_csv, save_model, split_data


def small_data():
    rows = []
    for i in range(12):
        rows.append({
            "listing_id": i,
            "latitude": 51.4 + i * 0.01,
            "longitude": -0.2,
            "accommodates": i % 4 + 1,
            "bathrooms": None if i == 2 else 1.0,
            "bedrooms": 1.0,
            "beds": 1.0,
            "minimum_nights": 2.0,
            "neighbourhood_cleansed": "A" if i % 2 else "B",
            "property_type": "Entire rental unit",
            "room_type": "Entire home/apt",
            "price": float(80 + i * 10),
        })
    return pd.DataFrame(rows)


class FakeS3:
    def __init__(self, data):
        self.data = data

    def get_object(self, *, Bucket, Key):
        assert (Bucket, Key) == ("bucket", "prepared/listings.csv")
        return {"Body": io.BytesIO(self.data.to_csv(index=False).encode())}


def test_s3_read_and_prepare_without_network():
    source = small_data()
    with_duplicate = pd.concat([source, source.head(1)], ignore_index=True)
    loaded = read_s3_csv("bucket", "prepared/listings.csv", client=FakeS3(with_duplicate))
    prepared = prepare_data(loaded)
    assert len(prepared) == len(source)
    assert prepared["price"].min() > 0


def test_pipeline_transformations_and_prediction_count():
    data = small_data()
    X_train, X_test, y_train, _ = split_data(data, test_size=0.25)
    model = make_pipeline(max_iter=5)
    model.fit(X_train, y_train)
    assert len(model.predict(X_test)) == len(X_test)
    assert np.isfinite(model.predict(X_test)).all()
    assert model.named_steps["preprocess"].transform(X_test).shape[0] == len(X_test)


def test_pipeline_save_load_preserves_predictions(tmp_path):
    data = small_data()
    model = make_pipeline(max_iter=5).fit(data[FEATURES], data["price"])
    path = tmp_path / "model.pkl"
    save_model(model, path)
    loaded = load_model(path)
    np.testing.assert_allclose(model.predict(data[FEATURES]), loaded.predict(data[FEATURES]))


def test_predict_endpoint_without_running_docker():
    class StubModel:
        def predict(self, frame):
            assert list(frame.columns) == FEATURES
            return np.array([123.5])

    with TestClient(create_app(model=StubModel())) as client:
        row = small_data().iloc[0][FEATURES].to_dict()
        response = client.post("/predict", json=row)
    assert response.status_code == 200
    assert response.json() == {"prediction": 123.5}
