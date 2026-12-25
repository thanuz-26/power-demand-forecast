from pathlib import Path

import lightgbm as lgb
import pandas as pd

FEATURES_PATH = Path("data/processed/features.parquet")
MODEL_PATH = Path("models/lightgbm.txt")

TARGET = "load_mwh"
BASELINE = "lag_168"
TRAIN_END = "2024-12-31"
TEST_START = "2025-01-01"

PARAMS = {
    "num_leaves": 31,
    "n_estimators": 1500,
    "learning_rate": 0.05,
    "random_state": 42,
    "verbose": -1,
}


def train_model(train: pd.DataFrame) -> lgb.LGBMRegressor:
    """Fit LightGBM on every column except the target."""
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train.drop(columns=TARGET), train[TARGET])
    return model


def score(real: pd.Series, guess: pd.Series) -> dict[str, float]:
    """Return the average error in MWh and in percent."""
    error = (real - guess).abs()
    return {"mae_mwh": error.mean(), "mape_pct": (error / real).mean() * 100}


def main() -> None:
    features = pd.read_parquet(FEATURES_PATH)
    train = features.loc[:TRAIN_END]
    test = features.loc[TEST_START:]

    model = train_model(train)
    prediction = pd.Series(model.predict(test.drop(columns=TARGET)), index=test.index)

    results = pd.DataFrame(
        {
            "baseline": score(test[TARGET], test[BASELINE]),
            "model": score(test[TARGET], prediction),
        }
    )
    print("train hours:", len(train), " test hours:", len(test))
    print(results.round(2))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(MODEL_PATH)
    print("saved", MODEL_PATH)


if __name__ == "__main__":
    main()