import pandas as pd

VAL_START = pd.Timestamp("2025-07-01")
TEST_START = pd.Timestamp("2026-01-01")

def load_days():
    df = pd.read_csv("data/processed/city_days.csv", parse_dates=["date"])
    return df.sort_values(["city", "date"]).reset_index(drop=True)

def split(df):
    train = df[df["date"] < VAL_START]
    val = df[(df["date"] >= VAL_START) & (df["date"] < TEST_START)]
    return train, val

# Only for the final check on Day 18. Never use it to choose or tune a model.
def test_part(df):
    return df[df["date"] >= TEST_START]

def show(name, part, total):
    first = part["date"].min().date()
    last = part["date"].max().date()
    share = 100 * len(part) / total
    print(f"{name:<6} {first} to {last}  {len(part):>6} city-days  {share:4.1f}%")

if __name__ == "__main__":
    df = load_days()
    train, val = split(df)
    test = test_part(df)
    assert len(train) + len(val) + len(test) == len(df), "some days are in no part"

    for name, part in [("train", train), ("val", val), ("test", test)]:
        show(name, part, len(df))
    counts = pd.DataFrame({
        "train": train["city"].value_counts(),
        "val": val["city"].value_counts(),
        "test": test["city"].value_counts(),
    }).sort_index()
    assert counts.notna().all().all(), "a city has no days in one part"
    print(counts)
