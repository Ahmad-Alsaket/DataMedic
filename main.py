from pathlib import Path
from src.loader import load_dataset,DATA_PATH
from src.profiler import profile_dataset
from src.detectors import detect_placeholders, detect_numeric_strings

def main():
    """Load the cafe sales CSV, profile it and print each part of the report."""
    path = Path(DATA_PATH)

    df = load_dataset(path)
    report = profile_dataset(df)

    for name, result in report.items():
        print(f"\n--- {name} ---")
        print(result)
        
    print(df["Quantity"].value_counts(dropna=False).head(15))

    print("\n--- placeholders ---")
    print(detect_placeholders(df))

    print("\n--- numeric strings ---")
    print(detect_numeric_strings(df))

if __name__ == "__main__":
    main()