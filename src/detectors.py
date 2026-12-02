import pandas as pd

def detect_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    # "NONE" might be a legitimate category in some datasets. We won't automatically delete or replace anything.
    placeholders = {"UNKNOWN", "ERROR", "N/A", "NULL", "NONE"}
    results = []
    for col in df.columns:
        normalized_col = df[col].astype("string").str.strip().str.upper()
        matches = normalized_col.isin(placeholders)
        found = normalized_col[matches]
        counts = found.value_counts()
         
        for placeholder,count in counts.items():
            results.append({
                "Column": col,
                "Placeholder": placeholder,
                "Count": count
            })  
            
    return pd.DataFrame(results, columns=["Column", "Placeholder", "Count"])
            
            
def detect_numeric_strings(df: pd.DataFrame) -> pd.DataFrame:
    
    string_columns = df.select_dtypes(include=["object", "string"]).columns
    results = []
    for col in string_columns:
        original = df[col].notna().sum()

        converted = pd.to_numeric(df[col], errors="coerce")

        successful = converted.notna().sum()

        if original == 0:
            continue

        percentage = round((successful / original) * 100, 2)
    

        failed = df[col].notna() & converted.isna()
        invalid_count = failed.sum()
        
        if percentage >= 80:
            results.append({
                "Column": col,
                "Numeric %": percentage,
                "Invalid Count": invalid_count
            })
    return pd.DataFrame(
        results,
        columns=["Column", "Numeric %", "Invalid Count"]
        )
    
    
def detect_text_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    string_cols = df.select_dtypes(include=["object","string"]).columns
    for col in string_cols:
        series = df[col].astype("string")
        mask = series.notna() & (series != series.str.strip())
        
        counts = series[mask].value_counts()
        for value, count in counts.items():
            results.append({
                "Column" : col,
                "Value": value,
                "Count" : count
            })
        
    return pd.DataFrame(results,columns= ["Column", "Value", "Count"])



def detect_capitalization_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    string_cols = df.select_dtypes(include=["object", "string"]).columns

    for col in string_cols:
        series = df[col].astype("string")
        temp_series = series.str.lower()    

        groups = temp_series.dropna().unique()

        for group in groups:
            original_values = series[temp_series == group].unique()

            if len(original_values) > 1:
                for value in original_values:
                    count = (series == value).sum()

                    results.append({
                        "Column": col,
                        "Normalized Value": group,
                        "Original Value": value,
                        "Count": count
                    })

    return pd.DataFrame(
        results,
        columns=["Column", "Normalized Value", "Original Value", "Count"]
    )
        
        
def detect_multiple_spaces(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    string_cols = df.select_dtypes(include=["string", "object"]).columns

    for col in string_cols:
        temp_series = df[col].astype("string")
        normalized = temp_series.str.replace(r"\s+", " ", regex=True)

        # Find values that changed after normalization
        mask = temp_series.notna() & (temp_series != normalized)

        # Count each original value
        counts = temp_series[mask].value_counts()

        for value, count in counts.items():
            results.append({
                "Column": col,
                "Value": value,
                "Count": count
            })

    return pd.DataFrame(
        results,
        columns=["Column", "Value", "Count"]
    )



def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        series = df[col].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        mask = (series < lower_bound) | (series > upper_bound)

        outliers = series[mask].value_counts()

        for value, count in outliers.items():
            results.append({
                "Column": col,
                "Outlier Value": value,
                "Count": count,
                "Lower Bound": lower_bound,
                "Upper Bound": upper_bound
            })

    return pd.DataFrame(
        results,
        columns=[
            "Column", "Outlier Value", "Count",
            "Lower Bound", "Upper Bound"
        ]
    )
    
    
    
    
    
    
    
from loader import load_dataset,DATA_PATH
from pathlib import Path

path = Path(DATA_PATH)
df = load_dataset(path)
# print(detect_capitalization_inconsistencies(df))
test_df = pd.DataFrame({
    "Payment Method": ["Cash", "cash", "CASH", "Card", "CARD", "Online"]
})

print(detect_capitalization_inconsistencies(test_df))