import pandas as pd



def get_dataset_shape(df : pd.DataFrame) -> tuple[int, int]:
    """Return the size of the dataset.

    Args:
        df: The dataset to measure.

    Returns:
        A tuple of (number of rows, number of columns).
    """
    row,col = df.shape
    return row,col

def get_unique_counts(df: pd.DataFrame) -> pd.Series:
    """Count how many distinct values each column has.

    Missing values (NaN) are not counted as a value.

    Args:
        df: The dataset to inspect.

    Returns:
        A Series indexed by column name with the number of unique values.
    """
    return df.nunique()

def get_column_types(df : pd.DataFrame) -> pd.Series:
    """Get the data type pandas assigned to each column.

    Args:
        df: The dataset to inspect.

    Returns:
        A Series indexed by column name with each column's dtype
        (e.g. int64, float64, object).
    """
    return df.dtypes


def get_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Count the missing (NaN) values in each column.

    If the dataset has no rows, every percentage is 0.0 so we never
    divide by zero.

    Args:
        df: The dataset to inspect.

    Returns:
        A DataFrame with one row per column and the columns
        "Column", "Missing Count" and "Missing %" (rounded to 2 decimals).
    """
    missing_per_col = df.isna().sum()

    if len(df) == 0:
        missing_percent = pd.Series(0.0, index=df.columns)
    else:
        missing_percent = round((missing_per_col / len(df)) * 100, 2)

    data = pd.DataFrame({
        "Missing Count": missing_per_col,
        "Missing %": missing_percent
    })

    data.index.name = "Column"
    return data.reset_index()


def get_duplicate_count(df: pd.DataFrame) -> int:
    """Count rows that are exact copies of an earlier row.

    A row only counts as a duplicate if every column matches. The first
    occurrence is not counted, only the repeats.

    Args:
        df: The dataset to inspect.

    Returns:
        The number of fully duplicated rows.
    """
    fully_duplicated = df.duplicated().sum()
    return int(fully_duplicated) 
    
def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Get basic statistics for the numeric columns.

    Only columns pandas already sees as numbers are included. A column
    with text mixed in (like "ERROR") is stored as object and is skipped.

    Args:
        df: The dataset to inspect.

    Returns:
        The output of DataFrame.describe() (count, mean, std, min,
        quartiles, max) for numeric columns, or an empty DataFrame if
        there are no numeric columns.
    """
    numeric_cols = df.select_dtypes(include="number")

    if numeric_cols.shape[1] == 0:
        return pd.DataFrame()

    return numeric_cols.describe()  

def get_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Build one table describing every column.

    Combines get_column_types, get_missing_values and get_unique_counts.

    Args:
        df: The dataset to inspect.

    Returns:
        A DataFrame with one row per column and the columns
        "Column", "Dtype", "Missing Count", "Missing %" and "Unique".
    """
    column_types = get_column_types(df)
    missing_values = get_missing_values(df)
    unique_counts = get_unique_counts(df)

    summary = pd.DataFrame({
        "Column": df.columns,
        "Dtype": column_types.astype(str).values,
        "Missing Count": missing_values["Missing Count"].values,
        "Missing %": missing_values["Missing %"].values,
        "Unique": unique_counts.values
    })

    return summary
    
def profile_dataset(df: pd.DataFrame) -> dict[str, object]:
    """Run every profiling check and collect the results.

    This is the main entry point of the profiler.

    Args:
        df: The dataset to profile.

    Returns:
        A dict with the keys:
            "shape": (rows, columns) tuple
            "column_summary": per-column table from get_column_summary
            "duplicates": number of fully duplicated rows
            "numeric_summary": describe() table for numeric columns
    """
    data_info = {
        "shape": get_dataset_shape(df),
        "column_summary": get_column_summary(df),
        "duplicates": get_duplicate_count(df),
        "numeric_summary": get_numeric_summary(df)
    }

    return data_info


