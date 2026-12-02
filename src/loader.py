import pandas as pd
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_PATH / 'data' / 'dirty_cafe_sales.csv'

def load_dataset(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Common file problems are turned into a ValueError with a readable
    message. The original error is kept as the cause (`from e`).

    Args:
        path: Path to the CSV file.

    Returns:
        The CSV contents as a DataFrame.

    Raises:
        ValueError: If the file doesn't exist, is empty, is malformed,
            or has an encoding problem.
    """
    try:
        df = pd.read_csv(path)
        return df

    except FileNotFoundError as e:
         raise ValueError("The selected CSV file could not be found.") from e

    except pd.errors.EmptyDataError as e:
       raise ValueError("The selected CSV is empty.") from e

    except pd.errors.ParserError as e:
        raise ValueError("The selected CSV is malformed.") from e

    except UnicodeDecodeError as e:
        raise ValueError("Encoding problem") from e

    
