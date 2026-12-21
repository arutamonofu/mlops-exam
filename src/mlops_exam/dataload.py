from pathlib import Path

import pandas as pd

DEFAULT_TITANIC_COLUMNS = [
    'PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 
    'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'
]

def load_titanic_dataset(file_path: str | Path, required_columns: list[str] | None = None) -> pd.DataFrame:
    """
    Загружает датасет Titanic из CSV файла и проверяет наличие необходимых колонок (labels).
    
    Args:
        file_path: Путь к CSV файлу.
        required_columns: Список названий колонок, которые должны присутствовать в датасете.
                          По умолчанию использует стандартный набор колонок Titanic.
                          
    Returns:
        pd.DataFrame: Загруженный и валидированный датасет.
        
    Raises:
        FileNotFoundError: Если файл по указанному пути не существует.
        ValueError: Если в датасете отсутствуют необходимые колонки.
    """
    if required_columns is None:
        required_columns = DEFAULT_TITANIC_COLUMNS
        
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {file_path}")
        
    df = pd.read_csv(file_path)
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Отсутствуют необходимые колонки: {missing_columns}")
        
    return df


def main() -> None:
    load_titanic_dataset(file_path="data/raw/train.csv")


if __name__ == "__main__":
    main()