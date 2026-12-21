import os
import string
import tempfile

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, indexes

from mlops_exam.dataload import (
    DEFAULT_TITANIC_COLUMNS,
    load_titanic_dataset,
)

# ==========================================
# СТРАТЕГИИ ДЛЯ PROPERTY-BASED ТЕСТИРОВАНИЯ
# ==========================================

# Безопасная стратегия для генерации строк, которые гарантированно можно записать в UTF-8 CSV
# Используем латинские буквы, цифры и типичные символы из датасета Титаника (пробел, точка, запятая, дефис, слэш)
safe_text_strategy = st.text(alphabet=string.ascii_letters + string.digits + " .,-/")

# Улучшенная стратегия: генерирует данные, не только безопасные для кодировки, но и семантически близкие к реальным
titanic_columns_strategy = [
    column('PassengerId', dtype=int),
    column('Survived', elements=st.sampled_from([0, 1])),
    column('Pclass', elements=st.sampled_from([1, 2, 3])),
    column('Name', elements=safe_text_strategy),
    column('Sex', elements=st.sampled_from(['male', 'female'])),
    column('Age', dtype=float),
    column('SibSp', dtype=int),
    column('Parch', dtype=int),
    column('Ticket', elements=safe_text_strategy),
    column('Fare', dtype=float),
    column('Cabin', elements=safe_text_strategy),
    column('Embarked', elements=st.sampled_from(['S', 'C', 'Q', ''])),
]

# ==========================================
# 1. Unit Tests
# ==========================================

def test_load_titanic_dataset_success():
    """Тест успешной загрузки валидного датасета."""
    df = pd.DataFrame({
        'PassengerId': [1, 2], 'Survived': [0, 1], 'Pclass': [3, 1],
        'Name': ['Braund, Mr.', 'Cumings, Mrs.'], 'Sex': ['male', 'female'],
        'Age': [22.0, 38.0], 'SibSp': [1, 1], 'Parch': [0, 0],
        'Ticket': ['A/5 21171', 'PC 17599'], 'Fare': [7.25, 71.28],
        'Cabin': ['', 'C85'], 'Embarked': ['S', 'C']
    })
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        df.to_csv(f.name, index=False)
        temp_path = f.name
        
    try:
        result = load_titanic_dataset(temp_path)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert list(result.columns) == list(df.columns)
    finally:
        os.unlink(temp_path)


def test_load_titanic_dataset_file_not_found():
    """Тест обработки отсутствия файла."""
    with pytest.raises(FileNotFoundError, match="Файл датасета не найден"):
        load_titanic_dataset("non_existent_file.csv")


def test_load_titanic_dataset_missing_columns():
    """Тест обработки отсутствия необходимых колонок (labels)."""
    df = pd.DataFrame({'PassengerId': [1], 'Name': ['Test']})
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        df.to_csv(f.name, index=False)
        temp_path = f.name
        
    try:
        with pytest.raises(ValueError, match="Отсутствуют необходимые колонки"):
            load_titanic_dataset(temp_path)
    finally:
        os.unlink(temp_path)


def test_load_titanic_dataset_custom_columns():
    """Тест проверки пользовательского списка необходимых колонок."""
    df = pd.DataFrame({'PassengerId': [1], 'Survived': [0], 'CustomCol': [100]})
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        df.to_csv(f.name, index=False)
        temp_path = f.name
        
    try:
        result = load_titanic_dataset(temp_path, required_columns=['PassengerId', 'Survived', 'CustomCol'])
        assert 'CustomCol' in result.columns
    finally:
        os.unlink(temp_path)


# ==========================================
# 2. Property-based tests
# ==========================================

@given(data_frames(columns=titanic_columns_strategy, index=indexes(dtype=int, min_size=1, max_size=100)))
@settings(max_examples=50)
def test_property_load_valid_titanic_dataset_preserves_shape_and_columns(df):
    """
    Свойство: Для любого корректно сгенерированного CSV с нужными колонками,
    функция возвращает DataFrame с тем же количеством строк и всеми требуемыми колонками.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        df.to_csv(f.name, index=False)
        temp_path = f.name
        
    try:
        result = load_titanic_dataset(temp_path)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(df)
        for col in DEFAULT_TITANIC_COLUMNS:
            assert col in result.columns
    finally:
        os.unlink(temp_path)


@given(data_frames(columns=[column('PassengerId', dtype=int), column('Name', elements=safe_text_strategy)], index=indexes(dtype=int, min_size=1, max_size=10)))
@settings(max_examples=20)
def test_property_missing_required_column_raises_value_error(df):
    """
    Свойство: Если в данных отсутствует хотя бы одна необходимая колонка,
    функция всегда вызывает ValueError, независимо от содержимого данных.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        df.to_csv(f.name, index=False)
        temp_path = f.name
        
    try:
        with pytest.raises(ValueError):
            load_titanic_dataset(temp_path)
    finally:
        os.unlink(temp_path)
