"""Загрузка данных UCI и единые разбиения для пяти лабораторных."""

from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split


ROOT = Path(__file__).resolve().parent
SEED = 42
CAT = ['codec', 'o_codec']
SOURCES = {
    'Sensorless_drive_diagnosis.txt': (
        'https://archive.ics.uci.edu/static/public/325/dataset+for+sensorless+drive+diagnosis.zip'
    ),
    'transcoding_mesurment.tsv': (
        'https://archive.ics.uci.edu/static/public/335/online+video+characteristics+and+transcoding+time+dataset.zip'
    ),
}


def data_file(name):
    """Кэшируем только нужный файл из каждого архива UCI."""
    path = ROOT / '.data' / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            archive = Path(temporary) / 'source.zip'
            extracted = Path(temporary) / name
            with urlopen(SOURCES[name], timeout=120) as response, archive.open('wb') as output:
                copyfileobj(response, output)
            with ZipFile(archive) as zipped, zipped.open(name) as source, extracted.open('wb') as output:
                copyfileobj(source, output)
            extracted.replace(path)
    return path


@dataclass
class TaskData:
    task: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    cv: list
    groups_total: int | None = None
    groups_train: int | None = None
    groups_test: int | None = None
    duplicates_removed: int = 0


def load_classification():
    data = pd.read_csv(data_file('Sensorless_drive_diagnosis.txt'), sep=r'\s+', header=None)
    if data.shape[1] != 49 or set(data.iloc[:, -1]) != set(range(1, 12)):
        raise ValueError('Ожидались 48 признаков и классы от 1 до 11.')
    rows_before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    X = data.iloc[:, :-1].set_axis([f'x{i:02d}' for i in range(1, 49)], axis=1)
    y = data.iloc[:, -1].rename('class')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y,
    )
    cv = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X_train, y_train))
    return TaskData('classification', X_train, X_test, y_train, y_test, cv,
                    duplicates_removed=rows_before - len(data))


def load_regression():
    data = pd.read_csv(data_file('transcoding_mesurment.tsv'), sep='\t')
    if not {'id', 'utime', 'umem', *CAT}.issubset(data.columns):
        raise ValueError('Формат таблицы UCI 335 отличается от ожидаемого.')
    rows_before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    X = data.drop(columns=['id', 'utime', 'umem'])
    y = data['utime']
    groups = data['id']
    if groups.isna().any() or y.isna().any():
        raise ValueError('Для группового разбиения нужны заполненные id и utime.')
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, groups))
    groups_train, groups_test = groups.iloc[train], groups.iloc[test]
    if set(groups_train) & set(groups_test):
        raise ValueError('Один и тот же видеофайл попал в train и test.')
    cv = list(GroupKFold(3).split(X.iloc[train], y.iloc[train], groups_train))
    return TaskData('regression', X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test], cv,
                    groups.nunique(), groups_train.nunique(), groups_test.nunique(),
                    rows_before - len(data))


def load_datasets():
    datasets = [load_classification(), load_regression()]
    for data in datasets:
        if not np.isfinite(data.y_train).all() or not np.isfinite(data.y_test).all():
            raise ValueError(f'Некорректная целевая переменная: {data.task}')
    return datasets


def video_features(X):
    """Признаки из настроек перекодирования, известных до запуска."""
    def ratio(numerator, denominator):
        return numerator / denominator.where(denominator != 0, np.nan)

    pixels_in = X['width'] * X['height']
    pixels_out = X['o_width'] * X['o_height']
    return X.assign(
        pixels_in=pixels_in,
        pixels_out=pixels_out,
        pixel_ratio=ratio(pixels_out, pixels_in),
        pixel_rate_out=pixels_out * X['o_framerate'],
        bitrate_ratio=ratio(X['o_bitrate'], X['bitrate']),
        fps_ratio=ratio(X['o_framerate'], X['framerate']),
        b_frame_fraction=ratio(X['b'], X['frames']),
        bytes_per_frame=ratio(X['size'], X['frames']),
    )
