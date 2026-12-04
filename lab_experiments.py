"""Единый протокол подбора, обучения и оценки моделей."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, QuantileTransformer, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import lab_models as own
from lab_data import CAT, SEED, video_features


class DurationRegressor(TransformedTargetRegressor):
    """Возвращает неотрицательное время в исходной шкале."""

    def predict(self, X, **predict_params):
        prediction = super().predict(X, **predict_params)
        return np.maximum(prediction, 0.0)


@dataclass(frozen=True)
class Variant:
    key: str
    hypothesis: str
    params: dict = field(default_factory=dict)
    scaling: str = 'none'
    pca: bool = False
    engineered: bool = False
    log_target: bool = False


def variants(lab, task):
    classification = task == 'classification'
    if lab == 1:
        return [
            Variant('baseline', 'Евклидова метрика, пять равновесных соседей после стандартизации.',
                    {'n_neighbors': 5}, 'standard'),
            Variant('distance', 'Взвешивание по расстоянию усилит вклад ближайших объектов.',
                    {'n_neighbors': 9, 'weights': 'distance'}, 'standard'),
            Variant('robust', 'Медиана и IQR уменьшат влияние выбросов на масштаб расстояний.',
                    {'n_neighbors': 11, 'weights': 'distance'}, 'robust'),
            Variant('pca' if classification else 'video_features',
                    'PCA ослабит влияние коррелирующих измерений.' if classification else
                    'Производные параметры видеопотока изменят понятие близости.',
                    {'n_neighbors': 7, 'weights': 'distance'}, 'standard',
                    pca=classification, engineered=not classification),
        ]
    if lab == 2 and classification:
        return [
            Variant('baseline', 'Мультиномиальная логистическая регрессия с C=1.', {'C': 1.0}, 'standard'),
            Variant('weaker_l2', 'Меньший штраф L2 позволит модели выучить более резкие границы.',
                    {'C': 20.0}, 'standard'),
            Variant('quantiles', 'Нелинейное преобразование квантилей поможет при асимметрии признаков.',
                    {'C': 1.0}, 'quantile'),
            Variant('pca', 'PCA с 99% объяснённой дисперсии снизит коллинеарность.',
                    {'C': 1.0}, 'standard', pca=True),
        ]
    if lab == 2:
        return [
            Variant('baseline', 'МНК на стандартизированных числовых и one-hot-признаках.', scaling='standard'),
            Variant('ridge', 'Штраф L2 стабилизирует коэффициенты при коллинеарности.',
                    {'alpha': 10.0}, 'standard'),
            Variant('video_features', 'Отношения и произведения расширят пространство линейной модели.',
                    {'alpha': 1.0}, 'standard', engineered=True),
            Variant('log_target', 'Логарифм времени ослабит вклад редких длинных операций в квадратичную ошибку.',
                    {'alpha': 1.0}, 'standard', engineered=True, log_target=True),
        ]
    if lab == 3:
        return [
            Variant('baseline', 'Одиночное дерево ограниченной глубины.', {'max_depth': 7, 'min_samples_leaf': 8}),
            Variant('deep', 'Более глубокое дерево подберёт сложные взаимодействия признаков.',
                    {'max_depth': 14, 'min_samples_leaf': 4}),
            Variant('regularized', 'Крупные листья стабилизируют оценку на малых подвыборках.',
                    {'max_depth': 12, 'min_samples_leaf': 24}),
            Variant('fine_tree' if classification else 'video_features',
                    'Меньшие листья помогут разделить близкие состояния.' if classification else
                    'Явные характеристики видеопотока облегчат поиск порогов.',
                    {'max_depth': 18, 'min_samples_leaf': 2}, engineered=not classification),
        ]
    if lab == 4:
        return [
            Variant('baseline', 'Лес из 20 деревьев, случайные sqrt(p) признаков на узел.',
                    {'n_estimators': 20, 'max_depth': 8, 'min_samples_leaf': 5,
                     'max_features': 'sqrt', 'max_samples': 0.75}),
            Variant('deeper_forest', 'Дополнительные более глубокие деревья снизят смещение.',
                    {'n_estimators': 32, 'max_depth': 14, 'min_samples_leaf': 3,
                     'max_features': 'sqrt', 'max_samples': 0.8}),
            Variant('more_features', 'Больший набор признаков в узле поможет найти полезные разбиения.',
                    {'n_estimators': 28, 'max_depth': 12, 'min_samples_leaf': 4,
                     'max_features': 0.45, 'max_samples': 0.8}),
            Variant('larger_forest' if classification else 'video_features',
                    'Более крупный ансамбль уменьшит разброс.' if classification else
                    'Производные признаки дадут деревьям более информативные пороги.',
                    {'n_estimators': 40, 'max_depth': 15, 'min_samples_leaf': 3,
                     'max_features': 'sqrt', 'max_samples': 0.85}, engineered=not classification),
        ]
    if lab == 5:
        return [
            Variant('baseline', 'Короткая последовательность неглубоких деревьев и шаг 0,15.',
                    {'n_estimators': 18, 'max_depth': 3, 'min_samples_leaf': 15,
                     'learning_rate': 0.15, 'max_features': 0.5}),
            Variant('deeper_boost', 'Более глубокие деревья уточнят нелинейные правила.',
                    {'n_estimators': 32, 'max_depth': 5, 'min_samples_leaf': 12,
                     'learning_rate': 0.15, 'max_features': 0.5}),
            Variant('slower_boost', 'Меньший шаг уточнения снизит риск переобучения.',
                    {'n_estimators': 42, 'max_depth': 5, 'min_samples_leaf': 18,
                     'learning_rate': 0.10, 'max_features': 0.5}),
            Variant('denser_boost' if classification else 'video_features',
                    'Чаще доступные сильные признаки помогут разделить похожие классы.' if classification else
                    'Производные признаки облегчат исправление больших ошибок.',
                    {'n_estimators': 34, 'max_depth': 6, 'min_samples_leaf': 15,
                     'learning_rate': 0.16, 'max_features': 0.65}, engineered=not classification),
        ]
    raise ValueError(f'Неизвестная лабораторная: {lab}')


def estimator(lab, task, custom, params):
    classification = task == 'classification'
    index = 0 if classification else 1
    if lab == 1:
        classes = (own.KNNClassifier, own.KNNRegressor) if custom else (KNeighborsClassifier, KNeighborsRegressor)
        return classes[index](**params)
    if lab == 2:
        if classification:
            model = own.LogisticClassifier if custom else LogisticRegression
            return model(max_iter=600, **params)
        if custom:
            return own.LinearRegressor(**params)
        return Ridge(**params) if 'alpha' in params else LinearRegression()
    if lab == 3:
        classes = ((own.DecisionTreeClassifier, own.DecisionTreeRegressor) if custom else
                   (DecisionTreeClassifier, DecisionTreeRegressor))
        return classes[index](random_state=SEED, **params)
    if lab == 4:
        classes = ((own.RandomForestClassifier, own.RandomForestRegressor) if custom else
                   (RandomForestClassifier, RandomForestRegressor))
        return classes[index](random_state=SEED, **params)
    if lab == 5:
        if custom:
            classes = (own.GradientBoostingClassifier, own.GradientBoostingRegressor)
            return classes[index](random_state=SEED, **params)
        classes = (HistGradientBoostingClassifier, HistGradientBoostingRegressor)
        kwargs = {**params, 'max_iter': params['n_estimators']}
        del kwargs['n_estimators']
        return classes[index](random_state=SEED, max_bins=48, early_stopping=False, **kwargs)
    raise ValueError(f'Неизвестная лабораторная: {lab}')


def pipeline(lab, task, variant, custom=False):
    scalers = {
        'none': 'passthrough', 'standard': StandardScaler(), 'robust': RobustScaler(),
        'quantile': QuantileTransformer(n_quantiles=400, output_distribution='normal', random_state=SEED),
    }
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', scalers[variant.scaling])])
    steps = []
    if variant.engineered:
        steps.append(('video_features', FunctionTransformer(video_features)))
    if task == 'regression':
        transform = ColumnTransformer([
            ('numeric', numeric, make_column_selector(dtype_include=np.number)),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT),
        ])
    else:
        transform = numeric
    steps.append(('preprocess', transform))
    if variant.pca:
        steps.append(('pca', PCA(n_components=0.99, svd_solver='full')))
    model = estimator(lab, task, custom, variant.params)
    steps.append(('model', model))
    fitted = Pipeline(steps)
    if variant.log_target:
        return DurationRegressor(regressor=fitted, func=np.log1p, inverse_func=np.expm1)
    if task == 'regression':
        return DurationRegressor(regressor=fitted)
    return fitted


def option_table(lab, task):
    return pd.DataFrame([{
        'вариант': v.key, 'гипотеза': v.hypothesis, 'параметры': str(v.params),
        'масштабирование': v.scaling, 'PCA': v.pca,
        'новые признаки': v.engineered, 'log1p цели': v.log_target,
    } for v in variants(lab, task)])


def choose_variant(lab, data):
    classification = data.task == 'classification'
    scoring = {'f1_macro': 'f1_macro', 'accuracy': 'accuracy'} if classification else {
        'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2',
    }
    options = variants(lab, data.task)
    rows = []
    for variant in options:
        scores = cross_validate(pipeline(lab, data.task, variant), data.X_train, data.y_train,
                                cv=data.cv, scoring=scoring, error_score='raise')
        row = {'variant': variant.key}
        for metric, scorer in scoring.items():
            values = scores[f'test_{metric}'] * (-1 if scorer.startswith('neg_') else 1)
            row[f'{metric}_mean'] = values.mean()
            row[f'{metric}_std'] = values.std(ddof=1)
        rows.append(row)
    cv = pd.DataFrame(rows).set_index('variant')
    changed = cv.drop(index='baseline')
    best = changed['f1_macro_mean'].idxmax() if classification else changed['mae_mean'].idxmin()
    return cv, next(option for option in options if option.key == best)


def fit_and_score(lab, data, variant, stage):
    custom = stage.startswith('own')
    model = pipeline(lab, data.task, variant, custom=custom)
    model.fit(data.X_train, data.y_train)
    prediction = model.predict(data.X_test)
    row = {'lab': lab, 'task': data.task, 'stage': stage, 'variant': variant.key, 'n_test': len(prediction)}
    if data.task == 'classification':
        row.update(f1_macro=f1_score(data.y_test, prediction, average='macro', zero_division=0),
                   accuracy=accuracy_score(data.y_test, prediction))
    else:
        row.update(mae=mean_absolute_error(data.y_test, prediction),
                   rmse=root_mean_squared_error(data.y_test, prediction), r2=r2_score(data.y_test, prediction))
    return row, prediction, model
