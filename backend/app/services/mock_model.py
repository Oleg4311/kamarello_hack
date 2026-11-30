import random
import re
import time
from pathlib import Path
import pandas as pd

from app.config import DETECTOR_ENABLED

REQUIRED_COLUMNS = [
    'filename','product_name','price_default','price_card','price_discount','barcode','discount_amount','id_sku',
    'print_datetime','code','additional_info','color','special_symbols','frame_timestamp','x_min','y_min','x_max','y_max',
    'qr_code_barcode','price1_qr','price2_qr','price3_qr','price4_qr','wholesale_level_1_count','wholesale_level_1_price',
    'wholesale_level_2_count','wholesale_level_2_price','action_price_qr','action_code_qr'
]

# Выдуманные товары; штрихкоды с префиксом 200 (внутренние коды) не принадлежат реальным товарам.
DEMO_PRODUCTS = [
    ('Печенье «Выдуманка» овсяное 250 г', '2000000000015', 89.99, 74.99, 'blue'),
    ('Сок «Образец» яблочный 1 л', '2000000000022', 119.99, 99.99, 'red'),
    ('Чай «Демо Лавка» чёрный 90 г', '2000000000039', 159.99, 119.99, 'yellow'),
    ('Варенье «Пример и Ко» вишнёвое 400 г', '2000000000046', 239.99, 179.99, 'red'),
    ('Крупа «Тестовый Двор» гречневая 900 г', '2000000000053', 134.99, 101.99, 'red'),
]

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={'wholesale_level_1_coun': 'wholesale_level_1_count'})
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = ''
    return df[REQUIRED_COLUMNS]

UUID_UPLOAD_PREFIX = re.compile(r'^[0-9a-fA-F-]{36}_')

def _display_video_name(video_name: str) -> str:
    return UUID_UPLOAD_PREFIX.sub('', Path(video_name).name)

def _candidate_stems(video_name: str) -> list[str]:
    stem = Path(video_name).stem
    stems = [stem, Path(_display_video_name(video_name)).stem]
    if '_' in stem:
        stems.append(stem.split('_', 1)[1])
    return list(dict.fromkeys(stems))

def _find_sample_for_video(video_name: str, sample_dir: Path) -> Path | None:
    for stem in _candidate_stems(video_name):
        candidates = sorted(sample_dir.rglob(f'{stem}.csv'))
        if candidates:
            return candidates[0]
    all_csv = [p for p in sample_dir.rglob('*.csv') if p.name != 'sample.csv']
    return random.choice(all_csv) if all_csv else None

def analyze_video(video_path: Path, sample_dir: Path, progress_callback=None) -> pd.DataFrame:
    """Единая точка входа worker'а.

    Настоящее распознавание выполняется только при LENTA_USE_CV_DETECTOR=1 (по умолчанию).
    При LENTA_USE_CV_DETECTOR=0 видео НЕ анализируется: возвращается либо готовый CSV
    из sample_dir (mode=sample-csv-adapter), либо случайные строки (generated-mock-adapter).
    """
    if DETECTOR_ENABLED:
        # Импорт здесь, чтобы демо-режим не требовал OpenCV и ML-зависимостей.
        from app.services.cv_detector_adapter import try_analyze_with_cv_detector

        detected = try_analyze_with_cv_detector(video_path, progress_callback)
        if detected is not None and not detected.empty:
            detected.attrs['mode'] = 'cv-detector-yolo11-tracking'
            return detected
        raise RuntimeError('YOLO11 detector finished without price-tag records')

    # Fallback for demo and for environments without local CV dependencies/model weights.
    for p in (10, 25, 45, 70, 90):
        time.sleep(0.25)
        if progress_callback:
            progress_callback(p)

    sample = _find_sample_for_video(video_path.name, sample_dir)
    if sample:
        df = pd.read_csv(sample)
        df = _normalize_columns(df)
        df['filename'] = _display_video_name(video_path.name)
        df.attrs['mode'] = 'sample-csv-adapter'
        return df

    rows = []
    for _ in range(random.randint(8, 16)):
        name, barcode, default, card, color = random.choice(DEMO_PRODUCTS)
        x = random.randint(120, 3200)
        y = random.randint(400, 1900)
        rows.append({
            'filename': video_path.name,
            'product_name': name,
            'price_default': default,
            'price_card': card,
            'price_discount': 'нет',
            'barcode': barcode,
            'discount_amount': f'-{round((1-card/default)*100)}%',
            'id_sku': f'000{random.randrange(10**9):09d}',
            'print_datetime': 'нет',
            'code': 'нет',
            'additional_info': 'нет',
            'color': color,
            'special_symbols': 'нет',
            'frame_timestamp': random.randint(0, 120000),
            'x_min': x, 'y_min': y, 'x_max': x + random.randint(120, 260), 'y_max': y + random.randint(90, 220),
            'qr_code_barcode': barcode,
            'price1_qr': default,
            'price2_qr': 'нет',
            'price3_qr': 'нет',
            'price4_qr': card,
            'wholesale_level_1_count': 'нет',
            'wholesale_level_1_price': 'нет',
            'wholesale_level_2_count': 'нет',
            'wholesale_level_2_price': 'нет',
            'action_price_qr': 'нет',
            'action_code_qr': 'нет',
        })
    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    df.attrs['mode'] = 'generated-mock-adapter'
    return df
