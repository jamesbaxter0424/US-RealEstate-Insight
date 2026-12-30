"""Pre-compute the small lookup file used by Page 4's dropdowns.

Page 4 only needs the state -> city -> ZIP mapping and per-state medians, so
this avoids shipping the full train.parquet to the browser on GitHub Pages.

Run from the project root, after scripts/preprocess.py.
"""
import json
from pathlib import Path

import pandas as pd

INPUT_PATH = Path('artifacts/data/train.parquet')
OUTPUT_PATH = Path('artifacts/page4/dropdown.json')


def build_dropdown_data(train: pd.DataFrame) -> dict:
    train = train.dropna(subset=['city', 'zip_code']).copy()
    train['zip_code'] = train['zip_code'].astype(int).astype(str)

    city_zips = {}
    for (state, city), zips in train.groupby(['state', 'city'])['zip_code']:
        city_zips.setdefault(state, {})[city] = sorted(zips.unique().tolist())

    state_medians = (
        train.groupby('state')[['house_size', 'acre_lot']]
        .median()
        .to_dict(orient='index')
    )
    return {'city_zips': city_zips, 'state_medians': state_medians}


if __name__ == '__main__':
    data = build_dropdown_data(pd.read_parquet(INPUT_PATH))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, separators=(',', ':'))
    print(f'Wrote {OUTPUT_PATH}')
