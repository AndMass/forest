import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns

def find_splits(df):
    df = df.reset_index(drop=True)
    oc_ratio = np.round(df['close'].shift(1) / df['open'], 0)
    discontinuities = df['open'].where(oc_ratio > 1).dropna().index
    return dict(zip(df.iloc[discontinuities]['day'], oc_ratio.iloc[discontinuities]))

def split_adjust(df, splitdict):
    price_cols = ['open', 'high', 'low', 'close']
    volume_cols = ['volume']
    for k in sorted(splitdict.keys(), reverse=True):
        df.loc[df['day'] < pd.to_datetime(k), price_cols] = df.loc[df['day'] < pd.to_datetime(k), price_cols] / splitdict[k]
        df.loc[df['day'] < pd.to_datetime(k), volume_cols] = df.loc[df['day'] < pd.to_datetime(k), volume_cols] * splitdict[k]
        intvolume = df[volume_cols].astype(int)
        df[volume_cols] = intvolume
        print(f'Correcting split on {k.strftime("%d %B %Y")}')
    
    print('DONE!')
    return df

def data_processor(df):
    df['dow'] = df.day.dt.day_of_week
    return df