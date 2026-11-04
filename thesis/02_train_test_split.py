#  Split data into training and testing time series dataset
import numpy as np

def split_train_val_scale(df_train_val, ratio = 0.8, scale = "normal"):
    idx = int(df_train_val.shape[0] * ratio)
    df_train = df_train_val.iloc[: idx, :]
    df_val = df_train_val.iloc[idx :, :]
    if scale == "minmax":
        min_train = np.min(df_train)
        max_train = np.max(df_train)
        df_train_scaled = (df_train - min_train)/(max_train - min_train)
        if df_val.shape[0] > 1:
            min_val = np.min(df_val)
            max_val = np.max(df_val)
            df_val_scaled = (df_val - min_val)/(max_val - min_val)
        else:
            min_val = min_train
            max_val = max_train
        df_val_scaled = (df_val - min_val) / (max_val - min_val)
        return df_train_scaled, df_val_scaled, min_val.values, max_val.values, df_val

    else:
        mu_train = np.mean(df_train)
        sigma_train = np.std(df_train)
        df_train_scaled = (df_train-mu_train)/sigma_train
        mu_val = mu_train
        sigma_val = sigma_train
        df_val_scaled = (df_val - mu_val)/sigma_val
        return df_train_scaled, df_val_scaled, mu_val.values, sigma_val.values, df_val

def scale_df(df):
    if df.shape[0] > 1:
        min_value = np.min(df)
        max_value = np.max(df)
        df_scaled = (df - min_value)/(max_value - min_value)
    return min_value, max_value, df_scaled

def reversed_df(df_scaled, min_value, max_value):
    df = df_scaled*(max_value - min_value) + min_value
    return df