# Load Historical Data Price of Stock IBM from Yahoo Finance Data Source
import pandas as pd
import pandas_datareader as web
from TimeSeries_Preprocess import split_train_val_scale
from Supervised_TimeSeries_Modern import create_X_y
stock = "IBM"
ibm_df = web.DataReader(stock, start = "2000-01-01", end = "2021-03-01", data_source = "yahoo")
ibm_df = ibm_df["Adj Close"]
ibm_df = pd.DataFrame(ibm_df)
type_of_input = "gen"
type_of_output = "modern"
lag = 10
ahead = 1
ratio = 0.9
input_train_scaled, input_val_scaled, \
input_min_val, input_max_val, input_val \
= split_train_val_scale(ibm_df, ratio = ratio)
output_train_scaled, output_val_scaled, \
output_min_val, output_max_val, output_val\
= split_train_val_scale(ibm_df, ratio = ratio)
X_train, y_train = create_X_y(
input_train_scaled,
output_train_scaled,
lag = lag,
ahead = ahead,
type_of_input = type_of_input,
type_of_output = type_of_output
)

X_val, y_val = create_X_y(
input_val_scaled,
output_val_scaled,
lag = lag,
ahead = ahead,
type_of_input = type_of_input,
type_of_output = type_of_output
)