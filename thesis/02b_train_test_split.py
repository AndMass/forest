# Split data into training and testing time series dataset
import numpy as np

def SupervisedTimeSeries(df, lag, ahead):
    output_ = []
    if ahead > 0:
        for i in range(df.shape[0]):
                if i*ahead + lag > df.shape[0]:
                    break
                else:
                    output_.append(df[(i * ahead): (i * ahead + lag)].values)
        else:
            for i in range(df.shape[0]):
                if i + lag > df.shape[0]:
                    break
                else:
                    output_.append(df[i: (i+lag)].values)
        return np.array(output_)

def create_X_y(
        df_input,
        df_output,
        lag,
        ahead,
        type_of_input = "flex",
        type_of_output = "classic",
        custom_lag_of_input = [1, 2, 3, 4, 5]
):
    assert df_input.shape[0] == df_output.shape[0]
    input_of_df = SupervisedTimeSeries(df_input, lag, ahead)
    if type_of_input == "flex":
        assert df_input.shape[1] == len(custom_lag_of_input)
        assert max(custom_lag_of_input) <= lag
        for i in range(input_of_df.shape[0]):
            for j in range(len(custom_lag_of_input)):
                input_of_df[i, :(input_of_df.shape[1]-custom_lag_of_input[j]), j] = 0
    if type_of_output == "classic":
        output_of_df = []
        if ahead > 0:
            for i in range(df_output.shape[0]):
                if (i + 1)*ahead > df_output[lag:].shape[0]:
                    break
                else:
                    output_of_df.append(df_output[lag:][i*ahead: (i + 1)*ahead])
        else:
            for i in range(df_output.shape[0]):
                if lag + i > df_output.shape[0]:
                    break
                else:
                    output_of_df.append(df_output[(lag+i-1): (lag+i)])
        output_of_df = np.array(output_of_df)
        mutual = min(input_of_df.shape[0], output_of_df.shape[0])
        input_of_df = input_of_df[: mutual, :, :]
        output_of_df = output_of_df[: mutual, :, :]
    else:
        k = 0
        for _ in range(input_of_df.shape[0]):
            if ( _*ahead + input_of_df.shape[1]) > (df_input.shape[0] - ahead):
                break
            else:
                k += 1
        if ahead > 0:
            output_of_df = np.ones(shape = (k, input_of_df.shape[1], ahead))
            for i in range(output_of_df.shape[0]):
                for j in range(1, ahead + 1):
                    output_of_df[i, :, (j - 1): j] = df_output[(ahead*i + j): (ahead *i+j+input_of_df.shape[1])].values
        else:
            output_of_df = np.ones(shape = (k, input_of_df.shape[1], 1))
            for i in range(output_of_df.shape[0]):
                output_of_df[i, :, 0: 1] = df_output[i: (input_of_df.shape[1] + i)]
        mutual = min(input_of_df.shape[0], output_of_df.shape[0])
        input_of_df = input_of_df[: mutual, :, :]
        output_of_df = output_of_df[: mutual, :, :]
    return input_of_df, output_of_df