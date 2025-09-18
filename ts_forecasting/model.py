import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
import optuna
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error

def naive_forecast(df):

    """
    Naive forecast for the next 7 days
    Returns the mean of previous 4 weeks for each half-hourly interval.

    Parameters:
      df (pd.DataFrame): DataFrame with a datetime index and a 'Usage' column
    Returns:
        pd.DataFrame: DataFrame with the forecasted values for the next 7 days

    """

    forecast_df = ( df[-7*48:].values + df[-7*48* 2: -7* 48].values
                   + df[-7*48* 3: - 7* 48* 2].values + df[-7*48* 4: - 7* 48* 3].values )/4
    forecast_df = pd.DataFrame(forecast_df, columns=['Usage'])
    forecast_df.index = pd.date_range(start=df.index[-1] + pd.Timedelta(minutes=30),
                                      
                                      periods=7*48, freq='30min')
    return forecast_df

def calculate_naive_error(df):
    """
    Calculate the Mean Absolute Percentage Error (MAPE) and standard deviation of error of the naive forecast.
    Parameters:
        df (pd.DataFrame): DataFrame with a datetime index and a 'Usage' column
    Returns:
        float: MAPE value
        float: Standard deviation of error
    """

    actual = df['Usage'][-7*48:]  # Actual values for the last 7 days
    forecast = naive_forecast(df[:-7*48])['Usage'] # Naive forecast for the last 7 days
    mape = mean_absolute_percentage_error(actual, forecast)
    wape = (actual - forecast).abs().sum() / actual.abs().sum()

    error_std = (actual - forecast).std()
    return wape, error_std

def calculate_naive_mape(df):
    """
    Calculate the Mean Absolute Percentage Error (MAPE) of the naive forecast.

    Parameters:
        df (pd.DataFrame): DataFrame with a datetime index and a 'Usage' column

    Returns:
        float: MAPE value
    """
    actual = df['Usage'][-7*48:].values  # Actual values for the last 7 days
    forecast = naive_forecast(df[:-7*48])['Usage'].values # Naive forecast for the last 7 days

    mape = mean_absolute_percentage_error(actual, forecast)
    return mape

def impute_missing_values(df):
    '''
    Impute missing values in the index and 'Usage' column using linear interpolation.
    '''

    full_index = pd.date_range(start = df.index.min(),
                               end = df.index.max(), 
                               freq = '30min')
    
    df = df.reindex(full_index) # Reindex to full date range. This will introduce NaNs for missing timestamps
    df['Usage'] = df['Usage'].ffill() # Fill with the last valid observation.
    return df
  

def create_lag_features(df_input, lag_1 = 1, lag_2 = 48, lag_3 = 48*7):
    """
    Create lag features for regression/ XGBoost model.
    lag_1: Lag of 30 minutes (1 half-hourly interval)
    lag_2: Lag of 1 day (48 half-hourly intervals)
    lag_3: Lag of 1 week (48*7 half-hourly intervals)
    """
    df = df_input.copy()
    df['lag_1'] = df['Usage'].shift(lag_1)
    df['lag_2'] = df['Usage'].shift(lag_2)
    df['lag_3'] = df['Usage'].shift(lag_3)
    df = df.dropna() # Drop rows with NaN values created by lagging
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    features = ['lag_1', 'lag_2', 'lag_3', 'hour', 'dayofweek']
    # features = ['lag_2', 'lag_3', 'hour']
    return df, features


def create_train_val_test_split(df, features):
    '''
    Create train, validation, and test splits.
    Last 7 days for testing.
    For the remaining data, 80% train, 20% validation split.
    '''

    test_df = df[-7*48:]  # Last 7 days for testing
    df2 = df[:-7*48].copy()      # Remaining data for training and validation

    train_size = int(len(df2) * 0.8)


    train_df = df2.iloc[:train_size]
    val_df = df2.iloc[train_size:]

    X_train = train_df[features]
    y_train = train_df['Usage'] 

    X_val = val_df[features]
    y_val = val_df['Usage']

    X_test = test_df[features]
    y_test = test_df['Usage']

    return X_train, y_train, X_val, y_val, X_test, y_test


def evaluate_xgb_trial(trial, X_train, y_train, X_val, y_val):
    """
    Evaluate a set of XGBoost hyperparameters within an Optuna trial

    Parameters:
        trial (optuna.trial.Trial): The Optuna trial object to suggest hyperparameters.
        X_train (pd.DataFrame): Feature matrix for training.
        y_train (pd.Series): Target variable for training.
        X_val (pd.DataFrame): Feature matrix for validation.
        y_val (pd.Series): Target variable for validation.
        

    Returns:
        float:  MAE (mean absolute error) for the given trial's parameters.
    """
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
        'random_state': 42
    }

    val_score = 0

    model = XGBRegressor(**params, objective='reg:squarederror')
    model.fit(X_train, y_train)

    # Evaluate on validation set
    y_val_pred = model.predict(X_val)
    val_score = mean_absolute_error(y_val, y_val_pred)

    return val_score


def recursive_forecast(model, series, features, forecast_horizon = 48*7, lag_1 = 1, lag_2 = 48, lag_3 = 48*7):
    '''
    Recursively forecast future values using the model output and lagged features.
    
    Parameters:
        model: Trained XGBoost model
        series: Original time series data (pd.Series)
        forecast_horizon: Number of time steps to forecast (default is 7 days of half-hourly data)
        lag_1, lag_2, lag_3: Lag intervals used in the model
    
    Returns:
        a list of forecasted values.
    
    '''

    forecast = []
    current_series = series.copy()  # Copy the original series to avoid modifying it
    
    num_steps = 7* 48

    for _ in range(num_steps):  # Predict one time-step at a time for 7 days
        X_batch = []
        X_batch.append([current_series.iloc[-lag_1] , current_series.iloc[-lag_2], 
                        current_series.iloc[-lag_3], (current_series.index[-1] + pd.Timedelta(minutes=30) ).hour ,
                        (current_series.index[-1] + pd.Timedelta(minutes=30) ).dayofweek ])
        # X_batch.append([ current_series.iloc[-lag_2], current_series.iloc[-lag_3],
        #                 (current_series.index[-1] + pd.Timedelta(minutes=30) ).hour ])
                        # (current_series.index[-1] + pd.Timedelta(minutes=30) ).dayofweek ])

        X_batch = pd.DataFrame(X_batch, columns= features)
        y_batch_pred = model.predict(X_batch)
        forecast.extend(y_batch_pred)

        y_batch_pred = pd.Series(y_batch_pred, index=[current_series.index[-1] + pd.Timedelta(minutes=30)])
        current_series = pd.concat([current_series, y_batch_pred])
    
    return forecast

def evaluate_model_performance(y_true, y_pred, filename):

    residuals = y_true - y_pred
    wape = residuals.abs().sum() / y_true.abs().sum()
    error_std = residuals.std()
    print(f"WAPE of the optimized XGBoost model on unseen test data: {wape*100:.2f}%")

    # Plotting the predictions vs actuals
    plt.figure(figsize=(10,5))
    plt.plot(y_true.index, y_true, label='Actual Usage', color = 'blue')
    plt.plot(y_pred.index, y_pred, label='Predicted Usage', color = 'red')
    plt.xlabel('Time')
    plt.ylabel('Usage')
    plt.title('Actual vs Predicted Usage on Test Set')
    plt.legend()
    plt.xticks(rotation=45)
    filename_fig = 'test_performance_plot_' + filename + '.png'
    plt.savefig(filename_fig, bbox_inches='tight')
    plt.close()
    print("Test performance plot saved to", filename_fig)

    # Plotting the histogram of residuals
    
    plt.figure(figsize=(8,4))
    plt.hist(residuals, bins=30, color='gray', edgecolor='black', alpha=0.7, label='Residuals Histogram')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Histogram of Residuals on Test Set')
    filename_hist = 'residuals_histogram_' + filename +'.png'
    plt.savefig(filename_hist, bbox_inches='tight')
    plt.close()
    print("Residuals histogram saved to", filename_hist)

    return wape, error_std


def run_model(filename):
    
    """
    Run the complete forecasting model pipeline.
    Parameters:
        filename (str): Path to the CSV file containing the time series data with 'Time' and 'Usage' columns.

    Outputs:
        Saves the forecasted values to a CSV file and a plot to a PNG file.

    Returns:
        None
    """

    print("Running the model...")
    #This model will perform the following steps:

    #1. Data ingestion - load the data from filename
    # Load the dataset
    df = pd.read_csv(filename, index_col='Time', parse_dates=True)
    
    #2. Data preprocessing - handle missing values if any
    df = impute_missing_values(df)
    print(f"Data loaded from {filename}. Data integrity checks complete.")

    naive_forecast_df = naive_forecast(df)
    # naive_mape = calculate_naive_mape(df)
    naive_wape, naive_error_std = calculate_naive_error(df)
    print(f"Weighted absolute percentage error (WAPE) of the naive forecast: {naive_wape* 100:.2f}%")
    # print(f"Standard deviation of error in naive forecast: {naive_error_std:.2f}")

    
    #3. Feature engineering - create lag features
    df, features = create_lag_features(df)
    print("Feature engineering completed for an XGBoost model.")

    #4. Model optimisation - optimise the XGBoost model with hyperparameter tuning
    print("Tuning model hyperparameters...")
    X_train, y_train, X_val, y_val, X_test, y_test = create_train_val_test_split(df, features)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(direction='minimize')
    study.optimize(lambda trial: evaluate_xgb_trial(trial, X_train, y_train, X_val, y_val),
                   n_trials=50, show_progress_bar=False)
    
    print("Hyperparameter tuning complete.")

    #5. Train best model - train the best model for testing
    best_params = study.best_params
    best_model = XGBRegressor(**best_params)
    X_combined = pd.concat([X_train, X_val]) # Train on combined train and validation set
    y_combined = pd.concat([y_train, y_val])
    best_model.fit(X_combined, y_combined)  

    # Evaluate on test set
    y_test_pred = recursive_forecast(best_model, df['Usage'][:-7*48], features)
    # y_test_pred = best_model.predict(X_test)
    y_test_pred = pd.Series(y_test_pred, index=y_test.index)
    # test_wape = (y_test - y_test_pred).abs().sum() / y_test.abs().sum()
    # test_error_std = (y_test_pred - y_test).std()
    # print(f"Weighted absolute percentage error of the optimized XGBoost model on unseen test data: {test_wape*100:.2f}%")
    test_wape, test_error_std = evaluate_model_performance(y_test, y_test_pred, filename)

    #6. Forecasting - forecast the next 7 days
    if test_wape > naive_wape and test_wape > 0.1:
        print("!! Warning !! The optimized model performs worse than the naive forecast.")
        print("Consider revisiting feature engineering or model selection.")
        print("Giving output for the naive forecast instead.")
        y_pred_future = naive_forecast_df
        test_error_std = naive_error_std

    else:
        # Forecast after training on the full dataset
        print("Training the best model on the complete dataset and producing the final forecast...")
        best_params = study.best_params
        best_model = XGBRegressor(**best_params)
        X_combined = pd.concat([X_train, X_val, X_test]) # Train on the complete data set
        y_combined = pd.concat([y_train, y_val, y_test])
        best_model.fit(X_combined, y_combined)  
        y_pred_future = recursive_forecast(best_model, df['Usage'], features)
        y_pred_future = pd.DataFrame(y_pred_future, columns=['Usage'])
        y_pred_future.index = pd.date_range(start=df.index[-1] + pd.Timedelta(minutes=30),
                                              periods=7*48, freq='30min')

    #7. Save the forecast to a CSV file and graphical result in a PNG file
    filename_output = 'forecast_'+filename
    y_pred_future.to_csv(filename_output)
    print(f"Forecast saved to {filename_output}.")

    # Creating a 95% confidence interval
    lower_bound = y_pred_future['Usage'] - 1.96 * test_error_std
    upper_bound = y_pred_future['Usage'] + 1.96 * test_error_std
    lower_bound[ lower_bound < 0] = 0 # Usage cannot be negative

    # Plot the forecast
    plt.figure(figsize=(15,5))
    plt.plot(df.index[-7*48* 4:], df['Usage'][-7*48* 4:], label='Actual Usage', color = 'blue')
    plt.plot(y_pred_future.index, y_pred_future['Usage'], label='Usage Forecast', color = 'red')
    plt.fill_between(y_pred_future.index, lower_bound, upper_bound, color='gray', alpha=0.3, label='95% Confidence Interval')

    plt.xlabel('Time')
    plt.ylabel('Usage')
    plt.title('Device usage forecast for final week')
    plt.legend()
    plt.xticks(rotation=45)
    filename_fig = 'forecast_plot_' + filename +'.png'
    plt.savefig(filename_fig, bbox_inches='tight')
    plt.close()
    print("Forecast plot saved to", filename_fig)

    #8. print messages giving out model metrics and how that compares to a naive benchmark
    
    print("Model run complete.")
    return None