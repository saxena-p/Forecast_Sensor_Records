# Predicting the output of a sensor based on previously recorded time-series

Author: Prashant Saxena\
Date: 27 August 2025

The solution is implemented in the *ts_forecasting* module.

The user must first import the `ts_forecasting` module. For data given in a file *filename*,  run the `run_model(filename)` function as described in the `demo.ipynb` notebook.


## Key results
<p align="center">
  <img src="./Results/forecast.png"   height="350"  />
  <img src="./Results/residuals.png"   height="350"  />
</p>




## Requirements
The module is written in Python3.13 using the following standard and freely available data science libraries. They must be installed in your environment for the module to function.

- pandas
- numpy
- matplotlib
- scikit-learn
- xgboost
- optuna

## Technical details
The code performs the following steps within the file `model.py`:

### Data input and quality checks
Loads the data from *filename*. Imputes any missing values using a forward fill interpolation. For the current problem data-series2.csv has some missing and mis-aligned values which is to be expected when working with real data. \
Relevant function: `impute_missing_values()`


### Naive forecast
Create a naive forecast for benchmark. Mean of previous 4 weeks = predicted values for next 7-days. \
Relevant functions: `naive_forecast()` and `calculate_naive_error()`

### Feature engineering
Exploratory analysis with the given five datasets reveal that the data is periodic. Autocorrelation analysis suggests that usage value at a given time is strongly dependent on the value half-hour prior, one-day prior, and one-week prior. 
It's also seen that there is a strong dependence on hour of the day and day of the week.
This information is used to construct features for regression with a gradient boosted model. (*Note:* This is domain-specific information and should be updated after better understanding of the physical system that we're modelling)\
Relevant function: `create_lag_features()`

### Data split
The data is split into a held-out test set (last one week), training set (80% of remaining), and validation set.\
Relevant function: `create_train_val_test_split()`

### Model optimisation
The hyperparameters of `XGBRegressor` are optimised using `Optuna` by training and cross-validation.\
Relevant function: `evaluate_xgb_trial()`

### Model testing and uncertainty quantification
The optimised model is trained on the training+validation set and the error of the prediction is computed using the *unseen* test set.
As a first order approximation, standard deviation of the error is used to construct a 95% confidence interval around the forecast. (Uncertainty quantification can be made more rigorous given more time and understanding of the data behaviour)\
Relevant function: `recursive_forecast()` and `evaluate_model_performance()`

### Final Forecast
The optimised model is then trained on the entire dataset. The resulting forecast is saved on the disk for further use and analysis, both as numeric values (CSV) and a graphical representation (PNG).
Relevant function: `run_model()`


