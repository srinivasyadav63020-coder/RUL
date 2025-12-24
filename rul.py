#
#%%
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy.integrate import trapezoid

# Sample data
data = {
    'Patient ID': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Time (months)': [5, 6, 7, 8, 10, 12, 14, 15, 18, 20],
    'Event': [1, 1, 1, 1, 0, 1, 0, 0, 0, 1]  # 1 = event occurred, 0 = censored
}

# Create a DataFrame
df = pd.DataFrame(data)

# Fit the Kaplan-Meier estimator
kmf = KaplanMeierFitter()
kmf.fit(durations=df['Time (months)'], event_observed=df['Event'])

# Get the survival function S(t)
time_points = kmf.survival_function_.index.values
survival_probabilities = kmf.survival_function_.values.flatten()

# Define the cutoff time (you can change this to any cutoff time, e.g., 20)
t_c = 8 # Calculating RUL up to 20 months

# Limit the time points and survival probabilities to t_c
valid_indices = time_points <= t_c
limited_time_points = time_points[valid_indices]
limited_survival_probabilities = survival_probabilities[valid_indices]

# Calculate RUL using trapezoidal rule
rul = trapezoid(limited_survival_probabilities, limited_time_points)
# Print the results
print("Remaining Useful Life (RUL) up to t_c =", t_c, "is:", rul)