import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from datetime import datetime
from statsmodels.tsa.arima.model import ARIMA
import random
import numpy as np

# Set random seed for reproducibility
# Set consistent random state
SEED = 16
rng = np.random.default_rng(SEED)  # NumPy generator
py_rng = random.Random(SEED)       # Python standard generator


# Load dataset
df = pd.read_csv(r"c:\Users\user\Documents\4th Year - 2nd Sem\CSC171\CPI_data.csv")


# Specify your target and features
target = 'CPI'
features = ['Core_Inflation', 'Peso_power', 'CPI_Food_Bev', 'CPI_Housing_Utilities', 'CPI_Transport']

# Calculate target inflation rate (%)
df['Inflation'] = df[target].pct_change().shift(-1) * 100

# Drop all rows with NaNs in relevant columns
df.dropna(subset=features + ['Inflation'], inplace=True)
df.reset_index(drop=True, inplace=True)

# Add lagged features
for col in ['CPI_Food_Bev', 'CPI_Housing_Utilities', 'CPI_Transport']:
    df[f'{col}_lag1'] = df[col].shift(1)
    df[f'{col}_lag2'] = df[col].shift(2)

df.dropna(inplace=True)

# Feature columns
feature_cols = ['CPI_Food_Bev', 'CPI_Housing_Utilities', 'CPI_Transport',
                'CPI_Food_Bev_lag1', 'CPI_Housing_Utilities_lag1', 'CPI_Transport_lag1',
                'CPI_Food_Bev_lag2', 'CPI_Housing_Utilities_lag2', 'CPI_Transport_lag2']


# Convert 'Date' to datetime and sort (you already did this)
df['Date'] = pd.to_datetime(df['Date'], format='%d-%b-%y')
df = df.sort_values('Date').reset_index(drop=True)


# More recent validation set (closer to test years)
train_mask = df['Date'].dt.year <= 2019
val_mask = (df['Date'].dt.year == 2020)
test_mask = df['Date'].dt.year >= 2021


# Select features and target arrays accordingly
X_train = df.loc[train_mask, feature_cols].values
y_train = df.loc[train_mask, 'Inflation'].values

X_val = df.loc[val_mask, feature_cols].values
y_val = df.loc[val_mask, 'Inflation'].values

X_test = df.loc[test_mask, feature_cols].values
y_test = df.loc[test_mask, 'Inflation'].values



def run_ga(X_train, y_train, X_val, y_val,
           population_size=100, generations=50,
           crossover_prob=0.5, mutation_prob=0.01):

    num_features = X_train.shape[1]

    def init_population(size, n_features):
        return [rng.uniform(-1, 1, n_features).astype(np.float64) for _ in range(size)]

    def fitness(individual, X, y):
        y_pred = np.dot(X, individual)
        mse = mean_squared_error(y, y_pred)
        return 1 / (mse + 1e-8)

    def select(population, fitnesses):
        total_fit = sum(fitnesses)
        pick = py_rng.uniform(0, total_fit)
        current = 0
        for i, fit in enumerate(fitnesses):
            current += fit
            if current > pick:
                return population[i]

    def crossover(p1, p2):
        if py_rng.random() < crossover_prob:
            alpha = py_rng.random()
            child1 = alpha * p1 + (1 - alpha) * p2
            child2 = alpha * p2 + (1 - alpha) * p1
            return child1, child2
        return p1.copy(), p2.copy()

    def mutate(individual):
        for i in range(len(individual)):
            if py_rng.random() < mutation_prob:
                individual[i] += rng.normal(0, 0.1)
        return individual


    population = init_population(population_size, num_features)
    best_individual = None
    best_fitness = -np.inf

    for gen in range(generations):
        fitnesses = [fitness(ind, X_train, y_train) for ind in population]
        gen_best_fit = max(fitnesses)
        gen_best_ind = population[np.argmax(fitnesses)]
        if gen_best_fit > best_fitness:
            best_fitness = gen_best_fit
            best_individual = gen_best_ind.copy()

        new_population = []
        while len(new_population) < population_size:
            parent1 = select(population, fitnesses)
            parent2 = select(population, fitnesses)
            child1, child2 = crossover(parent1, parent2)
            new_population.extend([mutate(child1), mutate(child2)])

        population = new_population[:population_size]
        print(f"Generation {gen + 1}, Best Fitness: {gen_best_fit:.6f}")

    # Evaluate final best on validation set
    val_predictions = np.dot(X_val, best_individual)
    val_mse = mean_squared_error(y_val, val_predictions)

    return val_mse, best_fitness, best_individual



# Run multiple GA configurations
pop_sizes = [20, 50, 100]
generations_list = [30, 50, 100]
mutation_rates = [round(x, 2) for x in np.arange(0.1, 1.0, 0.1)] + [round(x, 2) for x in np.arange(0.01, 0.1, 0.01)]
crossover_prob = 0.5

# Train-test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
results = []

for pop_size in pop_sizes:
    for gen in generations_list:
        for mut in mutation_rates:
            val_mse, fitness, best_weights = run_ga(
                X_train, y_train, X_val, y_val,
                population_size=pop_size,
                generations=gen,
                crossover_prob=crossover_prob,
                mutation_prob=mut
            )
            results.append((pop_size, gen, mut, val_mse, fitness, best_weights))
            print(f"Pop: {pop_size}, Gen: {gen}, Mut: {mut} -> Val MSE: {val_mse:.4f}, Fit: {fitness:.4f}")

# Save top 10 best chromosomes after GA loop
top_10 = sorted(results, key=lambda x: x[3])[:10]

df_top10 = pd.DataFrame(top_10, columns=[
    "Population_Size", "Generations", "Mutation_Rate", "MSE", "Fitness", "Weights"
])

weights_df = df_top10["Weights"].apply(pd.Series)
weights_df.columns = [f"W{i+1}" for i in range(weights_df.shape[1])]

final_df = pd.concat([df_top10.drop(columns=["Weights"]), weights_df], axis=1)
final_df.to_csv("top_10_chromosomes.csv", index=False)
print(" Top 10 chromosomes saved to top_10_chromosomes.csv")

# After selecting the best run based on val MSE:
best_run = min(results, key=lambda x: x[3])  # x[3] = val_mse
pop_size, gen, mut, val_mse, fitness, best_weights = best_run

# Evaluate model on test set after using validation MSE
test_pred = np.dot(X_test, best_weights)
test_mse = mean_squared_error(y_test, test_pred)

print(f"\nBest Run:\nPop={pop_size}, Gen={gen}, Mut={mut}, Val MSE={val_mse:.4f}, Test MSE={test_mse:.4f}")



# recalculating Validation MSE 
val_pred = np.dot(X_val, best_weights)
val_mse = mean_squared_error(y_val, val_pred)
print(f"\nValidation MSE: {val_mse:.6f}")

# Define validation dates BEFORE aligning
val_dates = df.loc[val_mask, 'Date'].reset_index(drop=True)

# Align lengths
min_val_len = min(len(val_dates), len(y_val), len(val_pred))
val_dates = val_dates[:min_val_len]
y_val = y_val[:min_val_len]
val_pred = val_pred[:min_val_len]

# Plot: Actual vs Predicted (Validation Set)
plt.figure(figsize=(10, 5))
plt.plot(val_dates, y_val, label='Actual Inflation (Validation)', marker='o')
plt.plot(val_dates, val_pred, label='Predicted Inflation (Validation)', linestyle='--', marker='x')
plt.title('Actual vs Predicted Inflation (Validation Set)')

plt.xlabel('Date')
plt.ylabel('Inflation Rate (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# Test
test_pred = np.dot(X_test, best_weights)
test_mse = mean_squared_error(y_test, test_pred)

# Best result
best_run = min(results, key=lambda x: x[3])
pop_size, gen, mut, mse, fitness, best_weights = best_run
print(f"\n Best Run:\nPop={pop_size}, Gen={gen}, Mut={mut}, MSE={mse:.4f}, Fitness={fitness:.4f}")
print(f"Best Weights: {best_weights}")

# Validation
val_pred = np.dot(X_val, best_weights)
val_mse = mean_squared_error(y_val, val_pred)
print(f"\nValidation MSE: {val_mse:.6f}")

# Test
test_pred = np.dot(X_test, best_weights)
test_mse = mean_squared_error(y_test, test_pred)
print(f"Test MSE: {test_mse:.6f}")

# Define test_dates BEFORE aligning
test_dates = df.loc[test_mask, 'Date'].reset_index(drop=True)

# Align test data lengths
min_len = min(len(test_dates), len(y_test), len(test_pred))
test_dates = test_dates[:min_len]
y_test = y_test[:min_len]
test_pred = test_pred[:min_len]

# --- Standard Linear Regression (OLS) ---
ols_model = LinearRegression()
ols_model.fit(X_train, y_train)

val_pred_ols = ols_model.predict(X_val)
test_pred_ols = ols_model.predict(X_test)

val_mse_ols = mean_squared_error(y_val, val_pred_ols)
test_mse_ols = mean_squared_error(y_test, test_pred_ols)

print(f"\nOLS Validation MSE: {val_mse_ols:.6f}")
print(f"OLS Test MSE: {test_mse_ols:.6f}")

# --- ARIMA Model ---
# Fit ARIMA on training target only (since it's univariate)
# Order (p,d,q) = (1,1,1) is a reasonable starting point
arima_model = ARIMA(y_train, order=(1, 1, 1))
arima_result = arima_model.fit()

# Forecast for validation and test sizes
val_forecast_arima = arima_result.forecast(steps=len(y_val))
test_forecast_arima = arima_result.forecast(steps=len(y_val) + len(y_test))[-len(y_test):]

val_mse_arima = mean_squared_error(y_val, val_forecast_arima)
test_mse_arima = mean_squared_error(y_test, test_forecast_arima)

print(f"\nARIMA Validation MSE: {val_mse_arima:.6f}")
print(f"ARIMA Test MSE: {test_mse_arima:.6f}")



plt.figure(figsize=(12, 6))
plt.plot(test_dates, y_test, label='Actual Inflation', color='black')
plt.plot(test_dates, test_pred, label='GA-Optimized Regression', linestyle='--', color='green')
plt.plot(test_dates, test_pred_ols, label='OLS Regression', linestyle=':', color='blue')
plt.plot(test_dates, test_forecast_arima[:len(y_test)], label='ARIMA Forecast', linestyle='-.', color='red')

plt.title('Comparison of Inflation Predictions (Test Set)')
plt.xlabel('Date')
plt.ylabel('Inflation Rate (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



# Plot
plt.figure(figsize=(10, 5))
plt.plot(test_dates, y_test, label='Actual Inflation')
plt.plot(test_dates, test_pred, label='Predicted Inflation', linestyle='--')
plt.title('Actual vs Predicted Inflation (Test Set)')

plt.xlabel('Date')
plt.ylabel('Inflation Rate (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



print("\n--- Model Performance Summary ---")
print(f"{'Model':<30}{'Val MSE':>12}{'Test MSE':>12}")
print(f"{'GA-Optimized Regression':<30}{val_mse:.6f}{test_mse:.6f}")
print(f"{'OLS Regression':<30}{val_mse_ols:.6f}{test_mse_ols:.6f}")
print(f"{'ARIMA (1,1,1)':<30}{val_mse_arima:.6f}{test_mse_arima:.6f}")
