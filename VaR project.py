"""
Value at Risk estimates the potential loss in a portfolio over a given time period with a certain confidence level. 
It answers the question: What is the worst expected loss at a given confidence level over a set time horizon?
Common VaR Calculation Methods:
    Historical Simulation
Uses past market data to estimate future risk.
Sort past portfolio returns and find the loss at the desired confidence level (e.g., 5% worst-case loss).
    Parametric (Variance-Covariance) Method
Assumes returns follow a normal distribution.
Uses the mean and standard deviation of returns to estimate potential losses.
VaR = µ - Z * sigma
where µ = expected return Z = z-value on confidence level and sigma = portfolio standard deviation
Monte Carlo simulation
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def historical_var(returns, confidence_level=0.95):
    """Calculates Value at Risk (VaR) using Historical Simulation"""
    sorted_returns = np.sort(returns)
    index = int((1 - confidence_level) * len(sorted_returns))
    return abs(sorted_returns[index])


def parametric_var(mean, std, confidence_level=0.95):
    """Calculates VaR using the Parametric (Variance-Covariance) Method"""
    z_score = norm.ppf(1 - confidence_level)  # Z-score for confidence level
    return abs(mean + z_score * std)


def monte_carlo_var(initial_value, mean, std, days=1, simulations=10000, confidence_level=0.95):
    """Calculates VaR using Monte Carlo Simulation"""
    simulated_returns = np.random.normal(mean, std, simulations)
    simulated_values = initial_value * (1 + simulated_returns)
    sorted_values = np.sort(simulated_values)
    index = int((1 - confidence_level) * simulations)
    return abs(initial_value - sorted_values[index])


def expected_shortfall(returns, var, confidence_level=0.95):
    """Calculates Expected Shortfall (Conditional VaR)"""
    tail_losses = returns[returns <= -var]
    return abs(tail_losses.mean()) if len(tail_losses) > 0 else var


# Example Portfolio Data
np.random.seed(42)
daily_returns = np.random.normal(0, 0.02, 1000)  # Simulated daily returns
portfolio_value = 1000000  # $1,000,000 portfolio

# Calculate Metrics
var_historical = historical_var(daily_returns)
var_parametric = parametric_var(np.mean(daily_returns), np.std(daily_returns))
var_monte_carlo = monte_carlo_var(
    portfolio_value, np.mean(daily_returns), np.std(daily_returns))
es = expected_shortfall(daily_returns, var_historical)

# Display Results
print(f"Historical VaR (95% confidence): {var_historical:.2%}")
print(f"Parametric VaR (95% confidence): {var_parametric:.2%}")
print(f"Monte Carlo VaR (95% confidence): ${var_monte_carlo:,.2f}")
print(f"Expected Shortfall (95% confidence): {es:.2%}")
