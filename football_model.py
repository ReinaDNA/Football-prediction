import numpy as np
import pandas as pd

# Funnel weights 
W1 = 0.50
W2 = 0.35
W3 = 0.15

# Shot conversion factors
C_SOT = 0.30
C_SHOTS = 0.11

# League average goal benchmark
G_BAR = 1.35

# Elo parameters
H = 60
K = 20

# Function that calculates funnel performance
def calculate_performance(goals,sot,shots):
    performance = (
        W1*goals + W2*(sot*C_SOT) + W3*(shots*C_SHOTS)
    )

    return performance

# Testing function
home_performance = calculate_performance(goals=1, sot=4, shots=12)

print(home_performance)