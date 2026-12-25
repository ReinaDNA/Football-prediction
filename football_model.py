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

def expected_share(attack_elo, opponent_defence_elo, home=False):
    home_advantage = H if home else 0

    delta = (
        attack_elo - opponent_defence_elo + home_advantage
    )/400

    expected = 1/(1 + 10**(-delta))

    return expected

def actual_share(performance):
    actual = performance / (performance + G_BAR)

    return actual

home_performance = calculate_performance(goals=2, sot=6, shots=15)
home_expected = expected_share(attack_elo=1600, opponent_defence_elo=1440, home=True)
home_actual = actual_share(1.8775)
print("Expected Share: ", home_expected)
print("Actual Share: ", home_actual)


