import numpy as np
import pandas as pd
from scipy.stats import poisson
df = pd.read_csv("E0.csv")

print(df.head())

print("Dataset shape: ", df.shape)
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

# Expected goals constant
C0 = 0.15
C1 = 0.80
GAMMA = 0.25

# Dixon-Coles correction constant
RHO = -0.10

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

def update_ratings(attack_elo, opponent_defence_elo, actual, expected):
    shift = K * (actual - expected)

    new_attack_elo = attack_elo + shift
    new_defence_elo = opponent_defence_elo - shift

    return new_attack_elo, new_defence_elo

def calculate_expected_goals(home_attack, home_defence, away_attack, away_defence):
    lambda_home = np.exp(C0 + C1*(home_attack - away_defence)/400 + GAMMA)
    mu_away = np.exp(C0 + C1*(away_attack - home_defence)/400)

    return lambda_home, mu_away

def poisson_probability(goals, expected_goals):
    probability = poisson.pmf(goals, expected_goals)

    return probability

def scoreline_probability(home_goals, away_goals, lambda_home, mu_away):
    home_prob = poisson_probability(home_goals, lambda_home)
    away_prob = poisson_probability(away_goals, mu_away)

    return home_prob * away_prob

# Dixon Coles correction multiplier for low-scoring goals scenario function
def dixon_coles_tau(home_goals, away_goals, lambda_home, mu_away, rho):

    if home_goals == 0 and away_goals == 0:
        return 1 - lambda_home*mu_away*rho
    
    elif home_goals == 0 and away_goals == 1:
        return 1 + lambda_home*rho

    elif home_goals == 1 and away_goals == 0:
        return 1 + mu_away*rho
    
    elif home_goals == 1 and away_goals == 1:
        return 1 - rho

    else:
        return 1 # no correction needed if it isn't the four scenarios stated
    
def corrected_scoreline_probability(home_goals, away_goals, lambda_home, mu_away, rho):
    independent_prob = scoreline_probability(home_goals, away_goals, lambda_home, mu_away)

    tau = dixon_coles_tau(home_goals, away_goals, lambda_home, mu_away, rho)

    corrected_prob = independent_prob*tau

    return corrected_prob



# home_performance = calculate_performance(goals=2, sot=6, shots=15)
# home_expected = expected_share(attack_elo=1600, opponent_defence_elo=1440, home=True)
# home_actual = actual_share(1.8775)
# print("Expected Share: ", home_expected)
# print("Actual Share: ", home_actual)

# # new_home_attack, new_home_defense = update_ratings(attack_elo=1600, opponent_defence_elo=1440, actual=home_actual, expected=home_expected)
# # print("Updated Home Attack Elo: ", new_home_attack)
# # print("Updated Away Defense Elo: ", new_home_defense)

# lambda_home, mu_away = calculate_expected_goals(home_attack=1600, home_defence=1520, away_attack=1480, away_defence=1440)
# print("Home: ", lambda_home)
# print("Away: ", mu_away)


# home_2_goals = poisson_probability(2,lambda_home)
# away_1_goal = poisson_probability(1, mu_away)

# print("Home scores 2: ", home_2_goals)
# print("Away scores 1: ", away_1_goal)

# prob_2_1 = scoreline_probability(home_goals=2,away_goals=1,lambda_home=lambda_home, mu_away=mu_away)
# print("Probability of 2-1:", prob_2_1)
# scorelines = [(0,0), (0,1), (1,0), (1,1)]
# for x, y in scorelines:
#     original = scoreline_probability(x,y,lambda_home,mu_away)
#     corrected = corrected_scoreline_probability(x,y,lambda_home,mu_away,RHO)
    
#     print(f"{x}--{y}: Original = {original:.5f}"
#           f"Corrected = {corrected:.5f}")