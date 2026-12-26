import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

df = pd.read_csv("E0.csv")

#Select columns that we need
df = df[
    [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "HS",
        "AS",
        "HST",
        "AST"
    ]
].copy()

# Convert match dates into datetime format
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# Sort matches chronologically
df = df.sort_values("Date").reset_index(drop=True)

# # Check the prepared dataset
# print(df.head())
# print("\nDataset shape: ", df.shape)
# print("\nMissing values: ")
# print(df.isnull().sum())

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

def calculate_score_grid(lambda_home, mu_away, rho, g_max):

    grid = np.zeros((g_max + 1, g_max + 1))

    for x in range(g_max + 1):
        for y in range(g_max + 1):

            grid[x, y] = corrected_scoreline_probability(
                x, y,
                lambda_home,
                mu_away,
                rho
            )

    return grid


# Get all unique teams
teams = sorted(
    set(df["HomeTeam"]).union(set(df["AwayTeam"]))
)

# Initialize Attack and Defence Elo Ratings
ratings = {}

for team in teams:
    ratings[team] = {
        "attack" : 1500.0,
        "defence" : 1500.0
    }

rating_history = []

for _, match in df.iterrows():

    home_team = match["HomeTeam"]
    away_team = match["AwayTeam"]

    # Get pre-match ratings
    home_attack = ratings[home_team]["attack"]
    home_defence = ratings[home_team]["defence"]

    away_attack = ratings[away_team]["attack"]
    away_defence = ratings[away_team]["defence"]

    # Calculate actual funnel performance
    home_perf = calculate_performance(
        match["FTHG"],
        match["HST"],
        match["HS"]
    )

    away_perf = calculate_performance(
        match["FTAG"],
        match["AST"],
        match["AS"]
    )

    # Calculate expected performance shares
    home_expected = expected_share(
        home_attack, away_defence, home=True
    )

    away_expected = expected_share(
        away_attack, home_defence, home=False
    )

    # Calculate actual performance shares
    home_actual = actual_share(home_perf)
    away_actual = actual_share(away_perf)

    # Update home attack and away defence ratings
    new_home_attack, new_away_defence = update_ratings(
        home_attack,
        away_defence,
        home_actual,
        home_expected
    )

    # Update away attack and home defence
    new_away_attack, new_home_defence = update_ratings(
        away_attack,
        home_defence,
        away_actual,
        away_expected
    )

    # Save updated ratings
    ratings[home_team]["attack"] = new_home_attack
    ratings[home_team]["defence"] = new_home_defence

    ratings[away_team]["attack"] = new_away_attack
    ratings[away_team]["defence"] = new_away_defence

    # Store pre-match ratings for later MLE
    rating_history.append({
        "Date": match["Date"],
        "HomeTeam": home_team,
        "AwayTeam": away_team,
        "FTHG": match["FTHG"],
        "FTAG": match["FTAG"],
        "HomeAttack": home_attack,
        "HomeDefence": home_defence,
        "AwayAttack": away_attack,
        "AwayDefence": away_defence
    }
    )

# Convert rating history into a DataFrame
rating_history = pd.DataFrame(rating_history)

def negative_log_likelihood(params, history):
    c0, c1, gamma, rho = params

    # Retrieve pre-match Elo ratings
    home_attack = history["HomeAttack"].to_numpy()
    home_defence = history["HomeDefence"].to_numpy()

    away_attack = history["AwayAttack"].to_numpy()
    away_defence = history["AwayDefence"].to_numpy()

    # Actual historical goals
    home_goals = history["FTHG"].to_numpy()
    away_goals = history["FTAG"].to_numpy()

    # Calculate expected goals for every match
    lambda_home = np.exp(
        c0 + c1*(home_attack - away_defence)/400 + gamma
    )

    mu_away = np.exp(
        c0 + c1*(away_attack - home_defence)/400
    )

    # Calculate Dixon-Coles correction factors
    tau = np.ones(len(history))

    mask_00 = (home_goals == 0) & (away_goals == 0)
    mask_01 = (home_goals == 0) & (away_goals == 1)
    mask_10 = (home_goals == 1) & (away_goals == 0)
    mask_11 = (home_goals == 1) & (away_goals == 1)

    tau[mask_00] = (
        1 - lambda_home[mask_00] * mu_away[mask_00]*rho
    )

    tau[mask_01] = 1 + lambda_home[mask_01]*rho

    tau[mask_10] = 1 + mu_away[mask_10]*rho

    tau[mask_11] = 1 - rho

    # Ensure all correction factors are positive
    if np.any(tau <= 0):
        return 1e10

    # Calculate log probabilities
    log_home = poisson.logpmf(home_goals, lambda_home)
    log_away = poisson.logpmf(away_goals, mu_away)

    log_probability = log_home + log_away + np.log(tau)

    # Negative log-likelihood
    nll = -np.sum(log_probability)

    if not np.isfinite(nll):
        return 1e10

    return nll

initial_params = [0.15, 0.80, 0.25, -0.10]

initial_nll = negative_log_likelihood(
    initial_params,
    rating_history
)

result = minimize(
    negative_log_likelihood,
    initial_params,
    args=(rating_history,),
    method="Nelder-Mead",
    options={"maxiter":10000}
)

# Display optimization results
print("\nOptimization successful: ", result.success)
print("Message: ", result.message)

print("\nFitted parameters: ")
print("c0: ", result.x[0])
print("c1: ", result.x[1])
print("gamma: ", result.x[2])
print("rho: ", result.x[3])

print("\nFinal NLL: ", result.fun)

# Recalculate NLL using fitted parameters
fitted_nll = negative_log_likelihood(
    result.x,
    rating_history
)

print("Initial NLL:", initial_nll),
print("Fitted NLL:", fitted_nll),
print("NLL reduced: ", fitted_nll < initial_nll)

def predict_match_grid(home_team, away_team):

    # Retrieve the final team ratings
    home_attack = ratings[home_team]["attack"]
    home_defence = ratings[home_team]["defence"]

    away_attack = ratings[away_team]["attack"]
    away_defence = ratings[away_team]["defence"]

    # Retrieve fitted MLE parameters
    c0, c1, gamma, rho = result.x

    # Calculate expected goals
    lambda_home = np.exp(
        c0
        + c1 * (home_attack - away_defence) / 400
        + gamma
    )

    mu_away = np.exp(
        c0
        + c1 * (away_attack - home_defence) / 400
    )

    # Generate the 9 x 9 probability grid
    grid = calculate_score_grid(
        lambda_home,
        mu_away,
        rho,
        g_max=8
    )

    # Normalise the grid
    grid = grid / np.sum(grid)

    return lambda_home, mu_away, grid

def calculate_1x2_probabilities(grid):

    home_win = np.sum(np.tril(grid, k=-1))

    draw = np.sum(np.diag(grid))

    away_win = np.sum(np.triu(grid, k=1))

    return home_win, draw, away_win

# Generate prediction grid
lambda_home, mu_away, grid = predict_match_grid(
    "Arsenal",
    "Liverpool"
)

print("Home Expected Goals:", lambda_home)
print("Away Expected Goals:", mu_away)

print("\nGrid dimensions:", grid.shape)
print("Total probability:", np.sum(grid))

print("\nProbability grid:")
print(np.round(grid, 4))

home_win, draw, away_win = calculate_1x2_probabilities(grid)

print("\nMatch Outcome Probabilities")
print(f"Home Win: {home_win:.4%}")
print(f"Draw: {draw:.4%}")
print(f"Away Win: {away_win:.4%}")

print("\nTotal:", home_win + draw + away_win)

# # --------- This line onwards is sensitivity analysis -----------------------
initial_guesses = [
    [0.15, 0.80, 0.25, -0.10],
    [0.30, 1.50, 0.20, -0.05],
    [0.50, 2.00, 0.30, -0.15]
]

for guess in initial_guesses:

    test_result = minimize(
        negative_log_likelihood,
        guess,
        args=(rating_history,),
        method="Nelder-Mead",
        options={"maxiter": 10000}
    )

    print("\nStarting guess:", guess)
    print("Success:", test_result.success)
    print("Fitted parameters:", test_result.x)
    print("Final NLL:", test_result.fun)




    # Analytical verification: rho = 0

test_rho = 0

test_scorelines = [
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
    (2, 1)
]

print("\nAnalytical Verification (rho = 0)")
lambda_home, mu_away = calculate_expected_goals(home_attack=1600, home_defence=1520, away_attack=1480, away_defence=1440)
for x, y in test_scorelines:

    independent = scoreline_probability(
        x, y, lambda_home, mu_away
    )

    corrected = corrected_scoreline_probability(
        x, y, lambda_home, mu_away, test_rho
    )

    print(
        f"{x}-{y}: Independent = {independent:.8f}, "
        f"Dixon-Coles = {corrected:.8f}"
    )
    assert np.isclose(independent, corrected)

print("\nAnalytical verification passed!")

# Reusable elo rating simulation function
def run_elo_simulation(data, k_value):

    # Initialise all teams
    teams = sorted(
        set(data["HomeTeam"]).union(set(data["AwayTeam"]))
    )

    test_ratings = {}

    for team in teams:
        test_ratings[team] = {
            "attack": 1500.0,
            "defence": 1500.0
        }

    # Process matches chronologically
    for _, match in data.iterrows():

        home_team = match["HomeTeam"]
        away_team = match["AwayTeam"]

        home_attack = test_ratings[home_team]["attack"]
        home_defence = test_ratings[home_team]["defence"]

        away_attack = test_ratings[away_team]["attack"]
        away_defence = test_ratings[away_team]["defence"]

        home_perf = calculate_performance(
            match["FTHG"], match["HST"], match["HS"]
        )

        away_perf = calculate_performance(
            match["FTAG"], match["AST"], match["AS"]
        )

        home_expected = expected_share(
            home_attack, away_defence, home=True
        )

        away_expected = expected_share(
            away_attack, home_defence, home=False
        )

        home_actual = actual_share(home_perf)
        away_actual = actual_share(away_perf)

        # Calculate rating adjustments using test K
        home_shift = k_value * (home_actual - home_expected)
        away_shift = k_value * (away_actual - away_expected)

        test_ratings[home_team]["attack"] = (
            home_attack + home_shift
        )

        test_ratings[away_team]["defence"] = (
            away_defence - home_shift
        )

        test_ratings[away_team]["attack"] = (
            away_attack + away_shift
        )

        test_ratings[home_team]["defence"] = (
            home_defence - away_shift
        )

    return test_ratings

# Sensitivity analysis for Elo learning rate

k_values = [10, 20, 30]

sensitivity_results = {}

for k_value in k_values:

    test_ratings = run_elo_simulation(df, k_value)

    sensitivity_results[k_value] = test_ratings

    print(f"\nResults for K = {k_value}")

    for team in ["Arsenal", "Liverpool", "Man City"]:
        print(
            f"{team}: "
            f"Attack = {test_ratings[team]['attack']:.2f}, "
            f"Defence = {test_ratings[team]['defence']:.2f}"
        )


def test_performance_weights(
    goals,
    sot,
    shots,
    w1,
    w2,
    w3
):
    performance = (
        w1 * goals
        + w2 * (sot * C_SOT)
        + w3 * (shots * C_SHOTS)
    )

    return performance

# Funnel weight sensitivity analysis

weight_combinations = {
    "Original": (0.50, 0.35, 0.15),
    "Alternative A": (0.60, 0.25, 0.15),
    "Alternative B": (0.40, 0.40, 0.20)
}

print("\nFunnel Weight Sensitivity Analysis")

for name, weights in weight_combinations.items():

    w1, w2, w3 = weights

    performance = test_performance_weights(
        goals=4,
        sot=10,
        shots=19,
        w1=w1,
        w2=w2,
        w3=w3
    )

    print(f"{name}: {performance:.4f}")

# Score-grid sensitivity analysis

grid_limits = [6, 8, 12]

for g_max in grid_limits:

    grid = calculate_score_grid(
        lambda_home=2.0544332106438876,
        mu_away=1.0725081812542165,
        rho=-0.10,
        g_max=g_max
    )

    total_probability = np.sum(grid)

    print(f"\nGmax = {g_max}")
    print("Grid dimensions:", grid.shape)
    print("Total probability:", total_probability)
    print("Missing probability:", 1 - total_probability)

# ------------ beyond this line is validation part ---------------

# Load 2026/27 Premier League validation dataset
validation_df = pd.read_csv("validation_set.csv")

# Select required columns
validation_df = validation_df[
    [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "HS",
        "AS",
        "HST",
        "AST"
    ]
].copy()

# Convert dates
validation_df["Date"] = pd.to_datetime(
    validation_df["Date"],
    dayfirst=True
)

# Sort chronologically
validation_df = validation_df.sort_values(
    "Date"
).reset_index(drop=True)

# Initialise validation ratings using training results

validation_teams = sorted(
    set(validation_df["HomeTeam"]).union(
        set(validation_df["AwayTeam"])
    )
)

validation_ratings = {}

for team in validation_teams:

    if team in ratings:
        # Returning team: carry forward final training ratings
        validation_ratings[team] = ratings[team].copy()

    else:
        # Newly promoted team: initialise at 1500
        validation_ratings[team] = {
            "attack": 1500.0,
            "defence": 1500.0
        }

# # Display initial validation ratings
# print("Initial Validation Ratings:")

# for team, rating in validation_ratings.items():
#     print(
#         f"{team}: "
#         f"Attack = {rating['attack']:.2f}, "
#         f"Defence = {rating['defence']:.2f}"
#     )

# Sequential out-of-sample validation

validation_predictions = []

# Process matches by date to prevent same-day information leakage
for match_date, daily_matches in validation_df.groupby("Date", sort=True):

    daily_updates = []

    for _, match in daily_matches.iterrows():

        home_team = match["HomeTeam"]
        away_team = match["AwayTeam"]

        # 1. Retrieve pre-match ratings
        home_attack = validation_ratings[home_team]["attack"]
        home_defence = validation_ratings[home_team]["defence"]

        away_attack = validation_ratings[away_team]["attack"]
        away_defence = validation_ratings[away_team]["defence"]

        # 2. Calculate expected goals using fitted MLE parameters
        c0, c1, gamma, rho = result.x

        lambda_home = np.exp(
            c0 + c1 * (home_attack - away_defence) / 400 + gamma
        )

        mu_away = np.exp(
            c0 + c1 * (away_attack - home_defence) / 400
        )

        # 3. Generate and normalise the 9x9 probability grid
        grid = calculate_score_grid(
            lambda_home,
            mu_away,
            rho,
            g_max=8
        )

        grid = grid / np.sum(grid)

        # 4. Calculate 1X2 probabilities
        home_win, draw, away_win = (
            calculate_1x2_probabilities(grid)
        )

        # 5. Record the actual match outcome
        actual_home_goals = int(match["FTHG"])
        actual_away_goals = int(match["FTAG"])

        if actual_home_goals > actual_away_goals:
            actual_result = "H"
        elif actual_home_goals == actual_away_goals:
            actual_result = "D"
        else:
            actual_result = "A"

        # Store prediction before updating ratings
        validation_predictions.append({
            "Date": match_date,
            "HomeTeam": home_team,
            "AwayTeam": away_team,
            "FTHG": actual_home_goals,
            "FTAG": actual_away_goals,
            "ActualResult": actual_result,
            "HomeAttack": home_attack,
            "HomeDefence": home_defence,
            "AwayAttack": away_attack,
            "AwayDefence": away_defence,
            "LambdaHome": lambda_home,
            "MuAway": mu_away,
            "HomeWin": home_win,
            "Draw": draw,
            "AwayWin": away_win
        })

        # Calculate actual performances for Elo updates
        home_perf = calculate_performance(
            actual_home_goals,
            match["HST"],
            match["HS"]
        )

        away_perf = calculate_performance(
            actual_away_goals,
            match["AST"],
            match["AS"]
        )

        # Calculate expected and actual performance shares
        home_expected = expected_share(
            home_attack, away_defence, home=True
        )

        away_expected = expected_share(
            away_attack, home_defence, home=False
        )

        home_actual = actual_share(home_perf)
        away_actual = actual_share(away_perf)

        # Save updates for after all matches on this date
        daily_updates.append({
            "home_team": home_team,
            "away_team": away_team,
            "home_attack": home_attack,
            "home_defence": home_defence,
            "away_attack": away_attack,
            "away_defence": away_defence,
            "home_actual": home_actual,
            "home_expected": home_expected,
            "away_actual": away_actual,
            "away_expected": away_expected
        })

    # 6. Update ratings only after all daily predictions are made
    for update in daily_updates:

        new_home_attack, new_away_defence = update_ratings(
            update["home_attack"],
            update["away_defence"],
            update["home_actual"],
            update["home_expected"]
        )

        new_away_attack, new_home_defence = update_ratings(
            update["away_attack"],
            update["home_defence"],
            update["away_actual"],
            update["away_expected"]
        )

        home_team = update["home_team"]
        away_team = update["away_team"]

        validation_ratings[home_team]["attack"] = new_home_attack
        validation_ratings[away_team]["defence"] = new_away_defence

        validation_ratings[away_team]["attack"] = new_away_attack
        validation_ratings[home_team]["defence"] = new_home_defence


# Convert predictions into a DataFrame
validation_predictions = pd.DataFrame(validation_predictions)

print("Total validated matches:", len(validation_predictions))
print("\nFirst five predictions:")
print(validation_predictions.head())

def calculate_log_loss(actual, probabilities):

    actual_indices = np.array([
        {"A": 0, "D": 1, "H": 2}[result]
        for result in actual
    ])

    probabilities = np.asarray(probabilities)

    selected_probabilities = probabilities[
        np.arange(len(actual_indices)),
        actual_indices
    ]

    selected_probabilities = np.clip(
        selected_probabilities, 1e-15, 1.0
    )

    return -np.mean(np.log(selected_probabilities))


def calculate_brier_score(actual, probabilities):

    actual_indices = np.array([
        {"A": 0, "D": 1, "H": 2}[result]
        for result in actual
    ])

    outcomes = np.eye(3)[actual_indices]

    return np.mean(np.sum(
        (probabilities - outcomes) ** 2,
        axis=1
    ))


def calculate_rps(actual, probabilities):

    actual_indices = np.array([
        {"A": 0, "D": 1, "H": 2}[result]
        for result in actual
    ])

    outcomes = np.eye(3)[actual_indices]

    predicted_cumulative = np.cumsum(
        probabilities, axis=1
    )[:, :-1]

    actual_cumulative = np.cumsum(
        outcomes, axis=1
    )[:, :-1]

    return np.mean(np.sum(
        (predicted_cumulative - actual_cumulative) ** 2,
        axis=1
    )) / 2

# Prepare actual outcomes
actual = validation_predictions["ActualResult"].to_numpy()

# Prepare predicted probabilities
probabilities = validation_predictions[
    ["AwayWin", "Draw", "HomeWin"]
].to_numpy()

# Calculate validation metrics
log_loss = calculate_log_loss(actual, probabilities)

brier_score = calculate_brier_score(actual, probabilities)

rps = calculate_rps(actual, probabilities)

print("\nValidation Results")
print("------------------------")
print("Log-Loss:", log_loss)
print("Brier Score:", brier_score)
print("RPS:", rps)

# Baseline values (from training data)
# Derive training outcomes from actual goals

training_results = np.where(
    df["FTHG"] > df["FTAG"], "H",
    np.where(df["FTHG"] == df["FTAG"], "D", "A")
)

# Calculate historical outcome frequencies
baseline_rates = np.array([
    np.mean(training_results == "A"),
    np.mean(training_results == "D"),
    np.mean(training_results == "H")
])

print("Historical Baseline Probabilities")
print("Away Win:", baseline_rates[0])
print("Draw:", baseline_rates[1])
print("Home Win:", baseline_rates[2])
print("Total:", np.sum(baseline_rates))

# Generate baseline predictions for all validation matches

baseline_predictions = np.tile(
    baseline_rates,
    (len(validation_predictions), 1)
)

print("\nBaseline prediction shape:", baseline_predictions.shape)

# Calculate baseline metrics

baseline_log_loss = calculate_log_loss(
    actual,
    baseline_predictions
)

baseline_brier = calculate_brier_score(
    actual,
    baseline_predictions
)

baseline_rps = calculate_rps(
    actual,
    baseline_predictions
)

print("\nBaseline Results")
print("------------------------")
print("Log-Loss:", baseline_log_loss)
print("Brier Score:", baseline_brier)
print("RPS:", baseline_rps)

# Compare model against baseline

comparison = pd.DataFrame({
    "Metric": ["Log-Loss", "Brier Score", "RPS"],
    "Our Model": [
        log_loss,
        brier_score,
        rps
    ],
    "Baseline": [
        baseline_log_loss,
        baseline_brier,
        baseline_rps
    ]
})

print("\nModel vs Baseline")
print(comparison.to_string(index=False))

def predict_match(home_team, away_team):

    # Check whether both teams exist in our ratings
    if home_team not in ratings:
        print(f"Error: {home_team} is not in the team ratings.")
        return None

    if away_team not in ratings:
        print(f"Error: {away_team} is not in the team ratings.")
        return None

    if home_team == away_team:
        print("Error: A team cannot play against itself.")
        return None

    # Generate the score probability grid
    lambda_home, mu_away, grid = predict_match_grid(
        home_team, away_team
    )

    # Calculate home win, draw and away win probabilities
    p_home, p_draw, p_away = calculate_1x2_probabilities(grid)

    # Display prediction
    print("\n" + "=" * 40)
    print(f"Match Prediction: {home_team} vs {away_team}")
    print("=" * 40)

    print("\nExpected Goals:")
    print(f"{home_team}: {lambda_home:.2f}")
    print(f"{away_team}: {mu_away:.2f}")

    print("\nOutcome Probabilities:")
    print(f"{home_team} Win: {p_home:.2%}")
    print(f"Draw:          {p_draw:.2%}")
    print(f"{away_team} Win: {p_away:.2%}")

    print("=" * 40)

    # Return results for further use
    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_win": p_home,
        "draw": p_draw,
        "away_win": p_away,
        "home_expected_goals": lambda_home,
        "away_expected_goals": mu_away
    }

