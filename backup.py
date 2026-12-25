    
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


# # home_2_goals = poisson_probability(2,lambda_home)
# # away_1_goal = poisson_probability(1, mu_away)

# # print("Home scores 2: ", home_2_goals)
# # print("Away scores 1: ", away_1_goal)

# # prob_2_1 = scoreline_probability(home_goals=2,away_goals=1,lambda_home=lambda_home, mu_away=mu_away)
# # print("Probability of 2-1:", prob_2_1)
# # scorelines = [(0,0), (0,1), (1,0), (1,1)]
# # for x, y in scorelines:
# #     original = scoreline_probability(x,y,lambda_home,mu_away)
# #     corrected = corrected_scoreline_probability(x,y,lambda_home,mu_away,RHO)
    
# #     print(f"{x}--{y}: Original = {original:.5f}"
# #           f"Corrected = {corrected:.5f}")