import random as rd

MAP = ["SFFF",
       "FHFH",
       "FFFH",
       "HFFG"]
Slippery = True

def step(state, action):
    if Slippery:
        action = rd.choice([action, (action+1)%4, (action-1)%4])

    row = state // 4
    col = state % 4
    if action == 0: # left
        if col > 0:
            col -= 1
    if action == 1: # down
        if row <3:
            row += 1
    if action == 2: # right
        if col < 3:
            col += 1
    if action == 3: # up
        if row >0:
            row -= 1
    new_state = row*4 + col
    MAP_coord = MAP[row][col]
    if MAP_coord == "G":
        return new_state, 1, True
    elif MAP_coord == "H":
        return new_state, 0, True
    else:
        return new_state, 0, False


def best_action(Q, state):
    best = max(Q[state])
    best_actions = [action for action in range(4) if Q[state][action]==best]
    return rd.choice(best_actions)


def choose_action(Q, state, eps):
    if rd.random() < eps:
        return rd.choice([0,1,2,3])
    else:
        return best_action(Q, state)

def train(method, n_episodes, alpha, gamma, eps):
    Q = [[0]*4 for a in range(16)]

    successes = 0
    for episode in range(n_episodes):
        state = 0
        action = choose_action(Q, state, eps)
        for t in range(100):
            new_state, reward, done = step(state, action)
            new_action = choose_action(Q, new_state, eps)
            if done:
                target = reward
            elif method == "sarsa":
                target = reward + gamma*Q[new_state][new_action]
            else:
                target = reward + gamma*max(Q[new_state])
            Q[state][action] += alpha*(target-Q[state][action])

            state = new_state
            action = new_action
            if done:
                if reward == 1:
                    successes += 1 
                break
    return(Q, successes/n_episodes)


def evaluate(Q, n_episodes):
    eval_successes=0
    for episode in range(n_episodes):
        state=0
        for t in range(100):
            action = best_action(Q,state)
            state, reward, done = step(state, action)
            if done:
                if reward == 1:
                    eval_successes += 1
                break
    return(eval_successes/n_episodes)

for method in ["sarsa", "qlearning"]:
    for seed in range(5):
        rd.seed(seed)
        Q, train_rate = train(method, 10000, 0.05, 0.99, 0.1)
        eval_rate = evaluate(Q,1000)
        print(method, "seed", seed, "| train:", train_rate, "| eval:", eval_rate, "| start value:", round(max(Q[0]), 3))

rd.seed(0)
Q, _ = train("qlearning", 10000, 0.05, 0.99, 0.1)

ARROWS = ["<", "v", ">", "^"]

for row in range(4):
    line = ""
    for col in range(4):
        state = row * 4 + col
        cell = MAP[row][col]
        if cell == "H" or cell == "G":
            line += cell + " "
        else:
            a = Q[state].index(max(Q[state]))
            line += ARROWS[a] + " "
    print(line)


