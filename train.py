# train.py

import random
import pickle
from env import TicTacToeEnv
from agent import QLearningAgent

env = TicTacToeEnv()
agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=0.2)

EPISODES = 150_000

for episode in range(EPISODES):
    state = env.reset()
    done = False

    last_state = None
    last_action = None

    while not done:
        # ---------- AGENT MOVE ----------
        action = agent.choose_action(state, env.available_actions())
        next_state, reward, done = env.step(action, player=1)

        # store for possible punishment later
        last_state = state
        last_action = action

        agent.update(state, action, reward, next_state, done)
        state = next_state

        if done:
            break

        # ---------- OPPONENT MOVE ----------
        opp_action = random.choice(env.available_actions())
        next_state, opp_reward, done = env.step(opp_action, player=-1)

        # opponent wins → punish agent's LAST move
        if done and opp_reward == -1:
            agent.update(last_state, last_action, -1, next_state, True)

        state = next_state

    # epsilon decay
    if episode % 5000 == 0:
        agent.epsilon = max(0.01, agent.epsilon * 0.95)
        print(f"Episode {episode}, epsilon={agent.epsilon:.3f}")

print("Training complete!")

with open("q_table.pkl", "wb") as f:
    pickle.dump(dict(agent.Q), f)
