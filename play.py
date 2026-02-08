# play.py

import pickle
from env import TicTacToeEnv
from agent import QLearningAgent

# Load trained Q-table
with open("q_table.pkl", "rb") as f:
    q_data = pickle.load(f)

agent = QLearningAgent(epsilon=0)
agent.Q.update(q_data)

env = TicTacToeEnv()
state = env.reset()
done = False

print("You are O (enter 0–8)")
env.render()

while not done:
    # AI move
    action = agent.choose_action(state, env.available_actions())
    state, reward, done = env.step(action, player=1)
    env.render()

    if done:
        break

    # Human move
    move = int(input("Your move (0–8): "))
    state, reward, done = env.step(move, player=-1)
    env.render()

if reward == 1:
    print("AI wins 🤖")
elif reward == -1:
    print("You win 🎉")
else:
    print("Draw 😐")
