import pygame
import sys
import pickle
from env import TicTacToeEnv
from agent import QLearningAgent

# ---------------- CONFIG ----------------
WIDTH = 300
HEIGHT = 300
LINE_WIDTH = 5
CELL_SIZE = WIDTH // 3

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 200)

# ---------------- INIT ----------------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Tic-Tac-Toe RL Agent")
font = pygame.font.SysFont(None, 60)

env = TicTacToeEnv()

# Load trained agent
with open("q_table.pkl", "rb") as f:
    q_data = pickle.load(f)

agent = QLearningAgent(epsilon=0)
agent.Q.update(q_data)

state = env.reset()
game_over = False

# ---------------- DRAW FUNCTIONS ----------------
def draw_grid():
    for i in range(1, 3):
        pygame.draw.line(screen, BLACK, (0, i * CELL_SIZE), (WIDTH, i * CELL_SIZE), LINE_WIDTH)
        pygame.draw.line(screen, BLACK, (i * CELL_SIZE, 0), (i * CELL_SIZE, HEIGHT), LINE_WIDTH)

def draw_marks():
    for idx, val in enumerate(env.board):
        row = idx // 3
        col = idx % 3
        x = col * CELL_SIZE + CELL_SIZE // 2
        y = row * CELL_SIZE + CELL_SIZE // 2

        if val == 1:
            text = font.render("X", True, RED)
            screen.blit(text, text.get_rect(center=(x, y)))
        elif val == -1:
            text = font.render("O", True, BLUE)
            screen.blit(text, text.get_rect(center=(x, y)))

def draw_result(text):
    overlay = pygame.Surface((WIDTH, HEIGHT))
    overlay.set_alpha(180)
    overlay.fill(WHITE)
    screen.blit(overlay, (0, 0))

    msg = font.render(text, True, BLACK)
    screen.blit(msg, msg.get_rect(center=(WIDTH//2, HEIGHT//2)))
    pygame.display.update()
    pygame.time.wait(2000)

# ---------------- GAME LOOP ----------------
while True:
    screen.fill(WHITE)
    draw_grid()
    draw_marks()
    pygame.display.update()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

        if event.type == pygame.MOUSEBUTTONDOWN and not game_over:
            x, y = event.pos
            row = y // CELL_SIZE
            col = x // CELL_SIZE
            action = row * 3 + col

            if action in env.available_actions():
                # Human move (O)
                state, reward, game_over = env.step(action, player=-1)

                if game_over:
                    if reward == -1:
                        draw_result("You Win!")
                    else:
                        draw_result("Draw!")
                    env.reset()
                    game_over = False
                    continue

                # AI move (X)
                ai_action = agent.choose_action(tuple(env.board), env.available_actions())
                state, reward, game_over = env.step(ai_action, player=1)

                if game_over:
                    if reward == 1:
                        draw_result("AI Wins!")
                    else:
                        draw_result("Draw!")
                    env.reset()
                    game_over = False
