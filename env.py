# env.py

class TicTacToeEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = [0] * 9
        self.done = False
        return tuple(self.board)

    def available_actions(self):
        return [i for i in range(9) if self.board[i] == 0]

    def step(self, action, player):
        # invalid move
        if self.board[action] != 0:
            return tuple(self.board), -10, True

        self.board[action] = player

        if self.check_winner(player):
            reward = 1 if player == 1 else -1
            return tuple(self.board), reward, True

        if 0 not in self.board:
            return tuple(self.board), 0, True  # draw

        return tuple(self.board), 0, False

    def check_winner(self, player):
        win_patterns = [
            (0,1,2),(3,4,5),(6,7,8),
            (0,3,6),(1,4,7),(2,5,8),
            (0,4,8),(2,4,6)
        ]
        return any(
            self.board[a] == self.board[b] == self.board[c] == player
            for a, b, c in win_patterns
        )

    def render(self):
        symbols = {1: "X", -1: "O", 0: " "}
        print()
        for i in range(0, 9, 3):
            print("|".join(symbols[self.board[i+j]] for j in range(3)))
            if i < 6:
                print("-----")
        print()
