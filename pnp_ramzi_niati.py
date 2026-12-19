"""
Sudoku playground: empty-cell counts, candidate filtering, and a learned
digit ranker that guides a backtracking search.

Part 1: count the empty cells of all 9 rows and 9 columns once (18 numbers).
Part 2: for every empty cell, remove the digits already used in its row,
        column and 3x3 box. The digits left are its candidates (its "pile").
Part 3: list the cells whose pile has exactly one digit. That digit is forced.
Part 4: backtracking search. Each step fills the cell with the fewest
        candidates and tries its digits in an order chosen by a ranker:
        plain ascending order, or a small model trained on generated
        puzzles (the "AI" ranker).

Requires numpy:  pip install numpy
"""

import functools
import random
from collections import Counter

import numpy as np

# The puzzle from your image (0 = empty cell)
PUZZLE = [
        [1, 0, 0, 0, 0, 6, 0, 0, 0, 0, 11, 0, 0, 0, 0, 16],
        [0, 0, 7, 0, 0, 0, 0, 12, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 13, 0, 0, 0, 0, 2, 0, 0, 0, 0, 7, 0],
        [0, 14, 0, 0, 0, 0, 3, 0, 0, 0, 0, 8, 0, 0, 0, 0],
        [0, 0, 0, 5, 0, 0, 0, 0, 10, 0, 0, 0, 0, 15, 0, 0],
        [6, 0, 0, 0, 0, 11, 0, 0, 0, 0, 16, 0, 0, 0, 0, 5],
        [0, 0, 12, 0, 0, 0, 0, 1, 0, 0, 0, 0, 6, 0, 0, 0],
        [0, 0, 0, 0, 2, 0, 0, 0, 0, 7, 0, 0, 0, 0, 12, 0],
        [0, 4, 0, 0, 0, 0, 9, 0, 0, 0, 0, 14, 0, 0, 0, 0],
        [0, 0, 0, 10, 0, 0, 0, 0, 15, 0, 0, 0, 0, 4, 0, 0],
        [11, 0, 0, 0, 0, 16, 0, 0, 0, 0, 5, 0, 0, 0, 0, 10],
        [0, 0, 1, 0, 0, 0, 0, 6, 0, 0, 0, 0, 11, 0, 0, 0],
        [0, 0, 0, 0, 8, 0, 0, 0, 0, 13, 0, 0, 0, 0, 2, 0],
        [0, 9, 0, 0, 0, 0, 14, 0, 0, 0, 0, 3, 0, 0, 0, 0],
        [0, 0, 0, 15, 0, 0, 0, 0, 4, 0, 0, 0, 0, 9, 0, 0],
        [16, 0, 0, 0, 0, 5, 0, 0, 0, 0, 10, 0, 0, 0, 0, 15],
    ]
READS = Counter()    # counts cell reads, so we can compare methods
SEARCH = Counter()   # counts search nodes, dead ends and backtracks


def print_board(board):
    """Print the board as a grid of digits (0 shown as '.')."""
    for r in range(9):
        if r % 3 == 0 and r != 0:
            print("------+-------+------")
        line = ""
        for c in range(9):
            if c % 3 == 0 and c != 0:
                line += "| "
            line += (str(board[r][c]) if board[r][c] != 0 else ".") + " "
        print(line.rstrip())


def count_empties(board):
    """
    Count empty cells in each row and each column.
    Reads all 81 cells exactly once.
    Returns (row_empty, col_empty), two lists of length 9.
    """
    row_empty = [0] * 9
    col_empty = [0] * 9
    for r in range(9):
        for c in range(9):
            READS["full_count"] += 1
            if board[r][c] == 0:
                row_empty[r] += 1
                col_empty[c] += 1
    return row_empty, col_empty


def count_empties_naive(board, r, c):
    """The slow way for comparison: rescan row r and column c (18 reads)."""
    row_zeros = 0
    for cc in range(9):
        READS["naive_scan"] += 1
        if board[r][cc] == 0:
            row_zeros += 1
    col_zeros = 0
    for rr in range(9):
        READS["naive_scan"] += 1
        if board[rr][c] == 0:
            col_zeros += 1
    return row_zeros, col_zeros


def place(board, r, c, num, row_empty, col_empty):
    """Write num into empty cell (r, c) and update the counts in O(1)."""
    assert board[r][c] == 0, "cell must be empty"
    board[r][c] = num
    row_empty[r] -= 1
    col_empty[c] -= 1


def remove(board, r, c, row_empty, col_empty):
    """Clear cell (r, c) again (for backtracking) and update the counts in O(1)."""
    assert board[r][c] != 0, "cell must be filled"
    board[r][c] = 0
    row_empty[r] += 1
    col_empty[c] += 1


def most_constrained_cell(board, row_empty, col_empty):
    """
    Heuristic: among the empty cells, pick the one whose row or column
    has the fewest empty cells (the line closest to being full).
    Returns (r, c), or None if the board is full.
    """
    best, best_score = None, None
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                score = min(row_empty[r], col_empty[c])
                if best is None or score < best_score:
                    best, best_score = (r, c), score
    return best


def get_candidates(board, r, c):
    """
    Return the set of digits that could legally go in cell (r, c).
    Digits already in its row, column or 3x3 box are filtered out.
    A filled cell has no candidates, so an empty set is returned.
    """
    if board[r][c] != 0:
        return set()

    used = set()

    for cc in range(9):                        # the row
        READS["candidate_reads"] += 1
        used.add(board[r][cc])

    for rr in range(9):                        # the column
        READS["candidate_reads"] += 1
        used.add(board[rr][c])

    box_r, box_c = 3 * (r // 3), 3 * (c // 3)  # the 3x3 box
    for rr in range(box_r, box_r + 3):
        for cc in range(box_c, box_c + 3):
            READS["candidate_reads"] += 1
            used.add(board[rr][cc])

    used.discard(0)                            # 0 means empty, not a digit
    return set(range(1, 10)) - used


def build_candidates(board):
    """
    Run get_candidates on every cell.
    Returns a 9x9 grid of sets: the pile of possible digits for each cell.
    """
    return [[get_candidates(board, r, c) for c in range(9)] for r in range(9)]


def show_candidates(board, candidates):
    """
    Print the piles as a 9x9 grid.
    Filled cells show their digit; empty cells show their possible digits.
    """
    for r in range(9):
        if r % 3 == 0 and r != 0:
            print("-" * 76)
        line = ""
        for c in range(9):
            if c % 3 == 0 and c != 0:
                line += "| "
            if board[r][c] != 0:
                text = str(board[r][c])
            else:
                text = "".join(str(d) for d in sorted(candidates[r][c]))
            line += f"{text:<8}"
        print(line.rstrip())


def find_singles(board, candidates):
    """
    Return (row, col, digit) for every empty cell whose pile has exactly one digit.
    That digit is forced: the cell can hold nothing else.
    """
    singles = []
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0 and len(candidates[r][c]) == 1:
                (digit,) = candidates[r][c]
                singles.append((r, c, digit))
    return singles


def is_solved(board):
    """True if every row, column and 3x3 box holds the digits 1-9 exactly once."""
    digits = set(range(1, 10))
    for i in range(9):
        row = set(board[i])
        col = {board[r][i] for r in range(9)}
        box_r, box_c = 3 * (i // 3), 3 * (i % 3)
        box = {board[r][c] for r in range(box_r, box_r + 3)
                           for c in range(box_c, box_c + 3)}
        if row != digits or col != digits or box != digits:
            return False
    return True


# ---------------------------------------------------------------------------
# Part 4: backtracking search with a pluggable digit ranker
# ---------------------------------------------------------------------------

def solve_backtrack(board, rank):
    """
    Fill the board in place with backtracking. Returns True if solved.

    At each step: compute every cell's pile, pick the empty cell with the
    fewest candidates, and try its digits in the order `rank` returns.
    A cell with an empty pile is a dead end, so the search backs up at once.
    """
    SEARCH["nodes"] += 1
    empties = [(r, c) for r in range(9) for c in range(9) if board[r][c] == 0]
    if not empties:
        return True

    candidates = build_candidates(board)
    r, c = min(empties, key=lambda rc: len(candidates[rc[0]][rc[1]]))
    if not candidates[r][c]:
        SEARCH["dead_ends"] += 1
        return False

    for d in rank(board, candidates, r, c):
        board[r][c] = d
        if solve_backtrack(board, rank):
            return True
        board[r][c] = 0
    SEARCH["backtracks"] += 1
    return False


def digits_in_order(board, candidates, r, c):
    """Baseline ranker: try the digits in plain ascending order."""
    return sorted(candidates[r][c])


def digit_features(board, candidates, r, c, d):
    """
    Describe how digit d fits cell (r, c) as a list of 13 numbers.
      [0:9]  one-hot code for the digit
      [9]    size of the cell's pile, divided by 9
      [10]   cells in row r that could still take d, divided by 9
      [11]   cells in column c that could still take d, divided by 9
      [12]   cells in the 3x3 box that could still take d, divided by 9
    A value of 1/9 on [10], [11] or [12] means d fits only this cell in
    that unit, which is a hidden single and a strong hint.
    """
    onehot = [1.0 if d == k else 0.0 for k in range(1, 10)]
    pile = len(candidates[r][c]) / 9.0

    row_count = sum(1 for cc in range(9)
                    if board[r][cc] == 0 and d in candidates[r][cc])
    col_count = sum(1 for rr in range(9)
                    if board[rr][c] == 0 and d in candidates[rr][c])
    box_r, box_c = 3 * (r // 3), 3 * (c // 3)
    box_count = sum(1 for rr in range(box_r, box_r + 3)
                      for cc in range(box_c, box_c + 3)
                      if board[rr][cc] == 0 and d in candidates[rr][cc])

    return onehot + [pile, row_count / 9.0, col_count / 9.0, box_count / 9.0]


class DigitModel:
    """
    Logistic regression: estimates P(this digit is the correct one | features).
    Trained with plain gradient descent in numpy.
    """

    def __init__(self, n_features):
        self.w = np.zeros(n_features)
        self.b = 0.0

    def predict(self, X):
        z = np.clip(X @ self.w + self.b, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y, epochs=500, lr=0.5):
        n = len(y)
        for _ in range(epochs):
            error = self.predict(X) - y          # gradient of the log loss
            self.w -= lr * (X.T @ error) / n
            self.b -= lr * error.mean()


def digits_by_model(model, board, candidates, r, c):
    """AI ranker: try the digits the model rates most likely first."""
    digits = sorted(candidates[r][c])
    X = np.array([digit_features(board, candidates, r, c, d) for d in digits])
    probs = model.predict(X)
    order = np.argsort(-probs)
    return [digits[i] for i in order]


def random_full_grid(rng):
    """Build a random completed, valid 9x9 grid by randomized backtracking."""
    board = [[0] * 9 for _ in range(9)]

    def fill(pos=0):
        if pos == 81:
            return True
        r, c = divmod(pos, 9)
        digits = list(get_candidates(board, r, c))
        rng.shuffle(digits)
        for d in digits:
            board[r][c] = d
            if fill(pos + 1):
                return True
        board[r][c] = 0
        return False

    fill()
    return board


def make_training_data(n_puzzles, rng, holes=50):
    """
    Generate puzzles from random solved grids. Each empty cell contributes
    one row per candidate digit: its features, and a label of 1 if that
    digit is the true one in the generated solution.
    """
    X_rows, y_vals = [], []
    for _ in range(n_puzzles):
        solution = random_full_grid(rng)
        board = [row[:] for row in solution]
        for pos in rng.sample(range(81), holes):
            board[pos // 9][pos % 9] = 0
        candidates = build_candidates(board)
        for r in range(9):
            for c in range(9):
                if board[r][c] == 0:
                    for d in candidates[r][c]:
                        X_rows.append(digit_features(board, candidates, r, c, d))
                        y_vals.append(1.0 if d == solution[r][c] else 0.0)
    return np.array(X_rows), np.array(y_vals)


def train_digit_model(seed=0, n_puzzles=200):
    """Train the digit model on generated puzzles. Same seed, same model."""
    rng = random.Random(seed)
    X, y = make_training_data(n_puzzles, rng)
    model = DigitModel(X.shape[1])
    model.fit(X, y)
    print(f"Trained on {len(y):,} (cell, digit) examples "
          f"from {n_puzzles} generated puzzles")
    return model


def top_pick_accuracy(rank, rng, n_puzzles=50, holes=50):
    """
    Share of empty cells where the first digit a ranker tries is the true one.
    Uses freshly generated puzzles, so a trained model is tested on new data.
    """
    hits, total = 0, 0
    for _ in range(n_puzzles):
        solution = random_full_grid(rng)
        board = [row[:] for row in solution]
        for pos in rng.sample(range(81), holes):
            board[pos // 9][pos % 9] = 0
        candidates = build_candidates(board)
        for r in range(9):
            for c in range(9):
                if board[r][c] == 0:
                    first = rank(board, candidates, r, c)[0]
                    if first == solution[r][c]:
                        hits += 1
                    total += 1
    return hits / total


if __name__ == "__main__":
    board = [row[:] for row in PUZZLE]   # work on a copy

    # 1. Count once
    row_empty, col_empty = count_empties(board)
    print("Total empty cells:", sum(row_empty))
    print("Empty cells per row   :", row_empty)
    print("Empty cells per column:", col_empty)

    # 2. Any empty cell's line counts are now a lookup
    for r, c in [(0, 2), (2, 4), (8, 0)]:
        print(f"Cell ({r},{c}): row has {row_empty[r]} empty cells, "
              f"column has {col_empty[c]} (this one included)")

    # 3. Pick the most constrained empty cell
    cell = most_constrained_cell(board, row_empty, col_empty)
    print("Most constrained cell:", cell)

    # 4. Check that incremental updates match a full recount
    r, c = cell
    place(board, r, c, 1, row_empty, col_empty)   # dummy digit: only counts are tested
    assert (row_empty, col_empty) == count_empties(board)
    remove(board, r, c, row_empty, col_empty)
    assert (row_empty, col_empty) == count_empties(board)
    print("Incremental updates match a full recount: OK")

    # 5. Work comparison: rescanning per empty cell vs. counting once
    empty_cells = [(r, c) for r in range(9) for c in range(9) if PUZZLE[r][c] == 0]

    READS.clear()
    for r, c in empty_cells:
        count_empties_naive(PUZZLE, r, c)
    naive = READS["naive_scan"]

    READS.clear()
    count_empties(PUZZLE)
    precomputed = READS["full_count"]

    print(f"Rescan for each empty cell: {naive} cell reads")
    print(f"Count once, then look up  : {precomputed} cell reads")

    # 6. Build the pile of candidates for every cell
    READS.clear()
    candidates = build_candidates(board)
    print("\nCandidates for every cell (filled cells show their digit):")
    show_candidates(board, candidates)
    print(f"Cell reads to build candidates: {READS['candidate_reads']}")

    # 7. Cells with exactly one candidate: that digit is forced
    singles = find_singles(board, candidates)
    print(f"\nCells with exactly one candidate: {len(singles)}")
    for r, c, digit in singles:
        print(f"  Row {r + 1}, column {c + 1} must be {digit}")

    # 8. Train the learned digit ranker (the "AI" part)
    print("\nTraining the digit model...")
    model = train_digit_model()
    ai_rank = functools.partial(digits_by_model, model)

    # 9. First-choice accuracy on fresh puzzles (same puzzles for both rankers)
    plain_acc = top_pick_accuracy(digits_in_order, random.Random(12345))
    model_acc = top_pick_accuracy(ai_rank, random.Random(12345))
    print(f"First digit tried is correct, plain order: {plain_acc:.1%}")
    print(f"First digit tried is correct, model order: {model_acc:.1%}")

    # 10. Solve the real puzzle with each ranker and compare the search effort
    for name, rank in [("plain order", digits_in_order), ("model order", ai_rank)]:
        trial = [row[:] for row in PUZZLE]
        SEARCH.clear()
        solved = solve_backtrack(trial, rank)
        print(f"\nBacktracking, {name}: "
              f"{'solved' if solved and is_solved(trial) else 'NOT solved'}")
        print(f"  search nodes : {SEARCH['nodes']:,}")
        print(f"  dead ends    : {SEARCH['dead_ends']:,}")
        print(f"  backtracks   : {SEARCH['backtracks']:,}")

    print("\nSolved board:")
    print_board(trial)