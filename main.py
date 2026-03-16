from __future__ import annotations

from collections import deque


class BitBoard:
    def __init__(self, size: int, *, init_diag_mask: bool = False) -> None:
        assert size > 0, "BitBoard cannot have negative size."

        self.size = size
        self.bb = 0  # empty
        self.diags_mask = [0] * (size * size)

        # Pre-compute the possible diagonals
        if init_diag_mask:
            for col in range(size):
                col_shift = col * size
                for row in range(size):
                    mask = BitBoard._get_diags_mask(row, col, size)
                    i = col_shift + row
                    self.diags_mask[i] = mask

    def __hash__(self) -> int:
        return self.bb.__hash__()

    def copy(self) -> BitBoard:
        bb = BitBoard(self.size)
        bb.bb = self.bb
        bb.diags_mask = self.diags_mask
        return bb

    @staticmethod
    def _get_diags_mask(row: int, col: int, size: int) -> int:
        diags_mask = 0
        deltas = ((-1, -1), (1, -1), (-1, 1), (1, 1))

        for dx, dy in deltas:
            row2, col2 = row, col
            while True:
                row2 += dx
                col2 += dy
                if not ((size > row2 >= 0) and (size > col2 >= 0)):
                    break
                diags_mask |= 1 << (col2 * size + row2)

        return diags_mask

    def place_bishop(
        self,
        row: int | None = None,
        col: int | None = None,
        /,
        *,
        bitidx: int | None = None,
    ) -> None:
        """Sets the bit at the (row, col) or bitidx without checking the bit."""
        if bitidx is not None:
            assert bitidx >= 0 and bitidx < (self.size * self.size)
            self.bb |= 1 << bitidx
            return

        assert (row is not None) and (col is not None)
        assert (self.size > row >= 0) and (self.size > col >= 0), "Out of bounds."
        self.bb |= 1 << (col * self.size + row)

    def possible_cells(self) -> int:
        """Return the mask of cells where a bishop can be placed."""
        cells = (1 << (self.size * self.size)) - 1
        idx = 0
        mask = self.bb

        # Skip to the next set bit using the LSB trick
        while mask > 0:
            relative_offset = (mask & -mask).bit_length() - 1
            idx += relative_offset
            mask >>= relative_offset + 1
            diags_mask = self.diags_mask[idx]
            cells &= ~diags_mask
            cells &= ~(1 << idx)
            idx += 1

        return cells

    def print(self) -> None:
        """Iterate through columns and print the entire row at once."""
        full_row = (1 << self.size) - 1

        for col_idx in range(self.size):
            col_offset = col_idx * self.size
            bits = (self.bb >> col_offset) & full_row

            # 0 => padding, size for width, b for binary, reversed
            bitstr = f"{bits:0{self.size}b}"[::-1]
            print(bitstr)


class Solver:
    def __init__(
        self,
        bb: BitBoard,
        weights: list[list[int]] | None = None,
        debug: bool = False,
    ) -> None:
        assert (weights is None) or (
            (len(weights) == bb.size) and all(len(row) == bb.size for row in weights)
        ), "weights either not None or not size compatible."

        self.bb = bb
        self.seen_bbs = set[int]()
        self.bb_q = deque[int]()
        self.weights = weights
        self.debug = debug

    def raw_solve(self) -> set[BitBoard]:
        """Return the possible solved configurations unaccounting the weights."""
        solved = set[BitBoard]()
        self.bb_q.append(self.bb.bb)

        while len(self.bb_q) != 0:
            bb = self.bb_q.popleft()
            if bb in self.seen_bbs:
                continue

            self.seen_bbs.add(bb)
            board = self.bb
            board.bb = bb
            possible_pos = board.possible_cells()

            if possible_pos == 0:
                solved.add(board.copy())
                continue

            if self.debug:
                print("[self.debug] POSS POS:")
                print(possible_pos)
                print(mask_to_pos(possible_pos, self.bb.size))
                print()

            idx = 0
            while possible_pos > 0:
                rel_offset = (possible_pos & -possible_pos).bit_length() - 1
                idx += rel_offset
                possible_pos >>= rel_offset + 1

                temp_bb = board.bb
                board.place_bishop(bitidx=idx)

                if self.debug:
                    print("[self.debug] MOVE:", idx)
                    print("[self.debug] AFTER MOVE:")
                    board.print()
                    print()

                self.bb_q.append(board.bb)
                board.bb = temp_bb
                idx += 1

        return solved

    def solve(self) -> tuple[int | None, list[BitBoard]]:
        """Return the be configurations accounting the weights."""
        if self.weights is None:
            return None, list(self.raw_solve())

        potential_solved = list(self.raw_solve())
        scores = [0] * len(potential_solved)
        for i, board in enumerate(potential_solved):
            pos = mask_to_pos(board.bb, board.size)
            score = 0

            for x, y in pos:
                score += self.weights[y][x]

            scores[i] = score

        solved = list[BitBoard]()
        max_score = max(scores)
        for i, score in enumerate(scores):
            if score == max_score:
                solved.append(potential_solved[i])

        return max_score, solved


def mask_to_pos(mask: int, size: int) -> list[tuple[int, int]]:
    pos = list[tuple[int, int]]()
    idx = 0

    while mask > 0:
        rel_offset = (mask & -mask).bit_length() - 1
        idx += rel_offset
        mask >>= rel_offset + 1
        y, x = divmod(idx, size)
        pos.append((x, y))
        idx += 1

    return pos


if __name__ == "__main__":
    board = BitBoard(size=6, init_diag_mask=True)
    solver = Solver(
        board,
        [
            [1, 2, 3, 4, 5, 6],
            [5, 6, 1, 3, 4, 2],
            [4, 3, 2, 5, 6, 1],
            [2, 4, 5, 6, 1, 3],
            [6, 1, 4, 2, 3, 5],
            [3, 5, 6, 1, 2, 4],
        ],
        debug=False,
    )
    score, solved = solver.solve()
    print(f"Max score: {score}")

    for solved_bb in solved:
        solved_bb.print()
        print()
