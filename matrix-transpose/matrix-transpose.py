def matrix_transpose(A: list) -> list:
    return [list(row) for row in zip(*A)]