import numpy as np
def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:
    s_arr = np.asarray(s, dtype=float)
    g_arr = np.asarray(g, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    new_s = beta * s_arr + (1 - beta) * (g_arr ** 2)
    new_w = w_arr - (lr / np.sqrt(new_s + eps)) * g
    return new_w, new_s