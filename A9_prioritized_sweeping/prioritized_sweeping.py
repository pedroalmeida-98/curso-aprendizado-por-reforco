import heapq
import random
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


class LargeMaze:
    """Dyna Maze (6x9) escalado por fator k (Ex. 8.4 de Sutton & Barto)."""

    def __init__(self, scale=5):
        self.scale = scale
        self.rows = 6 * scale
        self.cols = 9 * scale

        # Layout base 6x9 (1 = parede)
        base_walls = [
            (1, 2), (2, 2), (3, 2),
            (4, 5),
            (0, 7), (1, 7), (2, 7),
        ]
        self.walls = set()
        for r, c in base_walls:
            for dr in range(scale):
                for dc in range(scale):
                    self.walls.add((r * scale + dr, c * scale + dc))

        # Início (2, 0) e Objetivo (0, 8) escalados
        self.start = (2 * scale, 0)
        self.goal = (0, 9 * scale - 1)
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Cima, Baixo, Esq, Dir
        self.optimal_steps = 14 * scale

    def step(self, state, action_idx):
        dr, dc = self.actions[action_idx]
        nr, nc = state[0] + dr, state[1] + dc
        if (
            0 <= nr < self.rows
            and 0 <= nc < self.cols
            and (nr, nc) not in self.walls
        ):
            next_state = (nr, nc)
        else:
            next_state = state

        reward = 1.0 if next_state == self.goal else 0.0
        done = next_state == self.goal
        return next_state, reward, done


def evaluate_greedy_policy(env, Q, max_steps=500):
    """Mede o comprimento do caminho da política gulosa atual."""
    state = env.start
    for step in range(1, max_steps + 1):
        q_vals = Q[state]
        # Desempate determinístico para avaliar estabilidade da política
        action = int(np.argmax(q_vals))
        state, _, done = env.step(state, action)
        if done:
            return step
    return max_steps


def run_dyna_q(env, n_planning=5, alpha=0.5, gamma=0.95, epsilon=0.1, seed=0):
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    Q = defaultdict(lambda: np.zeros(4))
    model = {}  # (s, a) -> (r, s_next)
    visited_sa = []
    visited_set = set()

    total_backups = 0
    history = []  # (backups, greedy_steps)

    while True:
        state = env.start
        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                max_q = np.max(Q[state])
                best = np.flatnonzero(np.isclose(Q[state], max_q))
                action = int(rng.choice(best))

            next_state, reward, done = env.step(state, action)

            # 1. Atualização direta (backup real)
            target = reward + (0.0 if done else gamma * np.max(Q[next_state]))
            Q[state][action] += alpha * (target - Q[state][action])
            total_backups += 1

            # Atualiza modelo
            if (state, action) not in visited_set:
                visited_set.add((state, action))
                visited_sa.append((state, action))
            model[(state, action)] = (reward, next_state, done)

            # 2. Planejamento aleatório (n backups simulados)
            for _ in range(n_planning):
                s_sim, a_sim = py_rng.choice(visited_sa)
                r_sim, sn_sim, d_sim = model[(s_sim, a_sim)]
                t_sim = r_sim + (0.0 if d_sim else gamma * np.max(Q[sn_sim]))
                Q[s_sim][a_sim] += alpha * (t_sim - Q[s_sim][a_sim])
                total_backups += 1

            state = next_state

        greedy_len = evaluate_greedy_policy(env, Q, max_steps=env.optimal_steps * 4)
        history.append((total_backups, greedy_len))
        if greedy_len <= env.optimal_steps:
            break

    return total_backups, greedy_len, history


def run_prioritized_sweeping(
    env, n_planning=5, alpha=0.5, gamma=0.95, epsilon=0.1, theta=1e-4, seed=0
):
    rng = np.random.default_rng(seed)

    Q = defaultdict(lambda: np.zeros(4))
    model = {}  # (s, a) -> (r, s_next, done)
    predecessors = defaultdict(set)  # s_next -> {(s, a)}
    pqueue = []  # min-heap com prioridade negativa: (-P, tie_breaker, s, a)
    in_queue = {}  # (s, a) -> melhor prioridade atual na fila
    counter = 0

    def push_priority(s, a, priority):
        nonlocal counter
        if priority > theta and priority > in_queue.get((s, a), 0.0):
            in_queue[(s, a)] = priority
            heapq.heappush(pqueue, (-priority, counter, s, a))
            counter += 1

    total_backups = 0
    history = []

    while True:
        state = env.start
        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                max_q = np.max(Q[state])
                best = np.flatnonzero(np.isclose(Q[state], max_q))
                action = int(rng.choice(best))

            next_state, reward, done = env.step(state, action)

            # Atualiza modelo e grafo de predecessores
            model[(state, action)] = (reward, next_state, done)
            predecessors[next_state].add((state, action))

            # Calcula erro de Bellman (prioridade) da transição observada
            target = reward + (0.0 if done else gamma * np.max(Q[next_state]))
            priority = abs(target - Q[state][action])
            push_priority(state, action, priority)

            # Loop de planejamento focado nos maiores erros
            steps_done = 0
            while pqueue and steps_done < n_planning:
                neg_p, _, s_sim, a_sim = heapq.heappop(pqueue)
                # Ignora entradas obsoletas na heap
                if -neg_p < in_queue.get((s_sim, a_sim), 0.0) - 1e-12:
                    continue
                in_queue.pop((s_sim, a_sim), None)

                r_sim, sn_sim, d_sim = model[(s_sim, a_sim)]
                t_sim = r_sim + (0.0 if d_sim else gamma * np.max(Q[sn_sim]))
                Q[s_sim][a_sim] += alpha * (t_sim - Q[s_sim][a_sim])
                total_backups += 1
                steps_done += 1

                # Propaga prioridade para todos os predecessores (s_bar, a_bar) -> s_sim
                v_s_sim = np.max(Q[s_sim])
                for s_bar, a_bar in predecessors[s_sim]:
                    r_bar, _, d_bar = model[(s_bar, a_bar)]
                    t_bar = r_bar + (0.0 if d_bar else gamma * v_s_sim)
                    p_bar = abs(t_bar - Q[s_bar][a_bar])
                    push_priority(s_bar, a_bar, p_bar)

            state = next_state

        greedy_len = evaluate_greedy_policy(env, Q, max_steps=env.optimal_steps * 4)
        history.append((total_backups, greedy_len))
        if greedy_len <= env.optimal_steps:
            break

    return total_backups, greedy_len, history


if __name__ == "__main__":
    env = LargeMaze(scale=5)  # Grade 30x45 (1.175 estados), ótimo = 70 passos
    n_seeds = 10

    dyna_backups, ps_backups = [], []
    for s in range(n_seeds):
        b_dyna, len_dyna, _ = run_dyna_q(env, seed=s)
        b_ps, len_ps, _ = run_prioritized_sweeping(env, seed=s)
        assert len_dyna == len_ps == env.optimal_steps
        dyna_backups.append(b_dyna)
        ps_backups.append(b_ps)

    mean_dyna = np.mean(dyna_backups)
    mean_ps = np.mean(ps_backups)
    print(f"Labirinto {env.rows}x{env.cols} | Caminho ótimo: {env.optimal_steps} passos")
    print(f"Dyna-Q               : {mean_dyna:,.0f} atualizações (média)")
    print(f"Prioritized Sweeping : {mean_ps:,.0f} atualizações (média)")
    print(f"Redução              : {mean_dyna / mean_ps:.1f}x menos atualizações")