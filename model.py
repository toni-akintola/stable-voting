import itertools
import random

import networkx as nx

from emergent.main import AgentModel


CANDIDATES = ["Alice", "Bob", "Carol", "Dave"]


def compute_margins(all_rankings: list[list[str]], candidates: list[str]) -> dict:
    margins = {(a, b): 0 for a in candidates for b in candidates if a != b}
    for ranking in all_rankings:
        for i, a in enumerate(ranking):
            for b in ranking[i + 1 :]:
                margins[(a, b)] += 1
                margins[(b, a)] -= 1
    return margins


def is_defeated(a: str, b: str, margins: dict, candidates: list[str]) -> bool:
    threshold = margins[(b, a)]
    if threshold <= 0:
        return False
    visited = {a}
    frontier = [a]
    while frontier:
        current = frontier.pop()
        for c in candidates:
            if c not in visited and margins[(current, c)] >= threshold:
                if c == b:
                    return False
                visited.add(c)
                frontier.append(c)
    return True


def stable_voting(margins: dict, candidates: list[str]) -> str:
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 2:
        a, b = candidates
        return a if margins[(a, b)] >= 0 else b

    matchups = sorted(
        [(a, b) for a in candidates for b in candidates if a != b],
        key=lambda pair: margins[pair[0], pair[1]],
        reverse=True,
    )
    claims = {}
    for sub_winner_candidate, removed in matchups:
        remaining = [c for c in candidates if c != removed]
        sub_winner = stable_voting(margins, remaining)
        if sub_winner != sub_winner_candidate:
            continue
        if margins[(sub_winner, removed)] > 0:
            if not is_defeated(sub_winner, removed, margins, candidates):
                margin_val = margins[(sub_winner, removed)]
                if sub_winner not in claims or margin_val > claims[sub_winner]:
                    claims[sub_winner] = margin_val

    if claims:
        return max(claims, key=lambda c: claims[c])

    undefeated = [
        c
        for c in candidates
        if not any(is_defeated(c, d, margins, candidates) for d in candidates if d != c)
    ]
    if undefeated:
        return max(
            undefeated,
            key=lambda c: sum(1 for d in candidates if d != c and margins[(c, d)] > 0),
        )
    return max(
        candidates, key=lambda c: sum(margins[(c, d)] for d in candidates if d != c)
    )


def ranking_to_scores(ranking: list[str]) -> dict[str, float]:
    n = len(ranking)
    return {c: (n - i) for i, c in enumerate(ranking)}


def scores_to_ranking(scores: dict[str, float]) -> list[str]:
    return sorted(scores.keys(), key=lambda c: scores[c], reverse=True)


def blend_scores(
    own: dict[str, float],
    neighbor_avg: dict[str, float],
    ideal: dict[str, float],
    winner: str,
    learning_rate: float,
    winner_pull: float,
    stubbornness: float,
) -> dict[str, float]:
    blended = {}
    for c in own:
        social = (1 - learning_rate) * own[c] + learning_rate * neighbor_avg[c]
        blended[c] = stubbornness * ideal[c] + (1 - stubbornness) * social
    blended[winner] += winner_pull
    min_s = min(blended.values())
    max_s = max(blended.values())
    spread = max(max_s - min_s, 1e-9)
    n = len(own)
    blended = {c: 1 + (n - 1) * (blended[c] - min_s) / spread for c in blended}
    return blended


def _mean_satisfaction(graph: nx.Graph, key: str = "satisfaction") -> float:
    vals = [data[key] for _, data in graph.nodes(data=True)]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def _satisfaction_std_dev(graph: nx.Graph, key: str = "satisfaction") -> float:
    vals = [data[key] for _, data in graph.nodes(data=True)]
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


# --- Unified Initial Data Generation Function ---
def generateInitialData(model: AgentModel):
    candidates = model["candidates"]
    ranking = random.sample(candidates, len(candidates))
    scores = ranking_to_scores(ranking)
    return {
        "ranking": ranking,
        "scores": scores.copy(),
        "ideal": scores.copy(),
        # Meaningful value set in _sync_satisfaction_from_election once all rankings exist
        "satisfaction": 0.0,
    }


# --- Unified Timestep Data Generation Function ---
def generateTimestepData(model: AgentModel):
    candidates = model["candidates"]
    learning_rate = model["learning_rate"]
    winner_pull = model["winner_pull"]
    stubbornness = model["stubbornness"]
    graph = model.get_graph()

    all_rankings = [graph.nodes[n]["ranking"] for n in graph.nodes()]
    margins = compute_margins(all_rankings, candidates)
    winner = stable_voting(margins, candidates)

    updates = {}
    for node in graph.nodes():
        neighbors = list(graph.neighbors(node))
        own_scores = graph.nodes[node]["scores"]
        if neighbors:
            neighbor_avg = {c: 0.0 for c in candidates}
            for nb in neighbors:
                nb_scores = graph.nodes[nb]["scores"]
                for c in candidates:
                    neighbor_avg[c] += nb_scores[c]
            for c in candidates:
                neighbor_avg[c] /= len(neighbors)
        else:
            neighbor_avg = own_scores.copy()

        ideal = graph.nodes[node]["ideal"]
        new_scores = blend_scores(
            own_scores,
            neighbor_avg,
            ideal,
            winner,
            learning_rate,
            winner_pull,
            stubbornness,
        )
        new_ranking = scores_to_ranking(new_scores)
        winner_rank = new_ranking.index(winner)
        satisfaction = (len(candidates) - 1 - winner_rank) / (len(candidates) - 1)
        updates[node] = {
            "ranking": new_ranking,
            "scores": new_scores,
            "satisfaction": satisfaction,
        }

    for node, data in updates.items():
        graph.nodes[node].update(data)

    model["last_winner"] = winner
    model.set_graph(graph)


def _seed_nodes_watts_strogatz(model: AgentModel) -> None:
    """Populate node attrs using the same callback as Emergent's initialize_graph.

    Watts–Strogatz uses a custom graph, so we cannot call ``initialize_graph()`` (it
    would discard this graph and rebuild from ``num_nodes`` / ``graph_type``). Do
    not call ``initialize_graph()`` on a model that already has a WS graph set.
    """
    graph = model.get_graph()
    init_fn = model.initial_data_function
    for node in graph.nodes():
        graph.nodes[node].update(init_fn(model))


def _sync_satisfaction_from_election(model: AgentModel) -> None:
    """Run Stable Voting on current rankings and set satisfaction (no preference update).

    Per-node initial data cannot know the global winner; this aligns ``satisfaction``
    with the same definition as ``generateTimestepData`` at t = 0.
    """
    graph = model.get_graph()
    candidates = model["candidates"]
    all_rankings = [graph.nodes[n]["ranking"] for n in graph.nodes()]
    margins = compute_margins(all_rankings, candidates)
    winner = stable_voting(margins, candidates)
    m = len(candidates) - 1
    for n in graph.nodes():
        winner_rank = graph.nodes[n]["ranking"].index(winner)
        graph.nodes[n]["satisfaction"] = (m - winner_rank) / m
    model["last_winner"] = winner


# --- Model Construction ---
def constructModel(**parameter_overrides) -> AgentModel:
    model = AgentModel()
    model.update_parameters(
        {
            "num_nodes": 40,
            "graph_type": "watts_strogatz",
            "candidates": list(CANDIDATES),
            "learning_rate": 0.3,
            "winner_pull": 0.1,
            "stubbornness": 0.2,
            "convergence_data_key": "satisfaction",
            "convergence_std_dev": 0.02,
            "ws_k": 4,
            "ws_p": 0.2,
            "ws_rewire_seed": 42,
        }
    )
    if parameter_overrides:
        model.update_parameters(parameter_overrides)

    model.set_initial_data_function(generateInitialData)
    model.set_timestep_function(generateTimestepData)

    graph_type = model["graph_type"]
    if graph_type == "watts_strogatz":
        # Custom topology: seed here only. Never call initialize_graph() afterward
        # on this model — Emergent would replace the graph and re-run initial_data.
        G = nx.watts_strogatz_graph(
            n=model["num_nodes"],
            k=model["ws_k"],
            p=model["ws_p"],
            seed=model["ws_rewire_seed"],
        )
        model.set_graph(G)
        _seed_nodes_watts_strogatz(model)
    else:
        model.initialize_graph()

    _sync_satisfaction_from_election(model)
    return model


def run_simulation(
    max_timesteps: int = 500,
    convergence_std_dev: float | None = None,
    seed: int | None = None,
    print_every: int = 20,
    **model_kwargs,
) -> tuple[AgentModel, list[str], bool, int]:
    """
    Build a model (``constructModel`` defaults overridden by ``model_kwargs``),
    then advance until satisfaction std dev is below ``convergence_std_dev`` or
    ``max_timesteps``. Uses a local std dev check so Emergent does not print debug
    noise from ``is_converged``.

    Mean satisfaction is printed at round 0, then every ``print_every`` timesteps,
    on convergence, and once at the end if the last round was not already printed.

    Returns ``(model, winner_history, converged, steps)``.
    """
    if seed is not None:
        random.seed(seed)
    model = constructModel(**model_kwargs)
    if convergence_std_dev is not None:
        model["convergence_std_dev"] = convergence_std_dev
    threshold = model["convergence_std_dev"]

    g0 = model.get_graph()
    print(
        f"round {0:>4}  mean_satisfaction={_mean_satisfaction(g0):.6f}  "
        "(after initial election sync, before any timestep)"
    )

    winner_history: list[str] = []
    converged = False
    steps = 0
    for _ in range(max_timesteps):
        model.timestep()
        steps += 1
        winner_history.append(model["last_winner"])
        g = model.get_graph()
        std_ok = _satisfaction_std_dev(g) <= threshold
        if std_ok or (print_every > 0 and steps % print_every == 0):
            print(f"round {steps:>4}  mean_satisfaction={_mean_satisfaction(g):.6f}")
        if std_ok:
            converged = True
            break

    if print_every > 0 and steps > 0 and not converged and steps % print_every != 0:
        g = model.get_graph()
        print(
            f"round {steps:>4}  mean_satisfaction={_mean_satisfaction(g):.6f}  (final)"
        )

    return model, winner_history, converged, steps


if __name__ == "__main__":
    m, hist, ok, steps = run_simulation()
    g = m.get_graph()
    cands = m["candidates"]
    finals = [g.nodes[n]["ranking"] for n in g.nodes()]
    marg = compute_margins(finals, cands)
    fw = stable_voting(marg, cands)
    top = {c: 0 for c in cands}
    for n in g.nodes():
        top[g.nodes[n]["ranking"][0]] += 1
    print(
        f"steps={steps} converged={ok} final_winner={fw} "
        f"first_choice_counts={top} last_winner={hist[-1] if hist else None}"
    )
