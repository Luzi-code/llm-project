"""Сообщества графа и их сводки. Требование FR-3."""

import re
from collections import Counter, defaultdict

import networkx as nx

from assistant.infra.llm import SEED, LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена."""
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))

    for u, v, attrs in sorted(graph.edges(data=True)):
        weight = attrs.get("weight", 1)

        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += weight
        else:
            undirected.add_edge(u, v, weight=weight)

    if undirected.size(weight="weight") == 0:
        groups = [{node} for node in undirected.nodes]
    else:
        groups = nx.community.louvain_communities(
            undirected,
            weight="weight",
            seed=SEED,
        )

    return [Community(i, nodes) for i, nodes in enumerate(sorted(sorted(group) for group in groups))]


def summarize_community(
    community: Community,
    graph: nx.DiGraph,
    llm: LLMClient,
) -> str:
    """Создаёт сводку сообщества одним вызовом модели."""
    community_nodes = set(community.nodes)

    outgoing_edges = sorted(graph.out_edges(community_nodes, data=True))

    context_nodes = community_nodes | {v for _, v, _ in outgoing_edges}

    subgraph = graph.subgraph(context_nodes)

    entities = []
    facts = []
    grouped_relations = defaultdict(list)
    failure_counts = Counter()
    failure_by_model = Counter()
    failure_by_line = Counter()

    for node, attrs in sorted(subgraph.nodes(data=True)):
        entities.append(f"{attrs.get('type', '')}: {attrs.get('name', node)}")

    for u, v, attrs in outgoing_edges:
        relation = attrs["type"]
        weight = attrs.get("weight", 1)

        source = graph.nodes[u].get("name", u)
        target = graph.nodes[v].get("name", v)

        if relation == "FAILED":
            facts.append(f"FAILED: {source} -> {target}: {weight}")
        elif relation in {"BELONGS_TO", "IS_A", "SUPPLIED_BY", "INDICATES"}:
            grouped_relations[(relation, target)].append(source)
        else:
            grouped_relations[(relation, source)].append(target)

        if relation == "FAILED":
            failure_counts[target] += weight
            failure_by_model[source] += weight

            for line_node, line_attrs in graph[u].items():
                if line_attrs["type"] == "BELONGS_TO":
                    line_name = graph.nodes[line_node]["name"]
                    failure_by_line[(line_name, target)] += weight
    for (relation, anchor), values in sorted(grouped_relations.items()):
        names = ",".join(sorted(set(values)))

        if relation in {"BELONGS_TO", "IS_A", "SUPPLIED_BY", "INDICATES"}:
            facts.append(f"{relation}: {names} -> {anchor}")
        else:
            facts.append(f"{relation}: {anchor} -> {names}")
    candidates = [
        *facts,
        *(f"Отказы по компонентам: {name} — {count}" for name, count in failure_counts.most_common()),
        *(f"Отказы по моделям: {name} — {count}" for name, count in failure_by_model.most_common()),
        *(
            f"Отказы по линейкам: {line}, {component} — {count}"
            for (line, component), count in failure_by_line.most_common()
        ),
    ]

    if not candidates:
        candidates = entities.copy()

    prompt = "\n".join(
        [
            "Подтверждённые факты:",
            *(f"{i}. {fact}" for i, fact in enumerate(candidates, start=1)),
        ]
    )

    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ты формируешь сводку сообщества графа знаний "
                    "сервисной службы «ПолярТех».\n"
                    "Тебе передан пронумерованный список подтверждённых фактов.\n"
                    "Расположи номера фактов в порядке убывания "
                    "их информационной ценности для поиска.\n"
                    "Учитывай следующие категории сведений:\n"
                    "- принадлежность моделей к продуктовым линейкам;\n"
                    "- статистика отказов;\n"
                    "- цепочки замен деталей;\n"
                    "- соответствие моделей, деталей и компонентов;\n"
                    "- соответствие ошибок и регламентов;\n"
                    "- поставщики деталей.\n"
                    "Сохраняй разнообразие категорий информации.\n"
                    "Учитывай взаимосвязанные факты, необходимые "
                    "для многошагового поиска.\n"
                    "Не переписывай факты и не добавляй новые сведения.\n"
                    "Верни только номера фактов через запятую "
                    "в порядке их значимости.\n"
                    "Каждый номер используй не более одного раза."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]
    )

    selected = []
    seen = set()

    for match in re.findall(r"\b\d+\b", response.content):
        index = int(match) - 1

        if 0 <= index < len(candidates) and index not in seen:
            selected.append(index)
            seen.add(index)

    selected.extend(index for index in range(len(candidates)) if index not in seen)

    summary = []
    word_count = 0

    for index in selected:
        fact = candidates[index]
        fact_words = len(fact.split())

        if word_count + fact_words > 150:
            continue

        summary.append(fact)
        word_count += fact_words

    return "\n".join(summary)
