"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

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
    relation_counts = Counter()
    failure_counts = Counter()
    failure_by_model = Counter()
    failure_by_line = Counter()
    failure_by_model_component = Counter()

    for node, attrs in sorted(subgraph.nodes(data=True)):
        entities.append(f"{attrs.get('type', '')}: {attrs.get('name', node)}")

    for u, v, attrs in outgoing_edges:
        relation = attrs["type"]
        weight = attrs.get("weight", 1)

        source = graph.nodes[u].get("name", u)
        target = graph.nodes[v].get("name", v)

        facts.append(f"{source} -{relation}-> {target}; вес: {weight}")

        relation_counts[relation] += weight
        if relation == "FAILED":
            failure_counts[target] += weight
            failure_by_model[source] += weight
            failure_by_model_component[(source, target)] += weight

            for line_node, line_attrs in graph[u].items():
                if line_attrs["type"] == "BELONGS_TO":
                    line_name = graph.nodes[line_node]["name"]
                    failure_by_line[(line_name, target)] += weight

    prompt = "\n".join(
        [
            f"Число сущностей сообщества: {len(community_nodes)}",
            f"Число сущностей с учётом соседних узлов: {len(context_nodes)}",
            f"Число исходящих связей: {len(outgoing_edges)}",
            "Сущности:",
            *entities,
            "Связи и их веса (число чанков):",
            *facts,
            "Суммы весов по типам связей:",
            *(f"{name}: {count}" for name, count in relation_counts.most_common()),
            "Суммы весов FAILED по компонентам:",
            *(f"{name}: {count}" for name, count in failure_counts.most_common()),
            "Суммы весов FAILED по моделям:",
            *(f"{name}: {count}" for name, count in failure_by_model.most_common()),
            "Суммы весов FAILED по линейкам и компонентам:",
            *(f"{line} — {component}: {count}" for (line, component), count in failure_by_line.most_common()),
            "Суммы весов FAILED по моделям и компонентам:",
            *(
                f"{model} — {component}: {count}"
                for (model, component), count in failure_by_model_component.most_common()
            ),
        ]
    )

    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ты формируешь информационную сводку графа знаний "
                    "сервисной службы «ПолярТех».\n"
                    "Сводка используется для последующего поиска и анализа данных.\n"
                    "Пиши на русском языке, не более 150 слов.\n"
                    "Используй компактный структурированный формат.\n"
                    "Сохраняй конкретные факты, а не общие описания.\n"
                    "Приоритеты содержания:\n"
                    "1. Принадлежность моделей к продуктовым линейкам.\n"
                    "2. Статистика FAILED по линейкам, моделям и компонентам.\n"
                    "3. Точные цепочки REPLACED_BY со всеми номерами деталей.\n"
                    "4. Соответствие моделей, деталей и типов компонентов.\n"
                    "5. Соответствие кодов ошибок, компонентов и регламентов.\n"
                    "6. Поставщики конкретных деталей.\n"
                    "Сохраняй точные каталожные номера и названия сущностей.\n"
                    "Не заменяй перечисления моделей и деталей диапазонами.\n"
                    "При наличии FAILED сохраняй готовые числовые показатели "
                    "с указанием соответствующих моделей и линеек.\n"
                    "Не смешивай статистику разных продуктовых линеек.\n"
                    "Не суммируй повторно разные представления одной статистики.\n"
                    "Не путай количество связей с суммой их весов.\n"
                    "Не трать слова на описание размера сообщества, "
                    "общего количества узлов и технической структуры графа.\n"
                    "Используй только переданные факты и готовые числа.\n"
                    "Не выдумывай данные и не пересчитывай статистику.\n"
                    "Если какой-либо тип сведений отсутствует, пропусти его."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]
    )

    return " ".join(response.content.split()[:150])
