"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient, LLMError
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено достаточно данных для ответа."


def is_refusal(text: str) -> bool:
    """Распознаёт пустой ответ или явный отказ базы знаний."""
    normalized = " ".join(text.casefold().split()).strip()

    if not normalized:
        return True

    normalized = normalized.rstrip(".!?")

    return normalized == "в базе знаний не найдено" or normalized.startswith("в базе знаний не найдено ")


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отбирает факты по путям между опорными сущностями или их окрестности."""
    graph = kb.graph
    anchors = {f"{code_type(code)}:{code}" for code in find_codes(question)}
    if not anchors.issubset(graph.nodes):
        return Answer(REFUSAL, refused=True)
    anchors.update(f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary))
    anchors.intersection_update(graph.nodes)
    if not anchors:
        return Answer(REFUSAL, refused=True)

    undirected = graph.to_undirected(as_view=True)
    edges: set[tuple[str, str]] = set()

    def add_edge(u: str, v: str) -> None:
        if graph.has_edge(u, v):
            edges.add((u, v))
        if graph.has_edge(v, u):
            edges.add((v, u))

    if len(anchors) == 1:
        distances = nx.single_source_shortest_path_length(undirected, next(iter(anchors)), cutoff=2)
        edges.update(graph.subgraph(distances).edges())
    else:
        for start, end in combinations(sorted(anchors), 2):
            for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
                for u, v in zip(path[:-1], path[1:], strict=True):
                    add_edge(u, v)

    if len(anchors) > 1 and not edges:
        return Answer(REFUSAL, refused=True)

    pending = sorted(
        {node for edge in edges for node in edge if graph.nodes[node]["type"] == "Part"}
        | {node for node in anchors if len(anchors) == 1 and graph.nodes[node]["type"] == "Part"}
    )
    visited = set()
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        for target, attrs in graph[node].items():
            if attrs["type"] == "REPLACED_BY":
                edges.add((node, target))
                pending.append(target)
            elif attrs["type"] in {"SUPPLIED_BY", "IS_A"}:
                edges.add((node, target))

    facts = []
    sources = set()
    lines = []
    size = 0

    def edge_priority(edge: tuple[str, str]) -> tuple[int, str, str]:
        u, v = edge
        anchor_count = int(u in anchors) + int(v in anchors)
        return -anchor_count, u, v

    for u, v in sorted(edges, key=edge_priority):
        attrs = graph[u][v]
        fact = f"{graph.nodes[u]['name']} -{attrs['type']}-> {graph.nodes[v]['name']}"
        if attrs["type"] == "FAILED":
            fact += f" (количество зарегистрированных отказов: {attrs.get('weight', 1)})"
        line = f"{len(facts) + 1}. {fact}"
        if size + len(line) + 1 > 8000:
            break
        size += len(line) + 1
        lines.append(line)
        facts.append(fact)
        sources.update(source.split("#", 1)[0] for source in attrs.get("sources", []))
    if not facts:
        return Answer(REFUSAL, refused=True)

    reply = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ты технический ассистент сервисной службы «ПолярТех».\n"
                    "Отвечай строго по приведённым фактам.\n"
                    "Значения отношений графа:\n"
                    "BELONGS_TO — модель входит в продуктовую линейку.\n"
                    "HAS_PART — модель содержит указанную деталь.\n"
                    "IS_A — деталь относится к указанному типу компонента.\n"
                    "INDICATES — код ошибки указывает на отказ компонента.\n"
                    "FIXED_BY — ошибка устраняется указанным регламентом.\n"
                    "REPLACED_BY — старая деталь заменена новой.\n"
                    "SUPPLIED_BY — деталь поставляется указанным поставщиком.\n"
                    "FAILED — зарегистрирован отказ компонента у модели.\n"
                    "Определи, какую именно информацию запрашивает пользователь.\n"
                    "Используй только факты, необходимые для ответа на вопрос.\n"
                    "Если спрашивают регламент, назови его код SP-XXXX.\n"
                    "Если спрашивают компонент, назови компонент.\n"
                    "Если спрашивают поставщика, назови поставщика, а не номер детали.\n"
                    "При наличии REPLACED_BY используй актуальную деталь в конце цепочки.\n"
                    "Не добавляй посторонние рассуждения и неподтверждённые сведения.\n"
                    "Перед ответом проверь согласованность всех использованных фактов.\n"
                    "При сравнении количества отказов сначала суммируй значения, "
                    "затем называй компонент или модель с максимальным результатом.\n"
                    "Не выводи промежуточные рассуждения, сомнения и противоречивые выводы.\n"
                    "Ты выполняешь только поиск по базе знаний и не имеешь доступа к ERP.\n"
                    "Не утверждай, что заказ оформлен, и не имитируй выполнение операций.\n"
                    "Если запрошены цена, остатки или оформление заказа, сообщи, "
                    "что для этого необходим доступ к ERP.\n"
                    "Дай краткий, прямой и однозначный ответ на русском языке.\n"
                    "Если необходимых фактов действительно нет, ответь строго: "
                    "В базе знаний не найдено достаточно данных для ответа."
                ),
            },
            {"role": "user", "content": "Факты:\n" + "\n".join(lines) + f"\n\nВопрос: {question}"},
        ]
    )
    text = reply.content.strip()
    refused = is_refusal(text)

    return Answer(
        REFUSAL if refused else text,
        sorted(sources),
        facts,
        refused=refused,
    )


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Объединяет полезные частичные ответы по сводкам сообществ."""
    partials = []
    sources = set()
    for community in kb.communities:
        if not community.summary.strip():
            continue
        try:
            reply = llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Ты выполняешь этап Map глобального поиска по графу знаний.\n"
                            "Извлеки из сводки все факты, полезные для ответа на вопрос.\n"
                            "Используй исключительно информацию из переданной сводки.\n"
                            "Полный ответ на вопрос на этом этапе не обязателен.\n"
                            "Сохраняй промежуточные факты, которые могут быть объединены "
                            "с фактами из других сообществ.\n"
                            "При анализе отказов сохраняй названия линеек, моделей, "
                            "компонентов и точные числовые показатели.\n"
                            "При поиске деталей сохраняй каталожные номера, "
                            "принадлежность моделям, цепочки замен и поставщиков.\n"
                            "При поиске регламентов сохраняй связи между кодами ошибок, "
                            "компонентами и кодами регламентов.\n"
                            "Не путай модели оборудования, детали, компоненты и коды ошибок.\n"
                            "Не считай совместное упоминание сущностей доказательством связи.\n"
                            "Не выдумывай отсутствующие связи, факты и числа.\n"
                            "Не утверждай наличие деталей на складе, их стоимость "
                            "или факт оформления заказа.\n"
                            "ыыВ поле answer передай релевантные факты и частичный ответ "
                            "с обоснованием, если оно доступно.\n"
                            "Оцени полезность информации в поле score от 0 до 10:\n"
                            "0 — релевантные факты полностью отсутствуют;\n"
                            "1–4 — имеются отдельные полезные факты;\n"
                            "5–7 — имеется существенная часть необходимой информации;\n"
                            "8–9 — имеется почти полный ответ;\n"
                            "10 — сводка содержит полный обоснованный ответ.\n"
                            "При score 0 верни пустую строку в поле answer.\n"
                            "Не отбрасывай полезные факты только потому, что их "
                            "недостаточно для полного ответа."
                        ),
                    },
                    {"role": "user", "content": f"Сводка:\n{community.summary}\n\nВопрос: {question}"},
                ],
                json_schema=MAP_SCHEMA,
            )
            data = json.loads(reply.content)
        except (LLMError, ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        answer, score = data.get("answer"), data.get("score")
        if not isinstance(answer, str) or not answer.strip() or type(score) is not int or not 0 < score <= 10:
            continue
        partials.append(f"Сообщество {community.community_id}, оценка {score}: {answer}")
        community_nodes = set(community.nodes)
        outgoing_edges = list(kb.graph.out_edges(community_nodes, data=True))

        context_nodes = community_nodes | {v for _, v, _ in outgoing_edges}

        for node in sorted(context_nodes):
            attrs = kb.graph.nodes[node]
            sources.update(source.split("#", 1)[0] for source in attrs.get("sources", []))

        for _, _, attrs in outgoing_edges:
            sources.update(source.split("#", 1)[0] for source in attrs.get("sources", []))
    if not partials:
        return Answer(REFUSAL, refused=True)

    try:
        reply = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты технический ассистент сервисной службы «ПолярТех».\n"
                        "Тебе переданы частичные ответы по сводкам сообществ графа знаний.\n"
                        "Каждый частичный ответ имеет оценку полезности от 1 до 10.\n"
                        "Сформируй итоговый ответ на вопрос пользователя.\n"
                        "Если частичный ответ прямо отвечает на вопрос, используй его.\n"
                        "Для ответа достаточно одного релевантного частичного ответа.\n"
                        "Не требуй подтверждения одного факта несколькими сообществами.\n"
                        "Объединяй взаимодополняющие факты из разных сообществ.\n"
                        "Отсутствие информации в одном сообществе не опровергает "
                        "факты, найденные в другом сообществе.\n"
                        "Учитывай оценку полезности, но проверяй соответствие вопросу.\n"
                        "При сравнении статистики используй переданные числовые данные.\n"
                        "Не учитывай одну и ту же статистику повторно.\n"
                        "Не путай модели оборудования, детали, компоненты, "
                        "коды ошибок и регламенты.\n"
                        "Сохраняй точные каталожные номера и названия сущностей.\n"
                        "Не добавляй неподтверждённые факты и числа.\n"
                        "У тебя нет доступа к ERP, складским остаткам и ценам.\n"
                        "Не имитируй оформление заказов и другие операции ERP.\n"
                        "Отвечай кратко, прямо и однозначно на русском языке.\n"
                        "Если ни один частичный ответ не содержит необходимых "
                        "сведений, ответь строго: "
                        "В базе знаний не найдено достаточно данных для ответа."
                    ),
                },
                {"role": "user", "content": "\n".join(partials) + f"\n\nВопрос: {question}"},
            ]
        )
    except LLMError:
        return Answer(
            text="Не удалось объединить частичные ответы:\n\n" + "\n\n".join(partials),
            sources=sorted(sources),
            refused=False,
        )

    return Answer(
        REFUSAL if is_refusal(reply.content) else reply.content,
        sorted(sources),
        refused=is_refusal(reply.content),
    )
