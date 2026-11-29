"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
import re
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient, LLMError
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "В базе знаний не найдено достаточно данных для ответа."


def is_refusal(text: str) -> bool:
    """Распознаёт пустой ответ или явный полный отказ базы знаний."""
    normalized = " ".join(text.casefold().split()).strip()

    if not normalized:
        return True

    normalized = normalized.rstrip(".!?")

    return normalized in {
        "в базе знаний не найдено",
        "в базе знаний не найдено достаточно данных для ответа",
        "в базе знаний не найдено подтверждения ответа",
    }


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
                    "REPLACED_BY — согласно сервисным бюллетеням базы знаний, "
                    "исходная деталь снята с производства и заменена новой.\n"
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

    allowed_codes = set(find_codes(question + "\n" + "\n".join(facts)))
    unsupported_codes = set(find_codes(text)) - allowed_codes

    if unsupported_codes:
        correction = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Исправь ответ, используя только предоставленные факты. "
                        "Не добавляй неподтверждённые коды и каталожные номера. "
                        "Сохрани подтверждённую часть ответа. "
                        "Дай краткий ответ на русском языке."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Вопрос: {question}\n"
                        f"Факты:\n{chr(10).join(lines)}\n\n"
                        f"Предыдущий ответ:\n{text}\n\n"
                        f"Неподтверждённые коды: {sorted(unsupported_codes)}"
                    ),
                },
            ]
        )
        text = correction.content.strip()

        if set(find_codes(text)) - allowed_codes:
            text = REFUSAL

    refused = is_refusal(text)

    return Answer(
        REFUSAL if refused else text,
        sorted(sources),
        facts,
        refused=refused,
    )


def _derive_summary_facts(summaries: list[str]) -> list[str]:
    """Вычисляет производные факты из структурированных сводок."""
    relations: dict[str, set[tuple[str, str]]] = {
        "BELONGS_TO": set(),
        "HAS_PART": set(),
        "REPLACED_BY": set(),
        "INDICATES": set(),
        "FIXED_BY": set(),
    }

    for summary in summaries:
        for line in summary.splitlines():
            match = re.fullmatch(
                r"([A-Z_]+):\s*(.+?)\s*->\s*(.+)",
                line.strip(),
            )

            if not match:
                continue

            relation, left, right = match.groups()

            if relation not in relations:
                continue

            subjects = [item.strip() for item in left.split(",")]
            objects = [item.strip() for item in right.split(",")]

            relations[relation].update((subject, obj) for subject in subjects for obj in objects if subject and obj)

    models_by_line: dict[str, set[str]] = {}
    parts_by_model: dict[str, set[str]] = {}
    models_by_part: dict[str, set[str]] = {}
    procedures_by_error: dict[str, set[str]] = {}

    for model, line in relations["BELONGS_TO"]:
        models_by_line.setdefault(line, set()).add(model)

    for model, part in relations["HAS_PART"]:
        parts_by_model.setdefault(model, set()).add(part)
        models_by_part.setdefault(part, set()).add(model)

    for error, procedure in relations["FIXED_BY"]:
        procedures_by_error.setdefault(error, set()).add(procedure)

    discontinued = {old_part for old_part, _ in relations["REPLACED_BY"]}

    derived = []

    for line, models in sorted(models_by_line.items()):
        original_parts = {part for model in models for part in parts_by_model.get(model, set())}

        if original_parts:
            derived.append(f"Исходные детали линейки «{line}»: " + ", ".join(sorted(original_parts)))

        removed_parts = original_parts & discontinued

        if removed_parts:
            derived.append(
                f"Снятые с производства детали "
                f"из исходного состава линейки «{line}»: " + ", ".join(sorted(removed_parts))
            )

    for part, models in sorted(models_by_part.items()):
        derived.append(f"Деталь {part} установлена в моделях: " + ", ".join(sorted(models)))

    for error, component in sorted(relations["INDICATES"]):
        for procedure in sorted(procedures_by_error.get(error, set())):
            derived.append(f"Отказ компонента «{component}», ошибка {error}: регламент {procedure}")

    return derived


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Объединяет полезные частичные ответы по сводкам сообществ."""
    partials = []
    sources = set()
    relevant_summaries: list[str] = []
    for community in kb.communities:
        if not community.summary.strip():
            continue

        facts = [line.strip() for line in community.summary.splitlines() if line.strip()]

        numbered_facts = "\n".join(f"{index}. {fact}" for index, fact in enumerate(facts, start=1))

        try:
            reply = llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Ты выполняешь этап Map глобального поиска по графу знаний.\n"
                            "Тебе передан пронумерованный список подтверждённых фактов.\n"
                            "Твоя задача — выбрать номера фактов, которые могут "
                            "помочь ответить на вопрос пользователя.\n"
                            "Не отвечай на вопрос самостоятельно.\n"
                            "Не переписывай факты и не формулируй выводы.\n"
                            "Учитывай, что полный ответ может требовать объединения "
                            "фактов из нескольких сообществ.\n"
                            "Выбирай также промежуточные факты:\n"
                            "- принадлежность моделей к продуктовым линейкам;\n"
                            "- состав моделей и каталожные номера деталей;\n"
                            "- принадлежность деталей к типам компонентов;\n"
                            "- цепочки замен деталей;\n"
                            "- сведения о поставщиках;\n"
                            "- связи ошибок, компонентов и регламентов;\n"
                            "- статистику зарегистрированных отказов.\n"
                            "REPLACED_BY означает, что исходная деталь снята "
                            "с производства и заменена новой.\n"
                            "Если факт может быть полезен для дальнейшего "
                            "объединения сведений, обязательно выбери его.\n"
                            "Не требуй наличия полного ответа в одной сводке.\n"
                            "В поле answer верни только номера выбранных фактов "
                            "через запятую, без пояснений.\n"
                            "В поле score укажи целое число от 0 до 10.\n"
                            "0 — полезные факты отсутствуют;\n"
                            "1–4 — имеются промежуточные факты;\n"
                            "5–7 — имеются существенные сведения;\n"
                            "8–10 — имеются сведения для полного ответа.\n"
                            "Если полезных фактов нет, верни пустую строку "
                            "в поле answer и score 0."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (f"Факты сообщества:\n{numbered_facts}\n\nВопрос: {question}"),
                    },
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
        if re.fullmatch(r"\s*\d+(?:\s*,\s*\d+)*\s*", answer):
            selected_indices = set()

            for item in answer.split(","):
                index = int(item.strip()) - 1

                if 0 <= index < len(facts):
                    selected_indices.add(index)

            if not selected_indices:
                continue

            selected_facts = [facts[index] for index in sorted(selected_indices)]

            partial_answer = (
                "Приоритетные факты:\n"
                + "\n".join(selected_facts)
                + "\nПолная сводка сообщества:\n"
                + community.summary
            )
        else:
            partial_answer = f"Частичный ответ:\n{answer}\nИсходная сводка для проверки:\n{community.summary}"

        partials.append(f"Сообщество {community.community_id}, оценка {score}:\n" + partial_answer)
        relevant_summaries.append(community.summary)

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

    derived_facts = _derive_summary_facts(relevant_summaries)

    reduce_context = "\n".join(partials)

    if derived_facts:
        reduce_context += "\n\nПроизводные факты, вычисленные программно на основе исходных отношений:\n" + "\n".join(
            derived_facts
        )

    try:
        reply = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты технический ассистент сервисной службы «ПолярТех».\n"
                        "Тебе переданы результаты этапа Map "
                        "по нескольким сообществам графа знаний.\n"
                        "Результаты могут содержать оригинальные факты "
                        "или текстовые частичные ответы с исходными сводками.\n"
                        "Оригинальные факты используй непосредственно.\n"
                        "Производные факты вычислены программно "
                        "на основе точного сопоставления исходных отношений.\n"
                        "Если производный факт непосредственно отвечает "
                        "на вопрос пользователя, используй его в первую очередь.\n"
                        "Не пересчитывай самостоятельно уже вычисленные "
                        "пересечения множеств и принадлежность деталей моделям.\n"
                        "Не добавляй к вычисленным множествам другие сущности "
                        "на основании сходства названий или типов компонентов.\n"
                        "Отсутствие производного факта не означает "
                        "отсутствие соответствующей связи в базе знаний.\n"
                        "Не выводи промежуточные рассуждения и проверки "
                        "в окончательном ответе.\n"
                        "Текстовые частичные ответы проверяй по приложенным "
                        "исходным сводкам.\n"
                        "Игнорируй утверждения, не подтверждённые сводками.\n"
                        "Не воспринимай отсутствие информации в одном "
                        "сообществе как опровержение фактов другого сообщества.\n"
                        "Объедини подтверждённые факты для ответа "
                        "на вопрос пользователя.\n"
                        "Оценка сообщества отражает релевантность, "
                        "а не достоверность отдельных фактов.\n"
                        "Используй следующие значения отношений:\n"
                        "BELONGS_TO — модель входит в продуктовую линейку.\n"
                        "HAS_PART — модель содержит указанную деталь.\n"
                        "IS_A — деталь относится к указанному типу компонента.\n"
                        "INDICATES — код ошибки указывает на отказ компонента.\n"
                        "FIXED_BY — ошибка устраняется указанным регламентом.\n"
                        "REPLACED_BY — исходная деталь снята с производства "
                        "и заменена новой.\n"
                        "SUPPLIED_BY — деталь поставляется указанным поставщиком.\n"
                        "FAILED — зарегистрированные отказы компонента у модели.\n"
                        "Перечисление нескольких сущностей через запятую "
                        "означает отдельное отношение для каждой сущности.\n"
                        "Для определения подходящей детали сначала установи "
                        "тип компонента, затем найди деталь в составе "
                        "конкретной модели оборудования.\n"
                        "После определения исходной детали проследи всю "
                        "цепочку REPLACED_BY до последней доступной замены.\n"
                        "Новая деталь наследует применимость исходной детали "
                        "согласно подтверждённой цепочке замен.\n"
                        "Поставщика актуальной детали определяй по SUPPLIED_BY "
                        "для последней детали в цепочке замен.\n"
                        "Для поиска снятых с производства деталей используй "
                        "исходные детали отношений REPLACED_BY и проверяй "
                        "их принадлежность моделям нужной линейки.\n"
                        "Строго соблюдай направление и тип каждого отношения.\n"
                        "Разные каталожные номера обозначают разные детали.\n"
                        "Принадлежность двух деталей к одному типу IS_A "
                        "не означает их взаимозаменяемость, совместимость "
                        "или принадлежность одним и тем же моделям.\n"
                        "Взаимозаменяемость подтверждается исключительно "
                        "явной цепочкой REPLACED_BY.\n"
                        "Если спрашивают, в каких моделях установлена "
                        "конкретная деталь, найди все отношения HAS_PART, "
                        "в которых указан её точный каталожный номер.\n"
                        "Не заменяй искомый каталожный номер другим номером "
                        "даже при совпадении типа компонента.\n"
                        "Если спрашивают о деталях из руководств линейки, "
                        "сначала определи все модели через BELONGS_TO, "
                        "затем собери их исходные детали через HAS_PART.\n"
                        "Для определения снятых с производства деталей "
                        "найди пересечение исходных деталей моделей "
                        "с исходными вершинами отношений REPLACED_BY "
                        "из всех переданных сообществ.\n"
                        "Не включай промежуточные детали цепочки замен, "
                        "если они отсутствуют в исходном составе моделей.\n"
                        "Проверяй все переданные сообщества, "
                        "не останавливайся после первого совпадения.\n"
                        "При сравнении отказов используй готовые агрегированные "
                        "показатели и не учитывай одну статистику дважды.\n"
                        "Объединяй взаимодополняющие факты разных сообществ.\n"
                        "Не добавляй отсутствующие отношения, факты и числа.\n"
                        "Коды E обозначают ошибки, SP — регламенты, "
                        "P — каталожные номера деталей.\n"
                        "У тебя нет доступа к ERP, складским остаткам и ценам.\n"
                        "Не оформляй заказы и не имитируй операции ERP.\n"
                        "Отвечай кратко, прямо и однозначно на русском языке.\n"
                        "Если необходимых фактов недостаточно, ответь строго: "
                        "В базе знаний не найдено достаточно данных для ответа."
                    ),
                },
                {"role": "user", "content": reduce_context + f"\n\nВопрос: {question}"},
            ]
        )
    except LLMError:
        return Answer(
            text="Не удалось объединить частичные ответы:\n\n" + "\n\n".join(partials),
            sources=sorted(sources),
            refused=False,
        )

    text = reply.content.strip()
    # Global Search не выполняет операции ERP.
    if re.search(
        r"\b(?:заказ\s+(?:успешно\s+)?(?:оформлен|создан|размещён|размещен)"
        r"|(?:оформил|создал|разместил)\s+заказ)\b",
        text,
        flags=re.IGNORECASE,
    ):
        return Answer(REFUSAL, refused=True)

    question_codes = set(find_codes(question))
    answer_codes = set(find_codes(text))

    known_codes = {code for code in question_codes | answer_codes if f"{code_type(code)}:{code}" in kb.graph}

    if (question_codes | answer_codes) - known_codes:
        return Answer(REFUSAL, refused=True)

    refused = is_refusal(text)

    return Answer(
        REFUSAL if refused else text,
        sorted(sources),
        refused=refused,
    )
