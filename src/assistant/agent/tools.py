"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


def _schema(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


_PART = {"type": "string", "pattern": "^P-[0-9]{4}[A-Z]?$"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES}
_QUESTION = {"type": "string", "minLength": 1}

TOOL_SCHEMAS: list[dict] = [
    _schema("search_knowledge", "Найти конкретные факты в графе знаний", {"question": _QUESTION}),
    _schema("summarize_topic", "Обобщить сведения по теме", {"question": _QUESTION}),
    _schema("check_stock", "Проверить остаток детали на складе", {"part_id": _PART, "warehouse": _WAREHOUSE}),
    _schema("get_price", "Получить цену детали в рублях", {"part_id": _PART}),
    _schema(
        "create_service_order",
        "Создать сервисный заказ после подтверждения пользователя",
        {
            "part_id": _PART,
            "warehouse": _WAREHOUSE,
            "qty": {"type": "integer", "minimum": 1},
            "model": {"type": "string", "minLength": 1},
        },
    ),
]


def _valid_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_part(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"P-[0-9]{4}[A-Z]?", value) is not None


def _erp_call(method: Callable, **kwargs) -> dict:
    try:
        return method(**kwargs)
    except ErpNotFound as exc:
        return {"error": f"Данных в ERP нет: {exc}"}
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}"}


def _derive_facts(facts: list[str]) -> list[str]:
    """Вычисляет производные факты из подтверждённых отношений графа."""
    relations: dict[str, set[tuple[str, str]]] = {
        "INDICATES": set(),
        "HAS_PART": set(),
        "IS_A": set(),
        "REPLACED_BY": set(),
        "BELONGS_TO": set(),
    }

    for fact in facts:
        match = re.fullmatch(
            r"(.+?)\s+-([A-Z_]+)->\s+(.+)",
            fact.strip(),
        )
        if not match:
            continue

        source, relation, target = match.groups()

        if relation in relations:
            relations[relation].add((source.strip(), target.strip()))

    parts_by_model: dict[str, set[str]] = {}
    types_by_part: dict[str, set[str]] = {}
    replacements: dict[str, set[str]] = {}
    models_by_line: dict[str, set[str]] = {}

    for model, part in relations["HAS_PART"]:
        parts_by_model.setdefault(model, set()).add(part)

    for part, component in relations["IS_A"]:
        types_by_part.setdefault(part, set()).add(component)

    for old_part, new_part in relations["REPLACED_BY"]:
        replacements.setdefault(old_part, set()).add(new_part)

    for model, line in relations["BELONGS_TO"]:
        models_by_line.setdefault(line, set()).add(model)

    def final_part(part: str) -> str | None:
        visited: set[str] = set()

        while part in replacements:
            if part in visited:
                return None

            visited.add(part)
            candidates = replacements[part]

            if len(candidates) != 1:
                return None

            part = next(iter(candidates))

        return part

    derived: list[str] = []

    for error, component in sorted(relations["INDICATES"]):
        for model, parts in sorted(parts_by_model.items()):
            matching = {part for part in parts if component in types_by_part.get(part, set())}

            if len(matching) != 1:
                continue

            original = next(iter(matching))
            current = final_part(original)

            if current is None:
                continue

            derived.append(
                f"Ошибка {error} на модели {model}: "
                f"компонент — {component}; "
                f"исходная деталь — {original}; "
                f"деталь для заказа по известным связям — {current}."
            )

    for line, models in sorted(models_by_line.items()):
        original_parts = {part for model in models for part in parts_by_model.get(model, set())}

        discontinued = original_parts & replacements.keys()

        if discontinued:
            derived.append(
                f"Подтверждённые снятые с производства детали "
                f"из исходного состава линейки «{line}»: " + ", ".join(sorted(discontinued)) + "."
            )

    return derived


def _check_compatibility(
    kb: KnowledgeBase,
    part_id: str,
    model: str,
) -> dict:
    """Проверяет совместимость детали по HAS_PART и REPLACED_BY."""
    graph = kb.graph

    model_node = f"Model:{model.strip().upper()}"
    part_node = f"Part:{part_id.strip().upper()}"

    if model_node not in graph:
        return {
            "compatible": False,
            "error": f"Модель {model} не найдена в графе знаний.",
        }

    if part_node not in graph:
        return {
            "compatible": False,
            "error": f"Деталь {part_id} не найдена в графе знаний.",
        }

    pending = [target for _, target, data in graph.out_edges(model_node, data=True) if data.get("type") == "HAS_PART"]

    visited: set[str] = set()

    while pending:
        current = pending.pop()

        if current in visited:
            continue

        visited.add(current)

        if current == part_node:
            return {"compatible": True}

        for _, target, data in graph.out_edges(current, data=True):
            if data.get("type") == "REPLACED_BY":
                if target not in visited:
                    pending.append(target)

    return {
        "compatible": False,
        "error": (f"Совместимость детали {part_id} с моделью {model} не подтверждена графом знаний."),
    }


class AgentTools(dict):
    """Словарь инструментов с программной проверкой совместимости."""

    def __init__(self, tools: dict, kb: KnowledgeBase):
        super().__init__(tools)
        self._kb = kb

    def check_compatibility(self, part_id: str, model: str) -> dict:
        return _check_compatibility(self._kb, part_id, model)


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Возвращает пять инструментов с проверкой аргументов."""

    def search_knowledge(question: str) -> dict:
        if not _valid_text(question):
            return {"error": "Вопрос должен быть непустой строкой"}
        result = local_search(question, kb, llm)
        derived = _derive_facts(result.facts)

        return {
            "answer": result.text,
            "facts": result.facts + derived,
            "sources": result.sources,
            "refused": result.refused,
        }

    def summarize_topic(question: str) -> dict:
        if not _valid_text(question):
            return {"error": "Вопрос должен быть непустой строкой"}
        result = global_search(question, kb, llm)
        return {"answer": result.text, "sources": result.sources, "refused": result.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        if not _valid_part(part_id):
            return {"error": "Некорректный номер детали"}
        if warehouse not in WAREHOUSES:
            return {"error": "Неизвестный склад"}
        return _erp_call(erp.get_stock, part_id=part_id, warehouse=warehouse)

    def get_price(part_id: str) -> dict:
        if not _valid_part(part_id):
            return {"error": "Некорректный номер детали"}
        return _erp_call(erp.get_price, part_id=part_id)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if not _valid_part(part_id):
            return {"error": "Некорректный номер детали"}
        if warehouse not in WAREHOUSES:
            return {"error": "Неизвестный склад"}
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество должно быть положительным целым числом"}
        if not _valid_text(model):
            return {"error": "Не указана модель оборудования"}
        return _erp_call(erp.create_order, part_id=part_id, warehouse=warehouse, qty=qty, model=model)

    return AgentTools(
        {
            "search_knowledge": search_knowledge,
            "summarize_topic": summarize_topic,
            "check_stock": check_stock,
            "get_price": get_price,
            "create_service_order": create_service_order,
        },
        kb,
    )
