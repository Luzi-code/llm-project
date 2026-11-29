"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.infra.grounding import KINDS, canonical_name, code_type, find_codes, find_names, load_vocabulary
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

ex_1 = """миксер AR-210 содержит датчик температуры P-1099:
                    Ответ:{
                        "entities": [
                            {"type": "Part", "name": "P-1099"}, {"type":"Model","name":"AR-210"},
                            {"type": "Component", "name": "датчик температуры"}
                        ],
                        "relations": [
                            {"subject_type":"Model","subject":"AR-210",
                            "type":"HAS_PART","object_type":"Part","object":"P-1099"},
                            {"subject_type": "Part", "subject": "P-1099", "type": "IS_A",
                            "object_type": "Component", "object": "датчик температуры"},
                        ],
                        }
                        """

ex_2 = """#Регламент SP-108: Замена вентилятора испарителя
                        Регламент SP-108 применяется при ошибке E-24. \
Ошибка E-24 указывает на отказ узла «вентилятор испарителя». Норма времени – 55 минут."
                    Ответ:{
                        "entities": [
                            {"type": "ErrorCode", "name": "E-24"},
                            {"type": "Component", "name": "вентилятор испарителя"},
                            {"type": "Procedure", "name": "SP-108"},
                        ],
                        "relations": [
                            {"subject_type": "ErrorCode", "subject": "E-24",
                                "type": "INDICATES",
                                "object_type": "Component", "object": "вентилятор испарителя"},
                            {"subject_type": "ErrorCode", "subject": "E-24",
                                "type": "FIXED_BY",
                                "object_type": "Procedure", "object": "SP-108"},
                        ]
                    }"""

ex_3 = """Отчёт о выезде R-2025-026

                        Дата выезда: 27.07.2025. Город: Екатеринбург. Объект: супермаркет «Семейный».

                        Оборудование: витрина ar-320. На панели горел код Е-14, обрыв цепи датчика.

                        Диагностика показала отказ узла: датчик температуры. \
Узел заменён, оборудование запущено, температура вышла на режим за 50 минут.
            Ответ:{
                        "entities": [
                            {"type": "ErrorCode", "name": "Е-14"},
                            {"type": "Component", "name": "датчик температуры"},
                            {"type": "Model", "name": "AR-320"},
                        ],
                        "relations": [
                            {"subject_type": "ErrorCode", "subject": "Е-14",
                                "type": "INDICATES",
                                "object_type": "Component", "object": "датчик температуры"},
                            {
                            "subject_type": "Model", "subject": "AR-320",
                            "type": "FAILED",
                            "object_type": "Component", "object": "датчик температуры"
                        }
                        ],

                    }

"""

ex_4 = """ Текст: # Сервисный бюллетень SB-2025-07
P-3126 (реле давления) снята с производства. Вместо неё устанавливается P-3126B.
Поставщик детали P-3126B – «АвтоматикаСевер». \
Детали взаимозаменяемы по посадочным местам и разъёмам, доработка оборудования не требуется.
Новые заказы оформляются только на P-3126B.
Ответ:{
                "entities": [
                    {"type": "Part", "name": "P-3126"},
                    {"type": "Part", "name": "P-3126B"},
                    {"type": "Component", "name": "реле давления"},
                    {"type": "Supplier", "name": "АвтоматикаСевер"},
                ],
                "relations": [
                    {"subject_type": "Part", "subject": "P-3126",
                        "type": "IS_A",
                        "object_type": "Component", "object": "реле давления"},
                    {"subject_type": "Part", "subject": "P-3126B",
                        "type": "IS_A",
                        "object_type": "Component", "object": "реле давления"},
                    {"subject_type": "Part", "subject": "P-3126B",
                        "type": "SUPPLIED_BY",
                        "object_type": "Supplier", "object": "АвтоматикаСевер"},
                    {"subject_type": "Part", "subject": "P-3126",
                        "type": "REPLACED_BY",
                        "object_type": "Part", "object": "P-3126B"},
                ]
            }

"""


def _extract_explicit_relations(text: str) -> list[dict[str, str]]:
    """Извлекает явно выраженные структурные связи из документа."""
    relations = []

    # BELONGS_TO: явная принадлежность модели продуктовой линейке.
    for match in re.finditer(
        r"([A-ZА-Я]{2}-\d{3})\s+входит\s+в\s+линейку\s+[«\"]([^»\"\n]+)[»\"]",
        text,
        flags=re.IGNORECASE,
    ):
        model, product_line = match.groups()

        relations.append(
            {
                "subject_type": "Model",
                "subject": model,
                "type": "BELONGS_TO",
                "object_type": "ProductLine",
                "object": product_line,
            }
        )

    # HAS_PART: детали из раздела «Состав узлов».
    sections = re.finditer(
        r"^##\s+Состав узлов[ \t]*\n(.*?)(?=^#{1,6}\s|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )

    for section in sections:
        section_text = section.group(1)

        model_match = re.search(
            r"В\s+([A-ZА-Я]{2}-\d{3})\s+установлены\s+следующие\s+узлы",
            section_text,
            flags=re.IGNORECASE,
        )

        if model_match is None:
            continue

        model = model_match.group(1)

        for line in section_text.splitlines():
            if not line.lstrip().startswith(("-", "*")):
                continue

            for part in find_codes(line):
                if code_type(part) != "Part":
                    continue

                relations.append(
                    {
                        "subject_type": "Model",
                        "subject": model,
                        "type": "HAS_PART",
                        "object_type": "Part",
                        "object": part,
                    }
                )

    return relations


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
    result = ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)

    vocabulary = load_vocabulary("data/vocabulary.json")
    vocabulary_text = json.dumps(vocabulary, ensure_ascii=False)

    codes = set(find_codes(chunk.text))
    names = set(find_names(chunk.text, vocabulary))

    content = (
        f"Текст документа:\n{chunk.text}\n\n"
        f"Найденные коды: {sorted(codes)}\n"
        f"Найденные названия (тип, имя): {sorted(names)}\n"
        "Используй найденные кандидаты при извлечении."
    )

    if "Model" in {code_type(code) for code in codes} and "Part" in {code_type(code) for code in codes}:
        content += (
            " Если в тексте перечислены детали установленного оборудования, извлекай "
            "HAS_PART (Модель→Деталь), IS_A (Деталь→Узел) и SUPPLIED_BY (Деталь→Поставщик), "
            "если эти факты подтверждаются текстом. Модель из заголовка относится к перечню "
            "деталей, если контекст явно указывает на это."
        )

    if any(kind == "ErrorCode" for kind, _ in names) or any(code_type(code) == "ErrorCode" for code in codes):
        content += (
            " Для кодов ошибок извлекай INDICATES (Ошибка→Узел) и FIXED_BY "
            "(Ошибка→Регламент), если они подтверждаются текстом. Не меняй направление связей."
        )

    if any(code_type(code) == "Model" for code in codes):
        content += (
            " В отчёте о ремонте связь FAILED направлена от модели оборудования к "
            "компоненту, отказ которого зафиксирован. Не используй ID отчёта как модель."
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Извлеки максимально полный набор сущностей и связей из текста. "
                "Не пропускай связи, "
                "даже если они выражены косвенно. Один текст может подразумевать "
                "несколько связей разных типов. "
                "Проверь текст на наличие каждого допустимого типа связи. Возможные виды сущностей:"
                f"{ENTITY_TYPES}\n"
                f"Допустимые названия сущностей ProductLine, Component, Supplier: {vocabulary_text}\n"
                f"Если в тексте встречается последовательность из букв и цифр описанная в {KINDS}, "
                "это явный указатель на сущность из Model, Part, ErrorCode или Procedure. "
                "Их всех нужно добавить"
                "Помимо текста анализируй заголовок "
                "Возможные виды связей:"
                f"{RELATION_SIGNATURES}\n"
                "Семантика связей:\n"
                "BELONGS_TO — модель относится к продуктовой линейке.\n"
                "HAS_PART — модель содержит деталь.\n"
                "IS_A — деталь является экземпляром или представителем компонента.\n"
                "INDICATES — код ошибки указывает на неисправность компонента.\n"
                "FIXED_BY — ошибка устраняется процедурой/регламентом.\n"
                "REPLACED_BY — деталь заменяется другой деталью.\n"
                "SUPPLIED_BY — деталь поставляется поставщиком.\n"
                "FAILED — у модели отказал компонент.\n"
                "Все связи должны быть добавлены"
                f"""Пример 1: {ex_1}
                        Пример 2: {ex_2}
                        Пример 3: {ex_3}
                        Пример 4: {ex_4}
"""
            ),
        },
        {
            "role": "user",
            "content": content,
        },
    ]

    for _ in range(2):
        try:
            response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=4096)
            data = json.loads(response.content)

            if (
                not isinstance(data, dict)
                or not isinstance(data.get("entities"), list)
                or not isinstance(data.get("relations"), list)
            ):
                raise ValueError("Ожидались массивы entities и relations")

            required_fields = {
                "entities": ("type", "name"),
                "relations": (
                    "subject_type",
                    "subject",
                    "type",
                    "object_type",
                    "object",
                ),
            }

            for section, fields in required_fields.items():
                for item in data[section]:
                    if not isinstance(item, dict):
                        raise ValueError(f"Элемент {section} должен быть объектом")

                    if any(not isinstance(item.get(field), str) or not item[field].strip() for field in fields):
                        raise ValueError(f"Некорректные поля элемента {section}")

            break

        except Exception as exc:
            messages.append(
                {
                    "role": "user",
                    "content": f"Исправь предыдущий ответ. Ошибка: {exc}",
                }
            )
    else:
        return result

    data["relations"].extend(_extract_explicit_relations(chunk.text))

    entities = {}
    for item in data["relations"]:
        expected = RELATION_SIGNATURES.get(item["type"])
        actual = (item["subject_type"], item["object_type"])

        if expected != actual and expected == actual[::-1]:
            item["subject_type"], item["object_type"] = (item["object_type"], item["subject_type"])
            item["subject"], item["object"] = item["object"], item["subject"]

    dropped_entities = set()
    entity_candidates = list(data["entities"])

    entity_candidates.extend({"type": code_type(code), "name": code} for code in codes)

    entity_candidates.extend({"type": kind, "name": name} for kind, name in names)

    code_types = ("Model", "Part", "ErrorCode", "Procedure")

    for item in entity_candidates:
        name = canonical_name(item["type"], item["name"], vocabulary)

        if (
            name is None
            or (item["type"] in code_types and name not in codes)
            or (item["type"] not in code_types and (item["type"], name) not in names)
        ):
            dropped_name = name if name is not None else item["name"].strip().casefold()
            dropped_entities.add((item["type"], dropped_name))
            continue

        entity = Entity(item["type"], name)
        entities[entity.node_id] = entity

    result.dropped += len(dropped_entities)
    result.entities = list(entities.values())

    relations = set()

    for item in data["relations"]:
        # Зарегистрированные отказы извлекаются только из сервисных отчётов.
        if item["type"] == "FAILED" and not chunk.doc_id.startswith("report_"):
            result.dropped += 1
            continue

        subject_name = canonical_name(item["subject_type"], item["subject"], vocabulary)
        object_name = canonical_name(item["object_type"], item["object"], vocabulary)

        subject_valid = subject_name is not None and (
            (item["subject_type"] in code_types and subject_name in codes)
            or (item["subject_type"] not in code_types and (item["subject_type"], subject_name) in names)
        )

        object_valid = object_name is not None and (
            (item["object_type"] in code_types and object_name in codes)
            or (item["object_type"] not in code_types and (item["object_type"], object_name) in names)
        )

        subject = Entity(item["subject_type"], subject_name) if subject_valid else None
        object_ = Entity(item["object_type"], object_name) if object_valid else None

        if subject and object_:
            relation = Relation(subject, item["type"], object_)

            if relation.matches_schema():
                entities[subject.node_id] = subject
                entities[object_.node_id] = object_
                result.entities = list(entities.values())
                relations.add(relation)
                continue

        if not subject or not object_ or not relation.matches_schema():
            result.dropped += 1
            continue
    result.entities = sorted(
        entities.values(),
        key=lambda entity: entity.node_id,
    )

    result.relations = sorted(
        relations,
        key=lambda r: (r.subject.node_id, r.type, r.object.node_id),
    )

    return result
