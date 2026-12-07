import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


TYPES = {"positive": "Позитивный", "negative": "Негативный"}
TEXT_FIELDS = ("title", "preconditions", "expected")
TEXT = {"type": "string", "minLength": 1}


def generate(args):
    negative = args.count // 2 + args.count % 2
    positive = args.count - negative
    schema = {
        "type": "object",
        "properties": {
            "scenarios": {
                "type": "array",
                "minItems": args.count,
                "maxItems": args.count,
                "items": {
                    "type": "object",
                    "properties": {
                        **dict.fromkeys(TEXT_FIELDS, TEXT),
                        "type": {"type": "string", "enum": list(TYPES)},
                        "steps": {"type": "array", "minItems": 1, "items": TEXT},
                    },
                    "required": [*TEXT_FIELDS, "type", "steps"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["scenarios"],
        "additionalProperties": False,
    }
    prompt = f"""Сгенерируй {args.count} разных тестовых сценариев на русском языке.
Форма содержит поля «Имя пользователя», «Пароль», «Подтверждение пароля»
и кнопку «Зарегистрировать». Считай все поля обязательными. Пароль и
подтверждение должны совпадать. Корректные данные с новым именем создают
учётную запись. Не выдумывай ограничения длины, правила сложности,
точный текст сообщений или место перехода после регистрации.
Нужно ровно {positive} сценариев типа positive и {negative} типа negative.
Для позитивных сценариев используй разные наборы корректных данных
и явно указывай в предусловиях, что выбранное имя ещё не зарегистрировано.
Для негативных сначала проверь несовпадение двух заполненных паролей,
затем пустое имя с совпадающими паролями, затем полностью пустую форму.
Если нужны ещё негативные сценарии, добавь проверки пустых полей.
Для каждого негативного сценария укажи, что учётная запись не создаётся.
Укажи заголовок, предусловия, шаги с конкретными тестовыми данными и
наблюдаемый ожидаемый результат. Каждое текстовое поле и каждый шаг
должны быть одной строкой. В заголовке пиши только суть проверки,
без номера или типа. Названия элементов заключай в кавычки «». Верни
только JSON по заданной схеме."""
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if args.backend == "ollama":
        path = "/api/chat"
        payload.update(format=schema, options={"temperature": 0.2})
    else:
        path = "/v1/chat/completions"
        payload.update(temperature=0.2, response_format={
            "type": "json_schema",
            "json_schema": {"name": "registration_scenarios", "strict": True, "schema": schema},
        })
        token = os.getenv("LM_STUDIO_API_KEY")
        if token:
            headers["Authorization"] = f"Bearer {token}"

    for attempt in range(3):
        request = Request(
            args.url.rstrip("/") + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
        if args.backend == "lm-studio":
            result = result["choices"][0]
        try:
            scenarios = json.loads(result["message"]["content"])["scenarios"]
            validate(scenarios, positive, negative)
        except (ValueError, KeyError, TypeError) as error:
            if attempt == 2:
                raise ValueError(f"После трёх попыток: {error}") from error
            print(f"Повтор генерации ({attempt + 2}/3): {error}", file=sys.stderr)
            payload["messages"][0]["content"] = (
                f"{prompt}\nПредыдущий ответ не прошёл проверку: {error}. "
                "Верни полный исправленный набор. В заголовке каждого сценария "
                "укажи его отличительное условие или конкретное тестовое имя."
            )
        else:
            return scenarios


def validate(scenarios, positive, negative):
    if not isinstance(scenarios, list) or len(scenarios) != positive + negative:
        raise ValueError("Модель вернула неверное количество сценариев.")

    def valid_line(value):
        return isinstance(value, str) and bool(value.strip()) and len(value.splitlines()) == 1

    titles = set()
    for scenario in scenarios:
        if not isinstance(scenario, dict) or scenario.get("type") not in TYPES:
            raise ValueError("Модель вернула сценарий с неверным типом.")
        if not all(valid_line(scenario.get(field)) for field in TEXT_FIELDS):
            raise ValueError("В сценарии отсутствует обязательное однострочное поле.")
        steps = scenario.get("steps")
        if not isinstance(steps, list) or not steps or not all(map(valid_line, steps)):
            raise ValueError("В сценарии отсутствуют корректные шаги.")
        titles.add(scenario["title"].strip().casefold())
    if len(titles) != len(scenarios):
        raise ValueError("Модель вернула повторяющиеся заголовки.")
    if Counter(item["type"] for item in scenarios) != {"positive": positive, "negative": negative}:
        raise ValueError("Модель вернула неверное соотношение типов сценариев.")


def markdown(scenarios):
    lines = [
        "# Сценарии тестирования формы регистрации",
        "",
        "Допущения: все поля обязательны, пароли должны совпадать, "
        "а корректные данные с новым именем позволяют создать учётную запись.",
    ]
    for number, item in enumerate(scenarios, 1):
        lines.extend([
            "",
            f"## REG-{number:02d}. {item['title'].strip()}",
            "",
            f"**Тип:** {TYPES[item['type']]}",
            "",
            f"**Предусловия:** {item['preconditions'].strip()}",
            "",
            "**Шаги:**",
            "",
        ])
        lines.extend(f"{index}. {step.strip()}" for index, step in enumerate(item["steps"], 1))
        lines.extend(["", f"**Ожидаемый результат:** {item['expected'].strip()}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Генерация тестовых сценариев регистрации.")
    parser.add_argument("count", type=int, help="количество сценариев, минимум 2")
    parser.add_argument("--backend", choices=("ollama", "lm-studio"), default="ollama")
    parser.add_argument("--model", help="идентификатор модели на сервере")
    parser.add_argument("--url", help="базовый URL сервера без /api или /v1")
    parser.add_argument("--output", type=Path, default=Path("scenarios.md"))
    args = parser.parse_args()
    if args.count < 2:
        parser.error("Нужно минимум 2 сценария, чтобы включить оба типа.")
    if args.backend == "ollama":
        args.model = args.model or "qwen2.5:1.5b"
        args.url = args.url or "http://127.0.0.1:11434"
    else:
        if not args.model:
            parser.error("Для LM Studio укажите --model с идентификатором загруженной модели.")
        args.url = args.url or "http://127.0.0.1:1234"

    try:
        scenarios = generate(args)
        args.output.write_text(markdown(scenarios), encoding="utf-8")
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        print(f"Ошибка API HTTP {error.code}: {details}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"Не удалось записать сценарии: {error}", file=sys.stderr)
        return 1

    print(f"Записано сценариев: {len(scenarios)}. Файл: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
