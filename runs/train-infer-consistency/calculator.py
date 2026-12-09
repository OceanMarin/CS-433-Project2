"""Score catalog calculator output with the unchanged engine."""

from itertools import pairwise

from nanochat.engine import use_calculator



def tool_pairs(row):
    for message in row["messages"]:
        parts = message["content"]
        if isinstance(parts, list):
            for index, part in enumerate(parts):
                if part["type"] == "python":
                    assert index + 1 < len(parts) and parts[index + 1]["type"] == "python_output"
                    yield part["text"], parts[index + 1]["text"]
            for first, second in pairwise(parts):
                if second["type"] == "python_output":
                    assert first["type"] == "python"
            assert not parts or parts[0]["type"] != "python_output"


def result_text(tokenizer, expression):
    expression_ids = tokenizer.encode(expression)
    if expression_ids:
        result = use_calculator(tokenizer.decode(expression_ids))
        if result is not None:
            return str(result)
    return None


def parity_row(row, tokenizer):
    return all(result_text(tokenizer, expression) == stored for expression, stored in tool_pairs(row))
