import json
import os
from typing import Any


INPUT_FILES = [
    "/home/proj/24/cdstarung/ineqmath/results_grpo/models_results_dev_data/Qwen3-14B-LoRA-GRPO-ineqmath_dev_tokens_40000/results.json",
    "/home/proj/24/cdstarung/ineqmath/results/models_results_dev_data/Qwen3-14B-LoRA-ineqmath_dev_tokens_40000/results.json",
]


THINK_CLOSE_TAG = "</think>"


def extract_after_think(text: str) -> str:
    """Return substring of text that appears after the first </think>.

    If the closing tag is not found, return empty string per spec.
    """
    close_index = text.find(THINK_CLOSE_TAG)
    if close_index == -1:
        return ""
    return text[close_index + len(THINK_CLOSE_TAG) :]


def transform_json(obj: Any) -> Any:
    """Recursively traverse JSON-like structure and replace any 'response' field.

    - For any dict with key 'response' and string value, replace value with text after </think>.
    - Lists and nested dicts are handled recursively.
    - Non-container types are returned unchanged.
    """
    if isinstance(obj, dict):
        new_obj = {}
        for key, value in obj.items():
            if key == "response" and isinstance(value, str):
                new_obj[key] = extract_after_think(value)
            else:
                new_obj[key] = transform_json(value)
        return new_obj
    if isinstance(obj, list):
        return [transform_json(item) for item in obj]
    return obj


def process_file(input_path: str) -> None:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)

    processed = transform_json(data)

    output_dir = os.path.dirname(input_path)
    output_path = os.path.join(output_dir, "results_processed.json")

    tmp_output_path = output_path + ".tmp"
    with open(tmp_output_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)

    # Atomic-ish replace
    os.replace(tmp_output_path, output_path)

    print(f"Wrote: {output_path}")


def main() -> None:
    for path in INPUT_FILES:
        process_file(path)


if __name__ == "__main__":
    main()

