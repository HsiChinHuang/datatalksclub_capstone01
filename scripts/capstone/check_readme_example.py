r"""cap-9 ac4 gate: validate the README API example against the frozen contract.

Extracts the first JSON object in README.md that contains the key
gap_history, asserts the four history arrays (gap_history, sub1_history,
sub2_history, sub3_history) each have length exactly 72, and validates the
payload against the predict service request schema - the Pydantic model
PredictRequest is imported from predict.py itself, so this check stays
aligned with the live service contract instead of restating it.

Failure arms (non-zero exit, named):
  NO_README     - README.md is absent at the repository root
  NO_EXAMPLE    - no JSON object containing gap_history was found
  MISSING_ARRAY - one of the four history keys is absent or not a list
  BAD_LENGTH    - a history array length is not 72
  SCHEMA_ERROR  - the payload fails PredictRequest validation, or
                  predict.py cannot be imported to obtain the schema

Run from the repo root with the shared venv interpreter:
    .venv\Scripts\python.exe -B scripts\capstone\check_readme_example.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
HISTORY_KEYS = ("gap_history", "sub1_history", "sub2_history", "sub3_history")
WINDOW = 72


def fail(arm, detail=""):
    print(arm, detail)
    sys.exit(1)


def iter_balanced_objects(text):
    """Yield each brace-balanced substring that starts at a '{' character.

    String-aware (quoted braces do not change the depth) so JSON embedded
    inside curl quoting or prose fences is scanned faithfully. Decoy
    objects that parse but lack the target key are skipped by the caller.
    """
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        j = i
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        yield text[i : j + 1]
                        break
            j += 1
        i = j + 1


def main():
    if not README.exists():
        fail("NO_README", str(README))
    text = README.read_text(encoding="ascii")

    obj = None
    for candidate in iter_balanced_objects(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "gap_history" in parsed:
            obj = parsed
            break
    if obj is None:
        fail("NO_EXAMPLE", "no JSON object containing gap_history in README.md")

    for key in HISTORY_KEYS:
        if key not in obj:
            fail("MISSING_ARRAY", key)
        value = obj[key]
        if not isinstance(value, list):
            fail("MISSING_ARRAY", key + " is not a list")
        if len(value) != WINDOW:
            fail(
                "BAD_LENGTH",
                "%s has length %d, expected %d" % (key, len(value), WINDOW),
            )

    # Schema validation against the live service contract (predict.py).
    sys.path.insert(0, str(ROOT))
    try:
        from predict import PredictRequest
    except Exception as exc:
        fail("SCHEMA_ERROR", "cannot import PredictRequest from predict.py: %r" % (exc,))
    try:
        PredictRequest(**obj)
    except Exception as exc:
        fail("SCHEMA_ERROR", repr(exc))

    print("README EXAMPLE OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
