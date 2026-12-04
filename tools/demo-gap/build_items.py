#!/usr/bin/env python3
"""Writes the test items of every family to results/demo-gap/items/<family>.jsonl (prompts as sent + gold)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import items_agent, items_extract, items_digest, items_interpreter, items_share  # noqa: E402

FAMILIES = {"agent": items_agent, "extract": items_extract, "digest": items_digest,
            "interpreter": items_interpreter, "share": items_share}
OUT = os.path.join(ROOT, "results/demo-gap/items")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, mod in FAMILIES.items():
        items = mod.build()
        assert len({i["id"] for i in items}) == len(items)
        with open(f"{OUT}/{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)} items")


if __name__ == "__main__":
    main()
