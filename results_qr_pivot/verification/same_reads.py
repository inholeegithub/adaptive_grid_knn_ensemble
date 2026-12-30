"""Compare both policies on identical values at shared coordinates."""

from pathlib import Path
import json, itertools
from run_scans import evaluation, refs
from pilot import scan
import original, revised


def one(version, n, field, model, order):
    frozen = refs(n, field)[0]
    sc = scan(version, n, field, model, order, source=frozen)
    stats = evaluation(version, sc, n, field, model, order, Path("fixed_obs"))
    stats["version"] = version.__name__
    return stats


if __name__ == "__main__":
    Path("fixed_obs").mkdir(exist_ok=True)
    with open("fixed_obs/pairs.jsonl", "w") as dst:
        for n, field, model in itertools.product(range(1, 13), ["real", "complex"], [1, 2]):
            for m in [original, revised]:
                row = one(m, n, field, model, 1)
                assert row["passed"]
                print(json.dumps(row), file=dst, flush=True)
    print("48 fixed-reading pairs complete")
