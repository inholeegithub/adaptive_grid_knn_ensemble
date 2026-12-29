"""Measure repeat variation on the real Case 11 cross-spline branch."""

from sensitivity import BASE, OUT, row_run, writecsv, ProcessPoolExecutor
from aggregate import pick, collect


def main():
    chosen = pick(collect()[0])
    tags = ["baseline", "robust"] * 16
    key = (11, "real", 1)
    with ProcessPoolExecutor(4) as pool:
        items = list(pool.map(row_run, [(key, chosen[t], 1) for t in tags]))
    rows = [
        dict(configuration=tag, repeat=i // 2 + 1, **r) for i, (tag, (r, h, _)) in enumerate(zip(tags, items))
    ]
    writecsv(OUT / "repeat_case11.csv", rows)
    for tag in ("baseline", "robust"):
        part = [r for r in rows if r["configuration"] == tag]
        print(
            tag,
            {r["coordinate_hash"][:10] for r in part},
            {r["points"] for r in part},
            min(r["target_pct"] for r in part),
            max(r["target_pct"] for r in part),
        )


if __name__ == "__main__":
    main()
