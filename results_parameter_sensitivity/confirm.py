"""Check the limiting run across worker processes and the threshold transition."""

from sensitivity import BASE, OUT, row_run, writecsv, ProcessPoolExecutor
from aggregate import pick, collect


def main():
    chosen = pick(collect()[0])
    tags = ["selected", "unseen", "margin", "robust"] * 5
    runs = [((2, "real", 2), chosen[t], 1) for t in tags]
    transitions = [((2, "complex", 1), (t, *BASE[1:]), 1) for t in (1.171, 1.172)]
    with ProcessPoolExecutor(4) as pool:
        items = list(pool.map(row_run, runs + transitions))
    results = [
        dict(configuration=t, repeat=i // 4 + 1, **r) for i, (t, (r, _, _)) in enumerate(zip(tags, items))
    ]
    writecsv(OUT / "repeat_case2.csv", results)
    writecsv(
        OUT / "transition_case2.csv",
        [
            dict(tau_pct=par[0], **q)
            for (_, par, _), (_, h, _) in zip(transitions, items[len(tags) :])
            for q in h
        ],
    )
    for t in tags[:4]:
        rows = [r for r in results if r["configuration"] == t]
        print(
            t,
            len({r["coordinate_hash"] for r in rows}),
            {r["points"] for r in rows},
            min(r["target_pct"] for r in rows),
            max(r["target_pct"] for r in rows),
        )
        assert all(r["strict"] and r["fixed_pct"] <= 1 for r in rows)


if __name__ == "__main__":
    main()
