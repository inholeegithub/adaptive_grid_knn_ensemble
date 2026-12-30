"""Check both sources and compare archived QR inputs. Use the checkout and its Case 7/11 archive by default."""

import ast
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import qr

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else here.parents[1]
archive = Path(sys.argv[2]) if len(sys.argv) > 2 else here.parent / "qr_inputs.npz"
sys.path.insert(0, str(root))
import scan_7stage_retrain as scan


def defined(text):
    return {
        node.name: ast.dump(node)
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef)
    }


script = defined((root / "scan_7stage_retrain.py").read_text())
notebook = json.loads((root / "scan_7stage_retrain.ipynb").read_text())
embedded = {}
for c in notebook["cells"]:
    if c["cell_type"] == "code":
        embedded.update(defined("".join(c["source"])))
for name in ["_joint_sample", "_cross_columns"]:
    assert script[name] == embedded[name], name
print("Identical scan and QR functions in both sources")
choose = scan._cross_columns
rng = np.random.default_rng(430)
n = np.array([0, 1, 5, 7, 10, 18, 20])
for b in (np.zeros((4, len(n))), np.ones((4, len(n)), complex)):
    assert np.array_equal(choose(b, n, 4), [0, 2, 4, 6])
    assert np.array_equal(choose(b, n, len(n)), np.arange(len(n)))
z = np.zeros((3, len(n)), dtype=complex)
z[0, 4] = 1j
z[1, 0] = 1j
z[1, -1] = 1
z[0, 4] *= 3
assert np.array_equal(choose(z, n, 2), [0, 4])
z[1, -1] += np.finfo(float).eps
assert np.array_equal(choose(z, n, 2), [0, 4])
z[1, -1] += 1e-8
assert np.array_equal(choose(z, n, 2), [4, 6])
print("Zero, rank-one, equal, nearly equal and separated columns passed")
for complex_mode in [False, True]:
    for trial in range(100):
        a = rng.normal(size=(8, 18))
        if complex_mode:
            a = a + 1j * rng.normal(size=a.shape)
        keep = qr(a, mode="economic", pivoting=True)[2]
        original = a.copy()
        for k in (1, 4, 8):
            sel = choose(a, np.arange(18), k)
            assert np.array_equal(sel, np.sort(keep[:k]))
        for scale in (1.0e-140, 1.0e140):
            assert np.array_equal(choose(a * scale, np.arange(18), 8), sel)
        assert np.array_equal(a, original)
print("200 full-rank comparisons against SciPy, input immutability and rescaling passed")
groups = defaultdict(list)
with np.load(archive, allow_pickle=False) as data:
    for key in data.files:
        if not key.startswith("A_"):
            continue
        b = data[key]
        x = data["x_" + key[2:]]
        prev = data["piv_" + key[2:]]
        idx = choose(b, x, len(b))
        groups[(b.shape, b.dtype.kind)].append((tuple(sorted(prev[: len(b)])), tuple(idx)))
for group, sets in groups.items():
    print(
        group,
        len(sets),
        "inputs",
        len({s[0] for s in sets}),
        "previous sets",
        len({s[1] for s in sets}),
        "revised sets",
    )
    assert len({s[1] for s in sets}) == 1
assert len(groups) == 4 and sum(map(len, groups.values())) == 36
