"""Build an offline Korean report from the numerical results."""

from aggregate import *
from html import escape
from collections import Counter

ROOT = OUT.parent


def load(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(x, digits=0):
    return f"{float(x):,.{digits}f}"


def pct(x, digits=5):
    return num(x, digits) + "%"


def par(p):
    return f"{p[0]:g}% · {p[1]:g} · {p[2]:g} · {p[3]:g}"


def table(columns, rows, css=""):
    return (
        '<div class="wrap"><table class="'
        + css
        + '"><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in columns)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def line(vals, style=""):
    return "<tr " + style + ">" + "".join(f"<td>{v}</td>" for v in vals) + "</tr>"


def make():
    meta = json.loads((ROOT / "selection.json").read_text())
    chosen = {k: tuple(v) for k, v in meta["chosen"].items()}
    rs, ds, ts = collect()
    ss = {s["configuration"]: s for s in load("summary")}
    em = {"real": "실수", "complex": "복소수", "all": "전체"}
    label = {
        "baseline": "기존",
        "selected": "측정점 최소",
        "unseen": "미측정점도 1% 이하",
        "robust": "권장 설정",
        "verified": "추가 검증 통과",
        "margin": "최대 오차 유지",
        "same_band": "기준 대역폭 일치",
    }
    names = {"tau": "임계값 τ", "a": "기본 비율 a", "gain": "가중치 g", "scale": "기준 지수 d"}
    basep = ss["baseline"]
    win = ss["selected"]
    risk = ss["margin"]
    exact = ss["same_band"]
    r = rs[chosen["selected"]]
    cm = load("comparison")
    basecase = next(
        q
        for q in load("stage4")
        if q["configuration"] == "baseline"
        and q["case"] == "5"
        and q["field"] == "complex"
        and q["model"] == "Multi-RBF"
    )
    newcase = next(
        q
        for q in load("stage4")
        if q["configuration"] == "selected"
        and q["case"] == "5"
        and q["field"] == "complex"
        and q["model"] == "Multi-RBF"
    )
    q5 = next(q for q in cm if q["case"] == "5" and q["field"] == "complex" and q["model"] == "Multi-RBF")
    block = sum(int(q["base_points"]) for q in cm if int(q["case"]) in (2,5))
    stats_table = table(
        [
            "조건",
            "τ · a · g · d",
            "총 측정점",
            "감소율",
            "출력 평균",
            "출력 최대",
            "고정 격자 최대",
            "입력 최대",
            "미측정점 최대",
            "주파수 오차 최대",
            "주파수 일치",
        ],
        [
            line(
                [
                    label[t],
                    par(chosen[t]),
                    num(z["points"]),
                    pct(z["saving_pct"], 2),
                    pct(z["mean_target_pct"]),
                    pct(z["max_target_pct"]),
                    pct(z["max_fixed_pct"]),
                    pct(z["max_input_pct"]),
                    pct(z["max_unseen_pct"]),
                    pct(z["max_f_error_pct"], 3),
                    z["matched_band"] + "/48",
                ],
                'class="hi"' if t == "selected" else "",
            )
            for t, z in ss.items()
        ],
    )
    blocks = table(
        ["데이터", "모델", "스캔", "기존", "최소 조건", "절감", "감소율", "출력 최대", "입력 최대"],
        [
            line(
                [
                    em[z["field"]],
                    z["model"] if z["model"] != "both" else "합계",
                    z["scans"],
                    num(z["base_points"]),
                    num(z["points"]),
                    num(z["saved"]),
                    pct(z["saving_pct"], 2),
                    pct(z["max_target_pct"]),
                    pct(z["max_input_pct"]),
                ],
                'class="hi"' if z["model"] == "both" else "",
            )
            for z in load("by_group")
            if z["configuration"] == "selected" and (z["field"] != "all" or z["model"] == "both")
        ],
    )
    controls = []
    lists = []
    for i, x in enumerate(PARAMS):
        items = sorted([s for s in rs.values() if s["axis"] in (x, "baseline")], key=lambda q: q[x])
        z = min([q for q in items if q["pass_output"] == 48], key=ranking)
        disp = lambda q: f"{q[x]:g}" + ("%" if i == 0 else "")
        controls.append(
            line(
                [
                    names[x],
                    disp(rs[BASE]),
                    disp(items[0]) + " – " + disp(items[-1]),
                    len(items),
                    disp(z),
                    num(z["points"]),
                    num(z["saved"]),
                    pct(z["saving_pct"], 2),
                    pct(z["max_target_pct"]),
                ]
            )
        )
        lists.append(
            "<details><summary>"
            + names[x]
            + " 세부 결과</summary>"
            + table(
                [names[x], "총 측정점", "절감", "출력 최대", "입력 최대", "출력 통과", "정상 수렴"],
                [
                    line(
                        [
                            disp(q),
                            num(q["points"]),
                            num(q["saved"]),
                            pct(q["max_target_pct"]),
                            pct(q["max_input_pct"]),
                            f"{q['pass_output']}/48",
                            f"{q['converged']}/48",
                        ],
                        (
                            'class="bad"'
                            if q["pass_output"] < 48
                            else ('class="hi"' if params(q) == BASE else "")
                        ),
                    )
                    for q in items
                ],
            )
            + "</details>"
        )
    ctl_table = table(
        [
            "변수",
            "기존",
            "탐색 범위",
            "조건 수",
            "통과 중 최소점 설정",
            "총 측정점",
            "절감",
            "감소율",
            "출력 최대",
        ],
        controls,
    )
    neighbors = load("neighbourhood")
    checks = []
    for tag in ("selected", "margin", "robust", "baseline"):
        tests = [u for u in neighbors if u["configuration"] == tag]
        count = sum(q["pass_output"] == "48" for q in tests)
        checks.append(
            "<details "
            + ("open" if tag == "selected" else "")
            + "><summary>"
            + label[tag]
            + f" 주변 설정 {len(tests)}개 중 {count}개 통과</summary>"
            + table(
                [
                    "변수",
                    "변경 전 값",
                    "변경값",
                    "총 측정점",
                    "출력 최대",
                    "입력 최대",
                    "출력 통과",
                    "정상 수렴",
                ],
                [
                    line(
                        [
                            names[q["perturbed"]],
                            f"{chosen[tag][PARAMS.index(q['perturbed'])]:g}",
                            f"{float(q[q['perturbed']]):g}",
                            num(q["points"]),
                            pct(q["max_target_pct"]),
                            pct(q["max_input_pct"]),
                            q["pass_output"] + "/48",
                            q["converged"] + "/48",
                        ],
                        'class="bad"' if int(q["pass_output"]) < 48 else "",
                    )
                    for q in tests
                ],
            )
            + "</details>"
        )
    live = []
    for q in cm:
        change = int(q["saved"]) != 0
        first = "<b>" + q["case"] + "</b>" if change else q["case"]
        live.append(
            line(
                [
                    first,
                    em[q["field"]],
                    q["model"],
                    q["base_stage"] + " → " + q["new_stage"],
                    num(q["base_points"]),
                    num(q["new_points"]),
                    num(q["saved"]),
                    pct(q["saving_pct"], 2),
                    pct(q["base_target_pct"]),
                    pct(q["new_target_pct"]),
                    pct(q["new_fixed_pct"]),
                    pct(q["new_input_pct"]),
                    q["base_target_side"] + " → " + q["new_target_side"],
                ],
                'data-change="'
                + str(int(change))
                + '" data-field="'
                + q["field"]
                + '" data-model="'
                + q["model"]
                + '" class="'
                + ("hi" if change else "")
                + '"',
            )
        )
    allcases = table(
        [
            "Case",
            "데이터",
            "모델",
            "종료 단계",
            "기존 점 수",
            "최소 점 수",
            "절감",
            "감소율",
            "기존 출력",
            "새 출력",
            "고정 격자 오차",
            "새 입력",
            "출력 한 변",
        ],
        live,
        "scans",
    )
    bars = []
    for i in [2, 5]:
        for m in ["real", "complex"]:
            rec = [q for q in cm if q["case"] == str(i) and q["field"] == m]
            before = sum(int(q["base_points"]) for q in rec)
            after = sum(int(q["new_points"]) for q in rec)
            bars.append(
                f'<div class="bar"><span>Case {i} · {em[m]}</span><div class="track"><div style="width:{100*before/10000:.3f}%;"><i style="width:{100*after/before:.3f}%"></i></div></div><span>{before:,} → <b>{after:,}</b></span><strong>−{100*(1-after/before):.1f}%</strong></div>'
            )
    worst = max(cm, key=lambda z: float(z["new_target_pct"]))

    def case_id(q):
        return f"{em[q['field']]} Case {q['case']} {q['model']}"

    sens_rows = table(
        [
            "임계값",
            "실수 Case 2",
            "복소수 Case 2",
            "실수 Case 5",
            "복소수 Case 5",
            "합계 48개",
            "출력 최대",
            "출력 통과",
        ],
        [
            line(
                [
                    f"{t:g}%",
                    *[num(z["case_" + n]) for n in ("2_real", "2_complex", "5_real", "5_complex")],
                    num(z["points"]),
                    pct(z["max_target_pct"]),
                    str(z["pass_output"]) + "/48",
                ],
                'class="bad"' if z["pass_output"] < 48 else "",
            )
            for t in (0.9, 1.1, 1.17, 1.171, 1.172, 1.187, 1.188)
            for z in [rs[(t, *BASE[1:])]]
        ],
    )
    page = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joint Scan · 국소 측정점 선정 파라미터 민감도</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f8;color:#142d3a;font:15px/1.68 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}}main{{max-width:1260px;margin:auto;padding:32px 22px 52px}}header,section{{background:white;padding:26px 30px;margin-bottom:18px;border-radius:12px;border:1px solid #dce5e9}}header{{background:#122f40;color:#f3fafa;border:none;padding:32px}}header p{{color:#d5e4eb}}header small{{font-weight:700;letter-spacing:.12em;color:#75ddc9}}h1{{font-size:clamp(24px,3.1vw,36px);letter-spacing:-.045em;line-height:1.3;margin:10px 0}}h2{{margin:0 0 12px;font-size:22px;letter-spacing:-.02em}}h3{{font-size:17px;margin:22px 0 8px}}p{{max-width:95ch;margin:9px 0 12px}}.metrics{{display:flex;gap:16px 48px;flex-wrap:wrap;padding-top:16px}}.metrics div{{display:flex;flex-direction:column;color:#d7e4e9;font-size:13px}}.metrics strong{{color:white;font-size:27px;line-height:1.3}}.metrics div:nth-child(2) strong{{color:#75ddc9}}.note{{font-size:14px;color:#4d6371}}.wrap{{overflow:auto;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:13.5px;white-space:nowrap}}td,th{{text-align:right;padding:9px 8px;border-bottom:1px solid #e3e9ed}}th{{background:#edf2f5;font-size:12.5px;color:#435a67}}th:first-child,td:first-child{{text-align:left}}.hi{{color:#005f57;background:#e7f7f4}}.bad{{color:#a74223;background:#fff4ef}}.bar{{display:grid;grid-template-columns:112px 1fr 136px 73px;align-items:center;gap:15px;margin:10px 0;font-size:14px}}.bar b,.bar strong{{color:#00776a}}.track>div{{background:#d0dde6;height:16px;border-radius:2px;overflow:hidden}}i{{display:block;height:100%;background:#078779}}details{{border-top:1px solid #e1e9ed;padding:9px 0}}summary{{color:#086d66;cursor:pointer;font-weight:600}}select,button{{font:inherit;font-size:14px;border:1px solid #bacbd4;border-radius:6px;padding:6px 12px;background:white;color:#153444}}.tools{{display:flex;gap:12px;align-items:center;flex-wrap:wrap}}a{{color:#006b65}}.formula{{display:inline-block;margin:4px 0;padding:8px 18px;background:#eef5f8;border-radius:5px;font:16px/1.6 ui-monospace,monospace}}.scans td{{font-size:12.75px}}.scans tbody tr:hover{{background:#f5eddd}}.hint{{border-left:3px solid #078779;padding:3px 14px;margin:17px 0 4px}}.hint p{{margin:4px 0}}@media(max-width:650px){{main{{padding:8px}}header,section{{padding:17px}}.bar{{grid-template-columns:1fr auto auto;gap:5px}}.track{{grid-row:2;grid-column:1/4}}}}@media print{{body{{background:white}}main{{padding:0}}header,section{{margin:0;padding:10px;border:0}}header,header p,header small,.metrics div,.metrics strong,.metrics div:nth-child(2) strong{{color:#142d3a}}.tools{{display:none}}.wrap{{overflow:visible}}td,th,.scans td{{font-size:8px;padding:4px 2px}}tr,h2{{break-inside:avoid}}}}
</style></head><body><main>
<header><small>JOINT SCAN &nbsp; / &nbsp; CASES 01–12</small>
<h1>국소 측정점 선정 기준의 민감도</h1>
<p>12개 함수의 실수·복소수 데이터에 Multi-KNN과 Multi-RBF를 적용했다. 공통 설정별로 48개 스캔의 출력 NRMSE가 각각 1% 이내일 때 총 측정점 수를 비교했다.</p>
<div class="metrics"><div>기존 총 측정점<strong>{num(basep['points'])}점</strong></div><div>탐색한 조건 중 최소<strong>{num(win['points'])}점</strong></div><div>절감<strong>{num(win['saved'])}점 · {pct(win['saving_pct'],2)}</strong></div><div>출력 최대 NRMSE<strong>{pct(win['max_target_pct'])}</strong></div></div>
</header>
<section><h2>01 &nbsp; 공통 설정별 결과</h2>
<p>48개 스캔을 비교한 {len(rs):,}개 조건 중 {meta['passed_output']:,}개에서 모든 출력이 통과했다. 측정점 수에는 예측 검증점도 포함했다. 동일한 위치는 각 스캔 안에서 한 번만 집계했다. {meta['passed_all']}개 조건이 출력·고정·입력 격자에서 모두 1% 이내였고, {meta['passed_strict_converged']}개는 프로그램의 추가 검증과 수렴 기준까지 만족했다.</p>
{stats_table}
<p class="note">오차 열은 스캔별 NRMSE의 산술평균 또는 최댓값이다. 출력은 각 스캔이 추정한 대역폭의 k = 10 격자, 고정 격자는 정답 대역폭으로 산정한 동일한 k = 10 격자, 입력은 전체 k = 20 격자이다. 주파수 오차는 기준 주파수에 대한 상대오차의 절댓값이다. 최소 조건에서는 실수 Case 2와 Case 5의 격자가 각각 857 × 857에서 829 × 829로, 279 × 279에서 273 × 273으로 바뀌었다. 고정 격자 열은 이 차이를 통제한다.</p>
<div class="hint"><p><b>측정점 수가 우선인 경우</b> &nbsp; {case_id(worst)}에서 출력 NRMSE가 {pct(win['max_target_pct'])}로 가장 컸다. 고정 격자와 입력 격자에서도 모두 1% 이하였으며 모든 스캔이 수렴했다.</p>
<p><b>미측정점도 1%로 제한할 경우</b> &nbsp; 최소 조건에서 미측정점만 따로 평가하면 최댓값이 {pct(win['max_unseen_pct'],6)}로 기존 2% 한도 안에 든다. 이 한도까지 1%로 낮추면 τ를 1.16%로 바꾼 {num(ss['unseen']['points'])}점이 가장 적고, 미측정점의 최대 오차는 {pct(ss['unseen']['max_unseen_pct'])}다.</p>
<p><b>오차 여유가 필요한 경우</b> &nbsp; 최소 조건에 {int(risk['points'])-int(win['points']):,}점을 더 쓰면 48개 중 최대 오차가 기존 수준으로 유지된다. 개별 스캔의 오차는 증가할 수 있다.</p>
<p><b>권장하는 실험 조건</b> &nbsp; τ = 1.15%, a = 0.085, g = 0.19, d = 30에서 총 {num(ss['robust']['points'])}점을 사용했다. 네 변수를 각각 양방향으로 조금씩 바꾼 여덟 조건에서도 모든 스캔이 통과했다. 최소 측정점 조건에서는 두 조건만 통과했다. 이 비교에서는 다섯 가지 대표 설정에 각각 여덟 가지 변화를 적용했다.</p>
<p><b>기준 주파수까지 일치해야 하는 경우</b> &nbsp; 기존보다 {num(exact['saved'])}점 적은 {num(exact['points'])}점으로 모든 주파수 빈과 격자 크기를 유지했다.</p></div>
</section>
<section><h2>02 &nbsp; 측정점이 줄어든 위치</h2>
<p>Case 2와 5의 8개 스캔에서 {block:,}점이 {block-int(win['saved']):,}점으로 줄었다({100*int(win['saved'])/block:.2f}% 감소). 기존과 최소 조건을 비교했을 때 나머지 40개 스캔의 측정점 수와 종료 단계는 모두 같았다.</p>
{''.join(bars)}<p class="note">모델 두 개의 합계다. 회색을 포함한 막대 전체가 기존 측정점 수이고, 청록색이 최소 조건의 측정점 수다.</p>
{blocks}
<h3>논문 표 2와 같은 복소수 Case 5 · Multi-RBF</h3>
<p>3단계까지의 측정 좌표와 대역폭 지수 b = 13은 같다. 4단계에서 임계값을 넘은 후보는 {num(basecase['above'])}개에서 {num(newcase['above'])}개로, 상위 선택 수는 {basecase['requested']}개에서 {newcase['requested']}개로 줄었다. 이미 측정한 점을 제외하고 새로 측정한 세부 지점은 {basecase['new4']}개와 {newcase['new4']}개다. 여기에 각각 검증점 32개를 더했다.</p>
<p>두 설정 모두 {q5['new_stage']}단계에서 종료됐다. 누적 측정점은 {num(q5['base_points'])}점에서 {num(q5['new_points'])}점으로, 출력 NRMSE는 {pct(q5['base_target_pct'])}에서 {pct(q5['new_target_pct'])}로 변했다.</p>
</section>
<section><h2>03 &nbsp; 어떤 변수가 측정점 수를 바꾸는가</h2>
<p>국소 세분화 단계에서는 직전 격자 값과 가우시안 평활값의 차이를 구하고, 그 크기를 다시 평활화해 세밀한 격자로 보간한다. 여기서 얻은 우선순위 η가 직전 격자 최대 진폭의 τ%를 넘는 후보의 수를 H로 둔다. H는 추가 측정의 규모를 정한다. 측정 순위는 η로 정한다.</p>
<div class="formula">α = clip(a + g (b / d)², a, 0.65)<br>Q = floor[α × clip(H, 360, 2500)]</div>
<p>이 식은 41 × 41로 시작하는 실수 Case 2와 실수·복소수 Case 5에 적용된다. b는 2단계 두 축의 99% 스펙트럼 에너지 지수 중 큰 값이다. 세 경우의 b는 각각 31, 14, 13이다. 13은 관측값이므로 고정했다. g와 d는 g/d²를 통해 작용하므로 두 변수를 동시에 조정할 때는 d를 30으로 고정했다. 실제 측정 수는 잔여 예산과 후보 수의 제한을 받고, 이미 측정한 위치는 제외한다.</p>
<p>21 × 21로 시작하는 복소수 Case 2에서는 α가 0.48로 고정되고 H의 상한은 1,750이다. 이 경우 τ만 영향을 준다. Case 1의 넓은 스펙트럼 분기와 나머지 9개 함수의 행·열 분기는 별도의 규칙으로 측정점을 정한다.</p>
<h3>한 변수만 바꾼 결과</h3><p>측정점 수에 가장 큰 영향을 준 변수는 기본 비율 a였다. 기존 설정에서 a만 0.09로 낮추면 81,930점으로 5,364점이 줄었다. τ만 1.17%로 높일 때의 절감량은 1,019점이었다.</p>
<p class="note">나머지 값은 기존 설정을 사용했다. 각 행의 조건 수에는 비교 기준인 기존 설정이 한 번씩 포함된다. 범위 안의 이산적인 후보만 시험했다.</p>
{ctl_table}
{''.join(lists)}
<h3>임계값과 종료 판단의 관계</h3>
<p>복소수 Case 2의 Multi-KNN에서 τ를 1.171%에서 1.172%로 높이면 6단계 예측 NRMSE가 0.93467%에서 1.03480%로 변한다. 이에 따라 7단계는 32점 확인에서 872점 세부 측정 및 검증으로 바뀐다. 측정점 수가 줄곧 감소하지 않는 이유다. 1.188%에서는 Multi-RBF의 출력 NRMSE가 1%를 넘는다. 아래에서 Case별 수는 두 모델의 합계이며 다른 계수는 기존 값이다.</p>
{sens_rows}
<h3>선택한 조건 주변의 변화</h3>
<p class="note">각 변수에 대해 양쪽 방향으로 한 번에 하나씩 바꿨다. τ는 ±0.01%p, a와 g는 각각 ±0.005, d는 ±1이다. 통과 수는 해당 변화에서도 48개 출력이 모두 1% 이하였던 조건 수다. 이 검사는 새 함수에 대한 일반화 성능을 평가하지 않는다.</p>
{''.join(checks)}
</section>
<section><h2>04 &nbsp; 48개 스캔의 개별 결과</h2>
<p class="note">기존 조건에서 최소 측정점 조건으로의 변화다. 청록색 행에서 측정점 수가 달라졌다. 격자 한 변의 숫자는 격자점 수다. 표시값을 반올림하기 전의 오차로 판정했다.</p>
<div class="tools"><label>데이터 <select id="field"><option value="">전체</option><option value="real">실수</option><option value="complex">복소수</option></select></label>
<label>모델 <select id="model"><option value="">전체</option><option>Multi-KNN</option><option>Multi-RBF</option></select></label>
<label><input type="checkbox" id="changed"> 점 수가 바뀐 스캔만</label><strong id="count">48개</strong></div>
{allcases}</section>
<section><h2>05 &nbsp; 검증 범위와 재현</h2>
<p>가산 잡음이 없는 [0,1] × [0,1]에서 99% 스펙트럼 에너지, 등방 좌표 정규화, 자동 위상 보정, Hybrid 3차 보간과 기존 종료 규칙을 유지했다. 기준장은 스캔이 끝난 뒤에만 평가했다. 실수는 스칼라 오차로, 복소수는 복소수 차이의 절댓값으로 계산했다.</p>
<div class="formula">NRMSE (%) = 100 × √(Σ|ŷ − y|² / Σ|y|²)</div>
<p>탐색 중에는 수식에 영향을 받지 않는 40개 스캔을 재사용했다. 복소수 Case 2는 τ가 같을 때 두 모델별로 재사용했다. 표의 대표 설정들은 원형 경로로 각 48개를 다시 계산했다. 기본 방문 순서도 기존과 최소 조건에 대해 각각 48개를 대조했다. 좌표 해시는 원형 방문 순서끼리만 비교했다. <a href="selection.json">검증 기록</a>에 재실행 간 최대 차이가 있다.</p>
<p>실수 Case 2의 Multi-RBF는 최소점, 미측정점 제한, 최대 오차 유지, 권장 설정에서 각각 5회 반복했다. 설정별로 측정 좌표와 출력 오차가 재현됐다. 반면 파라미터와 무관한 실수 Case 11의 Multi-KNN은 같은 설정을 반복해도 일부 좌표가 달라졌다. 기존 및 권장 조건을 각 16회 반복했을 때 모두 713점이었고, 출력 NRMSE 차이는 0.00000006%p 미만이었다. <a href="run/repeat_case2.csv">Case 2 반복값</a>과 <a href="run/repeat_case11.csv">Case 11 반복값</a>을 함께 제공한다.</p>
<p>여기서 얻은 최솟값은 시험한 공통 설정 중의 결과다. 같은 12개 함수에서 선택하고 다시 측정했으므로 새로운 함수와 잡음 조건에 대한 보장은 없다. 측정점 절감률은 실제 경과 시간의 단축률과 다를 수 있다.</p>
<p><a href="comparison.csv">48개 비교표</a> &nbsp;·&nbsp; <a href="grid.csv">전체 조건</a> &nbsp;·&nbsp; <a href="alternatives.csv">대표 설정별 수치</a> &nbsp;·&nbsp; <a href="stage4.csv">4단계 측정점</a> &nbsp;·&nbsp; <a href="README.md">재현 방법</a></p>
</section></main>
<script>
const byId = s => document.getElementById(s);
function filterRows() {{
 let count=0;
 for (const tr of document.querySelectorAll('table.scans tbody tr')) {{
 const ok=(!byId('field').value||byId('field').value===tr.dataset.field)&&(!byId('model').value||byId('model').value===tr.dataset.model)&&(!byId('changed').checked||tr.dataset.change==='1');
 tr.hidden=!ok; if(ok) count++;
 }}
 byId('count').textContent=count+'개';
}}
for (const id of ['field','model','changed']) byId(id).addEventListener('change',filterRows);
</script></body></html>"""
    (ROOT / "report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    make()
