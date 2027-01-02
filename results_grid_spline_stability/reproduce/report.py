"""Build the Korean report from the verified result tables."""
import base64
from pathlib import Path
import pandas as pd
import markdown
from bs4 import BeautifulSoup

root=Path('out')
def get(p):
    return pd.read_csv(root/(p+'.csv'),encoding='utf-8-sig')

names={'low_noise_only':'기본값','stagewise':'단계별','continuous_noise':'적응형 평활화'}
def pick(d,policy,version):
    x=d[(d.policy==policy)&(d.version==version)]
    assert len(x)==1
    return x.iloc[0]

def num(x):
    if pd.isna(x):return '—'
    return f'{x:,.6f}' if 0<x<.01 else f'{x:,.4f}'

def rate(x):
    return '—' if pd.isna(x) else f'{x:.2f}'

def table(head, rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|:---|'+'---:|'*(len(head)-1)]+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])
def score_table(d, cases=False):
    entries=[]
    for pol,label in names.items():
        for tag,version in [('old','기존'),('new','수정')]:
            x=pick(d,pol,tag)
            entries.append([f'{label} {version}', f'{x.M_total:,.0f}', f'{x.M_mean:,.1f}',f'{x.A5_median:.3f}',
                            f'{x.A10_median:.3f}',num(x.NRMSE5_median),num(x.NRMSE10_median),
                            f'{x.J5:.0f}/{x.n:.0f}' if cases else rate(x.J5_pct),
                            f'{x.J10:.0f}/{x.n:.0f}' if cases else rate(x.J10_pct)])
    return table(['설정','총 측정점','평균 측정점','A₅','A₁₀','오차₅','오차₁₀','동시₅','동시₁₀'],entries)

def stop_table(d):
    entries=[]
    for pol,label in names.items():
        for tag,version in [('old','기존'),('new','수정')]:
            x=pick(d,pol,tag)
            entries.append([f'{label} {version}',rate(x.stage_mean),int(x.confirmed),int(x.correct_stop),int(x.false_stop),
                            rate(x.false_stop_pct),rate(x.false_among_confirmed_pct),int(x.accurate),num(x.NRMSE10_max)])
    return table(['설정','평균 단계','수렴 선언','정상 수렴','오판','전체 중 오판(%)','선언 중 오판(%)','두 격자 정확도 충족','최대 오차₁₀(%)'],entries)

def snr_table(d):
    entries=[]
    for snr in ['clean','50','40','30']:
        part=d[d.snr==snr]
        old,new=[pick(part,'continuous_noise',tag) for tag in ('old','new')]
        def change(col,fmt):
            return f'{old[col]:{fmt}} → {new[col]:{fmt}}'
        entries.append(['없음' if snr=='clean' else snr+' dB',change('M_mean',',.0f'),
                        change('NRMSE10_median','.3f'),change('J5_pct','.2f'),change('J10_pct','.2f'),
                        change('confirmed',',.0f'),change('false_stop',',.0f')])
    return table(['추가 잡음','평균 측정점','오차₁₀(%)','동시₅(%)','동시₁₀(%)','수렴 선언','오판'],entries)
def group_table(d):
    rows=[]
    for kind,mode in [('real','실수'),('complex','복소수')]:
        for model in ('Multi-KNN','Multi-RBF'):
            part=d[(d.kind==kind)&(d.model==model)]
            a,b=[pick(part,'continuous_noise',v) for v in ['old','new']]
            assert a.n==b.n==1200
            def delta(key,fmt='.2f'):
                return f'{a[key]:{fmt}} → {b[key]:{fmt}}'
            rows.append([mode+' '+model,delta('M_mean',',.0f'),delta('A5_median'),delta('A10_median'),
                         delta('NRMSE5_median','.3f'),delta('NRMSE10_median','.3f'),
                         delta('J5_pct'),delta('J10_pct'),delta('false_stop',',.0f')])
    return table(['자료형·모델','평균 측정점','A₅','A₁₀','오차₅','오차₁₀','동시₅(%)','동시₁₀(%)','오판'],rows)

def density_table(d):
    rows=[]
    for label in ['native','320','321','563']:
        part=d[d.nominal_input==label]
        for tag,version in [('old','기존'),('new','수정')]:
            r=pick(part,'continuous_noise',tag)
            x='함수별' if label=='native' else label
            rows.append([x+' '+version,int(r.smooth),f'{r.M_total:,.0f}',rate(r.A5_median),rate(r.A10_median),
                        num(r.NRMSE10_median), int(r.confirmed), int(r.false_stop),int(r.J5),int(r.J10)])
    return table(['한 변의 점 수','평활화','총 측정점','A₅','A₁₀','오차₁₀','수렴 선언','오판','동시₅','동시₁₀'],rows)
def edge_table(q):
    rows=[]
    for key,pol in [('H049-real-50-1','low_noise_only'),('H042-real-clean-1','stagewise'),('H018-complex-clean-1','low_noise_only')]:
        d=q[(q.run_id==key)&(q.rep==1)]
        x,y=[pick(d,pol,v) for v in ('old','new')]
        label=key.split('-')
        rows.append([label[0]+' '+('실수' if label[1]=='real' else '복소수'),'없음' if label[2]=='clean' else label[2]+' dB',
                     names[pol],f'{x.M:,} → {y.M:,}',f'{x.degree} → {y.degree}',num(x.E10_ref)+' → '+num(y.E10_ref),
                     x.stop+' → '+y.stop])
    return table(['함수','추가 잡음','설정','측정점','차수','오차₁₀(%)','종료'],rows)

def ci_table(d):
    labels={'M_saved_pct':'측정점 절감률(%)','delta_J5_pp':'동시₅ 변화(%p)','delta_J10_pp':'동시₁₀ 변화(%p)',
            'delta_false_among_confirmed_pp':'수렴 선언 중 오판율 변화(%p)'}
    items=[]
    for pol,label in names.items():
        for col,title in labels.items():
            row=d[(d.policy==pol)&(d.metric==col)].iloc[0]
            items.append([label,title,rate(row.change),rate(row.p025),rate(row.p975)])
    return table(['설정','지표','관측 변화','2.5 백분위','97.5 백분위'],items)
def compare_main():
    sq=get('square/summary')
    rect=get('rectangles/by_shape')
    h=get('synthetic/summary')
    snr=get('synthetic/by_snr')
    changes=get('synthetic/changes').set_index('policy')
    noise=get('noise/by_model')
    den=get('density/by_size')
    ex=get('synthetic/edge_examples')
    constraints=get('synthetic/density_checks')
    rr=snr
    guard=pick(h,'low_noise_only','new')
    guard0=pick(h,'low_noise_only','old')
    levels=rr[rr.snr=='30']
    trials=get('synthetic/spline_checks')
    rescued=trials[trials.version=='new']
    oldguard=trials[trials.version=='old']
    assert len(rescued)==len(oldguard)
    loud0=pick(levels,'continuous_noise','old')
    loud1=pick(levels,'continuous_noise','new')
    assert loud1.n==loud0.n==1200
    affected=get('synthetic/affected')
    dense=affected[affected.selection=='newly_smoothed']
    subset0=pick(dense,'continuous_noise','old')
    subset1=pick(dense,'continuous_noise','new')
    new=pick(h,'continuous_noise','new')
    prev=pick(h,'continuous_noise','old')
    ordinary=pick(h,'low_noise_only','new')
    other=pick(h,'stagewise','new')
    primary=changes.loc['continuous_noise']
    native=pick(sq,'low_noise_only','new')
    suites=get('tests/summary')
    corr=get('tests/reference_access')
    assert len(corr)==144 and corr.filter(like='same_').all().all()
    assert (get('square/changes').same_route==48).all()
    assert get('square/changes')[['max_abs_delta_E5','max_abs_delta_E10']].max().max()<1.e-8
    pairs=get('square/paired')
    assert (pairs.stage_old==pairs.stage_new).all() and (pairs.stop_old==pairs.stop_new).all() and (pairs.M_old==pairs.M_new).all()
    assert (get('noise/changes').same==1050).all()
    assert (noise.J10==510).all() and (noise.J5==360).all()
    assert (den[den.policy.eq('continuous_noise')&den.version.eq('new')].J10==15).all()
    assert (sq.accurate==48).all() and (sq.false_stop==0).all()
    assert len(constraints)==new.smooth
    small=constraints[constraints.smooth_shape!='33|33']
    txt=f"""# Joint Scan의 평활화 격자와 고차 보간 검증

기존 버전 §31ad56b§와 수정한 Python·노트북을 같은 측정 조건으로 비교했다. 각 검증은 장비 없이 실행한 수치 모의실험이다.

**내장 함수 12개에서 기존 성능을 유지했다.** 입력 격자를 키웠을 때 평활화가 꺼지던 문제와 일부 고차 보간의 경계 진동이 줄었다. 합성 검증군의 적응형 평활화에서는 총 측정점이 {primary.saved_pct:.2f}% 감소했고 k=10 동시 만족률은 {prev.J10_pct:.2f}%에서 {new.J10_pct:.2f}%로 변했다. 모든 신호에서 1% 정확도를 보장할 수는 없다.

## 1. 비교 기준

- **기본값**은 §low_noise_only§로 격자 조정을 끈다. **단계별**은 논문의 §stagewise§이며 **적응형 평활화**는 §continuous_noise§다. 뒤의 두 설정에서는 격자 조정을 켰다. 세 설정 모두 기존 측정 예산과 §SIGNAL_MODE="legacy"§, QR 평활화를 사용했다. 각 설정 안에서 변경 전후를 비교한다.
- **총 측정점**은 신규 측정점과 검증점을 모두 합한 횟수다. 복소수는 한 점에서 진폭과 위상을 함께 측정한다. 회피율 Aₖ = 100 × (1 − M / Nₖ)에서 M은 측정점 수, Nₖ는 오버샘플링 계수 k를 사용한 균일 격자의 점 수다.
- **오차ₖ**는 출력 격자의 NRMSE로 100 × ‖복원장 − 기준장‖₂ / ‖기준장‖₂이다. 복소수는 복소장 전체를 비교한다. 회피율과 오차는 별도 표시가 없으면 스캔별 백분율의 중앙값이다. 음의 회피율은 같은 출력 격자를 전부 측정하는 경우보다 측정점 수가 많았음을 뜻한다. **동시ₖ**는 Aₖ ≥ 50%와 오차ₖ ≤ 1%를 같은 스캔에서 만족한 경우다.
- **수렴 선언**은 §stable§, §confirmed§ 또는 §noise confirmed§ 종료다. 이 중 두 격자에서 모두 정확도를 충족하면 **정상 수렴**, 한 격자라도 1%를 초과하면 **수렴 오판**이다. 오판율의 분모는 전체 스캔 수와 수렴 선언 건수를 각각 표시한다. 미수렴도 측정점·회피율·오차·동시 만족률 집계에 포함한다.
- 별도 잡음을 넣지 않은 내장 함수 실험은 최종 추정 주파수로 정한 격자를 사용했다. 잡음 실험과 합성 검증군은 평가 격자 변경 효과를 피하기 위해 잡음을 넣기 전 신호에서 정한 동일한 평가 격자를 사용했다. 합성 검증군에서는 관측 요청에만 응답하고 각 스캔이 끝난 뒤 정답과 비교했다.

## 2. 내장 함수 12개

함수 12개 × 실수·복소수 × Multi-KNN·Multi-RBF로 설정별 48쌍, 총 144쌍을 실행했다. Case 1의 고정된 잡음은 그대로 두고 추가 측정 잡음은 넣지 않았다. 동시 만족은 48개 중 충족 건수다.

{score_table(sq,True)}

144쌍에서 방문 경로·측정점 수·종료 단계와 사유가 일치했다. 모든 조합에서 두 격자의 NRMSE가 1% 이하였다. 최대 NRMSE₁₀은 기본값에서 {native.NRMSE10_max:.4f}%, 적응형 평활화 설정에서 {pick(sq,"continuous_noise","new").NRMSE10_max:.4f}%였다. 기본값에서 44회, 나머지 두 설정에서 각각 48회 수렴을 선언했다. 오판은 없었다. 측정점 수의 설정 간 차이는 변경 전부터 존재했다. 기본값의 네 미수렴 실행은 복소수 Case 1과 Case 2에서 두 회귀 모델 모두 단계 한도에 도달한 경우다. 변경 전후 NRMSE 차이는 0.00000001%p 미만이었다.

[조합별 비교](square/paired.csv) · [단계별 기록](square/stages.csv) · [함수별 집계](square/by_case.csv) · [데이터와 모델별 집계](square/by_type.csv)

## 3. 합성 함수 300개

저주파·혼합·고주파 배경은 각각 100개다. 결함의 수, 위치, 크기를 달리한 기존 H 검증군을 사용했다. 각 함수에 실수·복소수, 두 모델, 추가 잡음 없음 및 50·40·30 dB를 조합했다. 각 설정에서 300 × 2 × 2 × 4 = 4,800쌍으로 세 설정의 합계는 14,400쌍이다. 입력은 563 × 563이고 방문 순서는 동심원이다. 설정과 버전이 달라도 같은 입력에는 동일한 잡음 시드를 사용했다. 동시 만족은 %다.

{score_table(h)}

{stop_table(h)}

기본값의 측정점 절감률은 {changes.loc['low_noise_only','saved_pct']:.2f}%, 단계별 설정에서는 {changes.loc['stagewise','saved_pct']:.2f}%, 적응형 평활화에서는 {primary.saved_pct:.2f}%였다. 적응형 평활화에서 기존보다 적게 측정한 경우는 {primary.fewer:,.0f}회, 더 많이 측정한 경우는 {primary.more:,.0f}회다. k=10 기준을 새로 만족한 경우가 {primary.J10_new_only:,.0f}회, 반대 방향이 {primary.J10_old_only:,.0f}회였다. k=5에서는 각각 {primary.J5_new_only:,.0f}회와 {primary.J5_old_only:,.0f}회였다. 수렴을 선언한 경우 중 오판율은 {prev.false_among_confirmed_pct:.2f}%에서 {new.false_among_confirmed_pct:.2f}%로 변했다.

수정 후 기본값에서는 수렴 선언 {ordinary.confirmed:,}건 중 오판이 {ordinary.false_stop:,}건이고, 단계별 설정은 {other.confirmed:,}건 중 {other.false_stop:,}건이다. 수렴 오판율은 수렴을 선언한 횟수와 함께 해석해야 한다.

**수렴 선언까지 필요한 경우**도 따로 확인했다. 적응형 평활화에서 총 4,800회 중 수렴을 선언하고 동시 만족한 실행은 k=5에서 {prev.J5_confirmed:,} → {new.J5_confirmed:,}회, k=10에서 {prev.J10_confirmed:,} → {new.J10_confirmed:,}회였다. 이 기준에서는 k=5 성과가 낮아졌다. 기존 오판 {primary.false_old_only:.0f}건이 사라졌지만 새로 {primary.false_new_only:.0f}건의 오판이 발생했다.

[14,400쌍 비교](synthetic/paired.csv) · [28,800회 개별 기록](synthetic/runs.csv) · [수렴 오판 사례](synthetic/false_stops.csv) · [모델·자료형](synthetic/by_type.csv) · [주파수 대역](synthetic/by_band.csv) · [추정 주파수로 평가한 결과](synthetic/estimated_bandwidth.csv)

### 잡음 수준별 적응형 평활화

왼쪽은 기존, 오른쪽은 수정 후의 값이다. 잡음 수준마다 1,200쌍이다.

{snr_table(snr)}

![잡음 조건별 동시 만족률과 복원 오차](synthetic_noise.png)

**40 dB와 50 dB에서는 개선 폭이 달랐다.** 40 dB에서는 k=10 기준을 만족한 실행이 389회에서 501회로 늘었지만, 수렴 오판도 2건에서 11건으로 늘었다. 50 dB에서는 k=10의 동시 만족률이 높아진 반면 NRMSE₁₀ 중앙값이 0.629%에서 0.728%로 증가했고 k=5 동시 만족률은 65.75%에서 63.25%로 낮아졌다.

**30 dB에서 정확도에 한계가 있었다.** 적응형 평활화의 동시 만족 건수는 1,200회 중 k=5에서 {loud0.J5} → {loud1.J5}회, k=10에서 {loud0.J10} → {loud1.J10}회였다. 수정본은 이 조건에서 수렴을 {loud1.confirmed}회 선언했다. 수렴 선언이 없으면 선언 중 오판율은 정의되지 않는다. 내장 전기장 함수에서 얻은 97.14%를 이 검증군에 적용할 수 없다.

같은 합성 함수들을 문제 진단과 회귀 시험에 모두 사용했다. 이번 결과는 새 독립 검증군에서 추정한 일반화 성능으로 해석할 수 없다.

### 자료형과 회귀 모델별 적응형 평활화

각 행은 같은 조건에서 1,200쌍의 전후 결과를 비교한다. 오판은 수렴을 선언한 실행 중 두 격자 중 적어도 하나에서 NRMSE가 1%를 초과한 횟수다.

{group_table(get('synthetic/by_type'))}

[잡음별 통계](synthetic/by_snr.csv) · [자료형·모델·잡음별](synthetic/by_condition.csv) · [주파수 대역·잡음별](synthetic/by_band_snr.csv) · [300개 개별 함수](synthetic/by_case.csv)

## 4. 평활화 격자의 밀도

적응형 평활화는 중앙 단면이 기본 평활화 격자보다 조밀한 경우, 해당 단면의 푸리에 적합 잔차에서 국소적인 이상점과 주기 성분을 검사한다. 백색 가우시안 잡음 가정에서 축별 명목 1% 수준을 여러 위치와 주파수에 나누어 적용했다. 이때 1%는 신호 구조를 검사할 때의 유의수준이고 복원 오차의 합격 기준과 용도가 다르다. 추가 구조가 보이지 않으면 원래 격자를 사용한다. 구조가 확인되면 해당 축만 41점으로 늘려 12차 푸리에 성분까지 적합 가능한지 검사한다. 여전히 세부 구조가 남거나 예산이 부족하면 평활화를 택하지 않는다.

새로 허용된 격자에서 2차원 적합 잔차나 독립 검증점의 잔차가 일부 위치에 집중되면 수렴을 선언하지 않는다. 잡음 보정 오차가 허용치 근처이면 기존의 추가 검사 절차를 거친다. 최종 오차가 여전히 한 표준오차 안에 있거나 잡음 전력의 추정 불확실성을 합산한 오차가 허용치를 넘으면 수렴 확인을 보류한다. 이때 추가하는 상대 오차의 제곱은 σ² × (F₀.₉₉ − 1) / P로 계산한다. P는 잡음을 뺀 검증 신호의 평균 전력이다. F 분포의 두 자유도는 검증점 수와 적합 잔차 자유도이며 복소수에서는 각각 두 배다. 독립 백색잡음을 가정한 판정 보조값으로 실제 영상의 정확도에 대한 신뢰수준을 뜻하지 않는다.

합성 검증군에서 새 밀도 검사를 거쳐 평활화한 {len(constraints):,}회 중 {len(small):,}회는 한 축 이상을 41점으로 늘렸다. 2차원 적합 잔차와 검증 잔차의 이상점, 잡음 전력의 변동을 반영한 보조 오차, 판정 결과는 별도로 저장했다. 이 중 {int(constraints.confirmed.sum()):,}회에 수렴을 선언했고 오판은 {int(constraints.false_stop.sum()):,}회였다.

같은 {len(constraints):,}개 조건에서 평균 측정점은 {subset0.M_mean:,.1f}개에서 {subset1.M_mean:,.1f}개로, k=10 동시 만족률은 {subset0.J10_pct:.2f}%에서 {subset1.J10_pct:.2f}%로 바뀌었다. 나머지 {len(constraints)-int(subset1.confirmed):,}회는 독립 검증을 통과하지 못해 §noise check failed§로 종료했다. 따라서 측정점 감소분에는 수렴 확인 없이 끝난 실행도 포함된다. 이 집단은 새 코드에서 평활화가 적용된 실행만 골랐으므로 전체 성능은 위의 4,800쌍을 기준으로 평가한다.

복소수 Case 6·9·12의 Multi-RBF에서 40 dB로 각 5회 실행했다. 입력 격자 크기당 15쌍이다. 표의 동시 만족과 수렴은 횟수다.

{density_table(den)}

![입력 격자 밀도에 따른 성능 변화](grid_density.png)

기본 크기는 각 함수에서 정한 입력 크기다. 입력 격자 한 변이 320점이면 단면은 33점, 321점이면 35점, 563점이면 59점이다. 크기 간에는 잡음 배열과 관측 위치가 달라지므로 같은 크기 안에서 전후를 비교한다.

[격자별 비교](density/paired.csv) · [실제 평활화 크기](density/runs.csv) · [합성 함수에서 적용된 밀도 검사](synthetic/density_checks.csv) · [변경이 작동한 실행의 전후 집계](synthetic/affected.csv) · [잡음별 전후 집계](synthetic/affected_by_snr.csv)

## 5. 고차 스플라인의 경계 안정성

모든 행·열 복원에서 7·9·13·17차 후보를 차수 선택용 검증 오차 순으로 검사한다. 절점과 그 중간, 바깥 두 구간 안쪽 및 네 모서리에서 평가한다. 최대 절댓값이 실측 행·열의 최대 절댓값의 두 배를 넘으면 제외한다. 같은 표현의 3차 스플라인과 비교한 바깥쪽 편차가 실측 최대치의 10%와 내부 최대 편차의 네 배를 모두 넘을 때도 제외한다. 이는 경계 진동을 막기 위한 경험적 기준이다. 고주파 모드의 전체 입력 격자 검사도 유지했다. 차수 검사에는 추가 측정점이나 종료 판정용 독립점의 정답을 사용하지 않는다.

합성 검증군의 기본값에서 {guard.spline_guard:,}회, 단계별 설정에서 {other.spline_guard:,}회, 적응형 평활화에서 {new.spline_guard:,}회에 걸쳐 고차 후보를 한 번 이상 제외했다. 기본값의 최대 NRMSE₁₀은 {guard0.NRMSE10_max:,.3f}%에서 {guard.NRMSE10_max:,.3f}%로 달라졌다. [후보를 제외한 실행의 전후 비교](synthetic/spline_checks.csv)

Multi-KNN의 경계 진동 사례를 버전별로 3회씩 재현했다. 차수가 바뀌면 이후 측정 경로도 달라질 수 있다. 표는 실제 재실행 결과이고, 같은 마지막 측정 행렬에 차수만 달리 적용한 결과는 별도 CSV에 수록했다.

{edge_table(ex)}

![고차 보간 경계 오차 비교](edge_maps.png)

위쪽은 기존 방식, 아래쪽은 수정본이다. 모든 지도의 색은 각 출력 위치의 절대 오차를 정답장 전체의 RMS로 나눈 백분율이다. 화면 왼쪽 아래는 측정 영역의 원점이며, 색상은 0.001%와 1,000,000% 사이의 로그 척도로 표시했다. 각 지도 아래 수치는 격자 전체의 NRMSE다. 세 사례 모두 변경 전후의 측정점 수가 같았다.

실수 H049는 진동이 크게 줄어도 오차가 1%를 넘는다. 중단 사유가 단계 한도인 실행을 수렴 성공으로 집계하지 않았다. 고차 보간 차단은 측정점 사이의 모든 이상치 또는 아직 측정하지 않은 좁은 결함에 대한 보장을 제공하지 않는다.

[위치별 최대 오차와 NRMSE](synthetic/edge_maps.csv) · [경계 사례와 차수별 재계산](synthetic/edge_examples.csv) · [전체 설정별 통계](synthetic/summary.csv)

## 6. 추가 검증

- 복소수 Case 6~12의 기본 입력 크기에 30~50 dB 잡음을 5 dB 간격으로 추가했다. Multi-KNN과 Multi-RBF에 각 525쌍씩 적응형 평활화를 적용했다. 두 모델 모두 변경 전후 k=5에서 360/525회, k=10에서 510/525회(97.14%)의 동시 만족률을 유지했다. 원래의 밀도 조건도 만족한 이 실험에서는 Multi-KNN이 4회, Multi-RBF가 0회 오판했다.
- 16:9와 4:6 직사각형도 별도로 실행했다. 기본값으로 두 오차 기준을 만족한 조합은 16:9에서 {pick(rect[rect.window=='16x9'],'low_noise_only','new').accurate}/48, 4:6에서는 {pick(rect[rect.window=='4x6'],'low_noise_only','new').accurate}/48이었다. 4:6의 미달 4건은 기존과 동일했고, 이 비율에서 수렴 오판은 기본값 0건, 단계별 4건, 적응형 평활화 2건으로 바뀌지 않았다.
- 수정본은 정답을 제공한 경우와 숨긴 경우의 144쌍에서 방문 경로와 종료 판정이 일치했다. 정답 유무에 따른 두 출력장의 상대 차이는 최대 {corr[['map_gap5_pct','map_gap10_pct']].max().max():.2e}%였고 1% 기준의 통과 여부가 달라진 경우는 없었다. 노트북과 Python 스크립트는 방문 순서를 동심원으로 맞춘 144개 조합에서 경로, 측정점 수, 종료 사유 및 회피율이 같았다. 스크립트의 기본 방문 순서는 원래 순서이고 노트북은 동심원이다.
- 기존 테스트 {int(suites.passed.sum())-8}개와 새 안정성 검사 8개를 통과했다. 각 계산 프로세스의 수치 연산 라이브러리를 1스레드로 제한했다. 실행 시간과 실제 장비 이동 시간은 이번 평가에서 비교하지 않았다.

[전기장 잡음별 통계](noise/by_snr.csv) · [직사각형별 통계](rectangles/by_shape.csv) · [정답 유무](tests/reference_access.csv) · [노트북 실행](tests/notebook.csv) · [테스트 기록](tests/summary.csv) · [계산 환경](tests/environment.csv)

## 7. 함수에 따른 결과 변화

같은 함수에서 파생한 16개 조건을 함께 묶고 주파수 대역별로 함수 100개를 복원 추출했다. 5,000회 재표본에서 얻은 변화량 분포의 가운데 95%를 제시한다. 측정점 절감률은 양수일 때 측정점이 줄었음을 뜻한다. 그 밖의 변화량은 수정 후에서 기존 수치를 뺀 퍼센트포인트다. 이 범위는 현재 함수 구성에 대한 민감도를 나타낸다. 적응형 평활화의 측정점 절감률과 k=10의 동시 만족률 변화는 이 범위 전체에서 양수였다. k=5 동시 만족률과 수렴 선언 중 오판율 변화는 범위에 0을 포함하므로 개선을 단정하기 어렵다.

{ci_table(get('synthetic/paired_resampling'))}

[재표본 집계](synthetic/paired_resampling.csv) · [재실행 스크립트](reproduce/run.sh)

저장소 루트에서 §sh results_grid_spline_stability/reproduce/run.sh§를 실행하면 기존 결과를 덮어쓰지 않고 별도 임시 폴더에 계산 결과를 생성한다. 비교 원본은 Git 커밋 §31ad56b§에서 읽는다. 기본 재실행은 저장소에 있는 입력 파일의 해시를 확인한 뒤 82개 테스트를 수행한다. 기존 로컬 시험 31개를 포함한 113개 전체를 재실행하려면 §local-tests.sha256§에 기재된 추가 파일을 갖춘 작업 폴더에서 §--with-local-tests§를 지정한다. 합성군 CSV에서 §A5§, §A10§, §E5§, §E10§은 공통 평가 격자에 대한 백분율이다. §_estimated§가 붙은 열은 스캔에서 추정한 주파수로 정한 격자 결과다.
"""
    return txt.replace('§',chr(96))

def render():
    text=compare_main()
    (root/'README.md').write_text(text,encoding='utf-8')
    body=markdown.markdown(text,extensions=['tables','fenced_code'])
    soup=BeautifulSoup(body,'html.parser')
    for t in soup.select('table'):
        t.wrap(soup.new_tag('div',attrs={'class':'scroll'}))
    for image in soup.select('img'):
        b=(root/image['src']).read_bytes()
        image['src']='data:image/png;base64,'+base64.b64encode(b).decode('ascii')
    assert len(soup.select('img'))==3
    style="""
    :root {color-scheme:light;--text:#182f44;--ink:#3d5365;--link:#026c63;--pale:#f0f6f6;--line:#cfdee0;--bg:#fff}
    @media (prefers-color-scheme: dark){:root{color-scheme:dark;--text:#e3eef9;--ink:#bfd2e4;--link:#77decc;--bg:#111c24;--line:#304353;--pale:#1a2d38}}
    body{background:var(--bg);color:var(--ink);font:16px/1.78 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;margin:0}
    main{max-width:1120px;margin:0 auto;padding:2.6em clamp(12px,4vw,60px) 4em;overflow-wrap:anywhere} h1,h2,h3,strong{color:var(--text);line-height:1.45}
    h1{font-size:clamp(1.55em,3vw,2.1em);letter-spacing:-.035em;margin:.55em 0}
    h2{border-top:1px solid var(--line);padding-top:1.3em;margin-top:2.1em;font-size:1.44em}
    h3{font-size:1.13em;margin-top:1.9em}
    p,ul{margin:.9em 0}ul{padding-left:1.45em}li{margin:.48em 0}
    .scroll{overflow-x:auto;margin:1em 0}
    table{border-collapse:collapse;width:100%;font-size:.9em;font-variant-numeric:tabular-nums;white-space:nowrap}
    th,td{padding:.65em .65em;border-bottom:1px solid var(--line);text-align:right}
    tr:nth-child(even),code,th{background:var(--pale)}
    th:first-child,td:first-child{text-align:left}
    td:first-child{font-weight:600}th{color:var(--text)}a{color:var(--link);text-underline-offset:.18em}code{padding:.12em .32em;border-radius:4px;font-size:.92em}
    img{width:100%;height:auto;display:block;margin:1.6em auto}
    .id{font-size:.79em;letter-spacing:.12em;font-weight:650;color:var(--link)}
    """
    html='<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Joint Scan 평활화 격자와 스플라인 검증</title><style>'+style+'</style></head><body><main><div class="id">JOINT SCAN &nbsp; / &nbsp; 31ad56b &nbsp; → &nbsp; UPDATED</div>'+str(soup)+'</main></body></html>'
    (root/'report.html').write_text(html,encoding='utf-8')
    print('tables',len(soup.select('table')),'links',len(soup.select('a[href]')))
if __name__=='__main__':render()
