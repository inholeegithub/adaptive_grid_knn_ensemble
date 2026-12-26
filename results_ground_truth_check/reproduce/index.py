from pathlib import Path
from html import escape
import csv,sys
root=Path(sys.argv[1])
def fetch(filename):
    with (root/filename).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
with_ref=fetch('with_ground_truth/summary.csv')
blind=fetch('without_ground_truth/summary.csv')
pairs=fetch('comparison/independent.csv')
replays=fetch('comparison/replay.csv')
assert len(with_ref)==len(blind)==len(pairs)==len(replays)==48
def fmt(v): return '0' if float(v)==0 else f'{float(v):.5g}'
def key(x): return x['case'],x['field'],x['model']
rows=[]
for a,b,z,r in zip(with_ref,blind,pairs,replays):
    assert key(a)==key(b)==key(z)==key(r)
    n=int(a['case'])
    name=escape(a['case_name'])
    model=a['model'][6:]
    field={'real':'실수','complex':'복소수'}[a['field']]
    same=z['same_accelerated_k10']=='True'
    assert z['same_decisions']=='True'
    cols=[f"<a href='#case{n}'>{n:02d} · {name}</a>",field,model,f"{a['input_nx']} → {a['output_nx']}",f"{int(a['measurements']):,}",a['stages'],fmt(a['f_max']),f"{float(a['A5_pct']):.2f}",f"{float(a['A10_pct']):.2f}",fmt(a['target_nrmse_pct']),fmt(b['last_check_nrmse_pct']),fmt(z['relative_l2_delta_pct_accelerated_k10']), '일치' if r['same_core']=='True' else '확인 필요']
    rows.append(f'<tr data-n="{n}" data-f="{field}" data-m="{model}" data-d="{int(not same)}">'+''.join(f'<td>{v}</td>' for v in cols)+'</tr>')
def section(n):
    s=with_ref[4*(n-1)]
    name=escape(s['case_name'])
    blocks=[]
    for folder,title in [('with_ground_truth','정답 있음'),('without_ground_truth','정답 없음')]:
        ref=f'{folder}/case_{n:02d}/'
        nav=''.join(f'<a href="{ref}{file}">{label}</a>' for file,label in [('maps.png','실수'),('complex_amplitude.png','진폭'),('complex_phase.png','위상'),('complex_components.csv','성분별 RMSE'),('summary.csv','요약'),('stages.csv','단계'),('measurements.csv','측정값')])
        blocks.append(f'<div class="case"><strong>{title}</strong><a href="#components" data-case="{n}" data-mode="{folder}">두 그림 보기</a>{nav}</div>')
    return f'<article id="case{n}"><b>{n:02d}</b> <strong>{name}</strong>'+''.join(blocks)+'</article>'
page="""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Joint Scan | 정답 유무 비교</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#182e42;background:#f3f6f9;font-family:-apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;font-size:15px;line-height:1.65;word-break:keep-all}
main{width:min(1500px,96%);margin:0 auto;padding:28px 8px 48px}h1{font-size:clamp(26px,3vw,37px);margin:6px 0 10px;line-height:1.25}h2{font-size:21px;margin:25px 0 10px}p{margin:6px 0 14px}a{color:#065990;text-decoration-thickness:1px;text-underline-offset:3px}a:hover{color:#a34119}small{color:#136b63;font-size:13px;font-weight:700;letter-spacing:.095em}header{padding:24px 26px 14px;background:#122e44;color:#fff;border-radius:14px}header p{color:#e3edf6}header small{color:#83ddcc}.cards,.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,295px),1fr));gap:12px;margin:12px 0}
.cards div,article,section{padding:14px 18px;background:white;border:1px solid #d6e1e9;border-radius:11px}.cards b{display:block;font-size:28px;line-height:1.4;color:#006c67;font-variant-numeric:tabular-nums}.cards span{color:#385064;font-size:14px}.links,form,.case{display:flex;gap:8px 14px;align-items:center;flex-wrap:wrap}.links{margin:14px 0}.links a{background:#e2edf5;border-radius:6px;padding:5px 12px;text-decoration:none;font-weight:600;font-size:14px}form{margin:12px 0}select,button{background:#fff;color:#18374d;padding:7px 10px;border:1px solid #b7cad6;border-radius:7px;font:inherit}button{cursor:pointer}#count{color:#066c64;font-weight:700}section{padding:0;overflow:auto;max-height:600px}table{width:100%;border-spacing:0;font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 9px;border-bottom:1px solid #e6edf1}th{position:sticky;top:0;background:#e0ebf2;color:#253e53;z-index:1}td:first-child,th:first-child{text-align:left}td:last-child{color:#04645c;font-weight:bold}tr[data-d="1"] td:nth-last-child(2){background:#fff1df;color:#983e08;font-weight:700}tbody tr:hover{background:#f1f9f8}article b{color:#00796b;margin-right:5px}article:target{outline:3px solid #1a9485}.case{font-size:14px;gap:10px;margin-top:8px}.case strong{color:#415d70;font-size:13px}details{margin-top:16px;border-left:4px solid #509388;padding:10px 18px;background:white}summary{cursor:pointer;font-weight:700}.note{font-size:14px;color:#465d72}code{font-size:.9em}
.charts img{display:block;width:100%;height:auto}.charts figure{margin:12px 0 20px;border:1px solid #d6e1e9;background:white;border-radius:12px;overflow:hidden}.charts figcaption{padding:8px 18px;background:#e3edf5;font-weight:700;font-size:15px}.charts{max-width:1260px;margin:0 auto}.case a[data-mode]{font-weight:700}.case{padding-top:8px;border-top:1px solid #edf1f6}.case strong{min-width:70px}#components{scroll-margin-top:8px}
</style></head><body><main>
<header><small>JOINT SCAN &nbsp; / &nbsp; CASES 01–12 &nbsp; / &nbsp; HYBRID</small>
<h1>정답 유무에 따른 스캔 결과</h1>
<p>두 모드는 48개 조건 모두 같은 위치를 같은 순서로 측정하고 같은 단계에서 종료했습니다. 같은 측정값을 다시 공급했을 때 Joint Scan의 입력·출력 재구성 배열도 모두 일치했습니다.</p></header>
<div class="cards">
<div><b>89,407점</b><span>각 모드의 48회 측정점 합계</span></div>
<div><b>0회</b><span>측정 전용 모드의 정답 조회</span></div>
<div><b>43 / 48쌍</b><span>독립 실행에서 출력 배열 완전 일치</span></div>
<div><b>48 / 48쌍</b><span>동일 측정값 재검증에서 출력 배열 완전 일치</span></div>
</div>
<nav class="links"><a href="#components">복소수 진폭·위상 보기</a><a href="with_ground_truth/summary.csv">정답 있음 CSV</a><a href="without_ground_truth/summary.csv">정답 없음 CSV</a><a href="comparison/independent.csv">독립 실행 대조</a><a href="comparison/replay.csv">동일 입력 재검증</a><a href="comparison/baseline_counts.csv">원고와 측정점 대조</a><a href="comparison/counts_10_11/README.md">13점 차이 분석</a><a href="README.md">검증 방법</a><a href="#files">케이스별 자료 ↓</a></nav>
<h2>실수·복소수 및 모델별 결과</h2>
<p class="note">격자 열에는 입력 격자와 출력 격자의 한 축에 놓인 점의 수를 순서대로 표시했습니다. 두 모드에 공통인 측정점 수, 종료 단계, 추정 주파수, 절감률은 한 번씩 표시했습니다. 주파수는 Case 1–5에서 단위 길이당 주기 수, Case 6–12에서 cycles/m입니다. 절감률과 오차는 모두 %입니다.</p>
<form id="filters"><select id="c" aria-label="케이스"><option value="">전체 케이스</option>__OPTIONS__</select>
<select id="f" aria-label="자료형"><option value="">전체 자료형</option><option>실수</option><option>복소수</option></select><select id="m" aria-label="모델"><option value="">전체 모델</option><option value="KNN">Multi-KNN</option><option value="RBF">Multi-RBF</option></select>
<label><input id="diff" type="checkbox"> 독립 출력 차이만</label><button type="reset">초기화</button><span id="count">48개 조건</span></form>
<section><table><thead><tr><th>Case · 자료로 이동</th><th>유형</th><th>모델</th><th>격자<br>입력 → 출력</th><th>측정점</th><th>단계</th><th>f<sub>max</sub></th><th>A<sub>5</sub></th><th>A<sub>10</sub></th><th>정답 있음<br>출력 NRMSE</th><th>정답 없음<br>마지막 예측 NRMSE</th><th>독립 출력<br>상대 L₂ 차이</th><th>동일 입력<br>재검증</th></tr></thead><tbody>__ROWS__</tbody></table></section>
<p class="note">출력 NRMSE는 정답 대비 전체 출력 격자 오차입니다. 마지막 예측 NRMSE는 새 검증점의 측정값으로 계산하므로 두 수치는 평가 대상이 다릅니다. 주황색은 독립 실행의 출력 배열이 달랐던 경우입니다. 재검증은 측정 위치와 순서, 주파수, 종료, Joint Scan 재구성을 대조했습니다.</p>
<details open><summary>해석과 검증 범위</summary>
<p>입력 격자는 과거 대역폭으로 정한 K20_SIDES를 공통으로 사용했습니다. 실험은 내장 시뮬레이터로 수행했습니다. 검증 모드의 최대 출력 NRMSE는 0.91259%이고 전체 48회가 코드의 검증 기준을 통과했습니다. 전체 균일 스캔 대비 측정점 절감률은 k=5에서 93.54%, k=10에서 98.38%입니다.</p>
<p>독립 실행의 모의 관측값은 최대 4.44 × 10⁻¹⁶만큼 달랐습니다. <a href="comparison/case_04_sensitivity.json">실수 Case 4 · Multi-RBF</a>에서 수치 차이가 가장 크게 증폭됐으며 두 출력의 상대 L₂ 차이는 0.000259%였습니다. 같은 관측값으로 재검증하면 이 차이가 사라졌습니다. 부가적인 KNN 회귀 출력은 복소수 4건에서 최대 1.57 × 10⁻¹⁶ 차이가 남았습니다.</p>
<p>현재 개선 Hybrid와 원고의 총 측정점 차이는 복소수 Case 10의 Multi-KNN 1점과 Case 11의 두 모델 각 6점입니다. Linux Haswell 환경에서 원고의 네 측정 수가 재현됐습니다. Case 10에서는 같은 거리에 있는 이웃의 선택이 달라졌고, Case 11에서는 피벗 QR로 선택한 열이 달라져 기존 측정점을 재사용한 수가 바뀌었습니다. <a href="comparison/counts_10_11/runs.csv">단계별 수치 비교</a></p></details>
<div class="charts">
<h2 id="components">복소수장 비교</h2>
<form id="figFilters">
<label>케이스 <select id="fcase">__OPTIONS__</select></label>
<label>계산 조건 <select id="fmode"><option value="with_ground_truth">정답 있음</option><option value="without_ground_truth">정답 없음</option></select></label>
<a id="componentCSV" href="with_ground_truth/case_01/complex_components.csv">선택한 케이스의 성분별 RMSE</a>
</form>
<p class="note" id="componentNote">정답 있음 모드는 출력 격자 전체에서 정답과 재구성 결과를 대조했습니다.</p>
<p class="note">첫째 줄은 Multi-KNN, 둘째 줄은 Multi-RBF입니다. 위상 오차는 두 진폭이 모두 0보다 큰 지점에서 두 위상의 차이를 −π에서 π 사이로 환산해 계산했습니다. 그림을 누르면 원본 크기로 볼 수 있습니다.</p>
<figure><figcaption>진폭 · Amplitude</figcaption><a id="aLink" href="with_ground_truth/case_01/complex_amplitude.png"><img id="amp" src="with_ground_truth/case_01/complex_amplitude.png" alt="Case 1 진폭 비교" width="2040" height="1210" loading="lazy"></a></figure>
<figure><figcaption>위상 · Phase (rad)</figcaption><a id="pLink" href="with_ground_truth/case_01/complex_phase.png"><img id="phase" src="with_ground_truth/case_01/complex_phase.png" alt="Case 1 위상 비교" width="2040" height="1210" loading="lazy"></a></figure>
<nav class="links"><a href="with_ground_truth/complex_components.csv">정답 있음 · 성분별 RMSE 전체</a><a href="without_ground_truth/complex_components.csv">정답 없음 · 검증점 RMSE 전체</a><a href="#files">개별 자료</a></nav>
</div>
<h2 id="files">케이스별 자료</h2>
<p class="note">각 폴더에는 네 조건의 원본 배열 NPZ와 검증 기록 JSON도 있습니다. 각 모드에서 실수, 복소수 진폭, 복소수 위상 그림을 각각 선택할 수 있습니다.</p>
<div class="grid">__CASES__</div>
<script>
const el=id=>document.getElementById(id);
function filterRows(){
 let n=0;
 for(const tr of document.querySelectorAll('tbody tr')){
 const a=tr.dataset;
 tr.hidden=!!((el('c').value&&el('c').value!==a.n)||(el('m').value&&el('m').value!==a.m)||(el('f').value&&el('f').value!==a.f)||(el('diff').checked&&a.d!=='1'));
 if(!tr.hidden)n++;
 }
 el('count').textContent=n+'개 조건';
}
el('filters').addEventListener('change',filterRows);
el('filters').addEventListener('reset',()=>setTimeout(filterRows,0));
filterRows();
function showComponents(){
  const c=el('fcase').value, m=el('fmode').value;
  const b=m+'/case_'+c.padStart(2,'0')+'/';
  el('componentCSV').href=b+'complex_components.csv';
  const kn=m==='with_ground_truth';
  el('componentNote').textContent=kn?'정답 있음 모드는 k = 10 출력 격자 전체에서 정답과 재구성 결과를 대조했습니다.':'정답 없음 모드는 실제로 읽은 지점의 관측값과 재구성장을 보여줍니다. 오른쪽 그래프는 마지막 단계의 새 검증점에서 구한 절대 오차입니다. 점선은 검증점 RMSE입니다.';
  for(const [i,j,file,title] of [['amp','aLink','amplitude','진폭'],['phase','pLink','phase','위상']]){
    const url=b+'complex_'+file+'.png';
    el(j).href=url;
    el(i).src=url;
    el(i).alt='Case '+c+' '+(kn?'정답 있음':'정답 없음')+' '+title+' 비교';
  }
}
el('figFilters').addEventListener('change',showComponents);
el('c').addEventListener('change',()=>{if(el('c').value){el('fcase').value=el('c').value;showComponents();}});
for(const a of document.querySelectorAll('a[data-mode]')){
  a.addEventListener('click',()=>{el('fmode').value=a.dataset.mode;el('fcase').value=a.dataset.case;showComponents();});
}
showComponents();
</script></main></body></html>"""
page=page.replace('__OPTIONS__',''.join(f'<option value="{n}">Case {n:02d}</option>' for n in range(1,13))).replace('__ROWS__','\n'.join(rows)).replace('__CASES__','\n'.join(map(section,range(1,13))))
(root/'index.html').write_text(page,encoding='utf-8')
