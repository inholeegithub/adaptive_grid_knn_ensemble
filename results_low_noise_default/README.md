# 자료형별 저잡음 한정 방식의 기본 실행 검증

`scan_7stage_retrain.py`와 `scan_7stage_retrain.ipynb`의 기본값은 `JOINT_STOPPING = "low_noise_only"`다. Stage 2에서 추정한 잡음 RMS를 초기 측정값의 RMS로 나눈 비율이 실수 0.004, 복소수 0.005 이하이면 `adaptive_spatial`을 적용한다. 초과하거나 추정치가 없으면 `adaptive`를 사용한다. 추정치가 없으면 정상 수렴을 선언할 수 없다. 초기 측정값과 독립 검증점은 모두 측정 비용에 포함된다.

이 선택은 한 번만 수행한다. 실수 0.75%, 복소수 0.30%의 기본 예측 오차 허용치는 유지된다. 실제 SNR과 참조 영상은 규칙 선택에 사용하지 않는다. 기존 방식은 `joint_stopping="baseline"`으로 지정할 수 있다. 전체 래스터 측정에는 이 선택이 적용되지 않는다.

## 검증 범위

| 대상 | 조건 | 확인 내용 |
|---|---|---|
| [Python 기본 실행](script_audit.json) | 600개 장면, 13,200회 | 선정군 6,000건과 독립 검증군 7,200건에서 사전에 선택한 경로와 대조 |
| [노트북 기본 실행](notebook_audit.json) | 같은 두 군에서 24개 장면, 528회 | 설정과 함수 정의를 실제 코드 셀에서 불러와 같은 방식으로 대조 |
| [내장 함수](cases.csv) | 12개 함수 × 실수·복소수 × 두 모델, 48회 | 정답을 사후 평가하고 단계별 측정점 수와 선택 규칙 확인 |

[검증 코드](verify_defaults.py)는 종료 규칙이나 기본 예측 허용치를 함수 인자로 전달하지 않는다. 참조 영상 접근을 막은 상태에서 실제 측정 콜백을 호출한다. 기존 [임계값 실험](../results_low_noise_sweep/README.md)에서 두 방식 각각을 독립적으로 실행해 얻은 좌표·단계 해시, 측정값 해시, 종료 사유, 측정점 수, 각 출력 격자의 회피율·NRMSE·동시 만족 여부와 비교한다. 노트북에서는 선정군과 독립 검증군 각각 장면 1, 17, 51, 72, 73, 101, 146, 177, 201, 244, 278, 300을 사용했다. 검증 결과는 이전 실험의 재현성을 점검하는 데 사용했으며 통계의 표본 수에 다시 더하지 않았다.

Python 13,200건과 노트북 528건 모두 사전에 정한 경로의 좌표·단계 해시, 측정값 해시, 종료 판정, 측정점 수 및 격자별 동시 만족 판정과 일치했다. 두 출력 격자에서 관측한 NRMSE 차이의 최댓값은 3.56 × 10⁻¹⁵%p 미만이었다.

- [Python 개별 결과](script_scans.csv) · [유형별 요약](script_summary.csv)
- [노트북 개별 결과](notebook_scans.csv) · [유형별 요약](notebook_summary.csv)
- [내장 함수 실행 코드](benchmark_cases.py) · [단계별 결과](case_stages.csv)

## 독립 검증군의 기본 네 잡음 조건

무잡음과 50, 40, 30 dB에서 새로운 장면 300개에 두 회귀 모델을 적용했다. 오판율은 정상 수렴으로 판정한 스캔 중 해당 출력 격자의 NRMSE가 1%를 초과한 비율이다. 동시 만족률은 전체 스캔 중 동일한 격자에서 회피율 50% 이상과 NRMSE 1% 이하를 모두 만족한 비율이다.

| 자료형 | 정상 수렴 | 오판 k=5 / k=10 | 평균 측정점 | 평균 A₅ / A₁₀ | 동시 만족 k=5 / k=10 |
|---|---:|---:|---:|---:|---:|
| 실수 | 1,015/2,400 (42.29%) | 0.00% / 0.00% | 4,642.92 | 68.46% / 91.95% | 58.04% / 66.08% |
| 복소수 | 322/2,400 (13.42%) | 1.24% / 1.55% | 5,928.26 | 48.03% / 86.73% | 30.25% / 39.96% |

같은 장면으로 잡음 RMS 0.50% 고정 조건과 0.30~0.70% 구간별 조건도 별도로 검증했다. 두 조건은 각각 1,200건이다. 실수 임계값 0.40%의 우위는 검증군과 평가 기준에 따라 달랐다. 복소수는 구간별 조건의 k=10 오판이 3/29건이었다. [임계값별 비교표](../results_low_noise_sweep/tables.md)에 세부 결과가 있다.

## 내장 함수 48건

별도 잡음을 주입하지 않은 내장 함수에서 두 모델 모두 Case 1은 기존 적응형, 나머지는 개선 적응형을 선택했다. 48건 모두 k=10 출력 격자 NRMSE가 1% 이하였고 측정 회피율이 50% 이상이었다. 이 중 44건은 정상 수렴했다. 복소수 Case 1과 Case 2의 두 모델씩 4건은 7단계 한도에서 종료했다. 이 표본과 위의 무작위 합성 장면은 구성과 난이도가 다르다.

| 자료형 | 모델 | 스캔 수 | 총 측정점 | k=10 최대 NRMSE | k=10 최소 회피율 |
|---|---|---:|---:|---:|---:|
| 실수 | Multi-KNN | 12 | 25,023 | 0.890242% | 62.19% |
| 실수 | Multi-RBF | 12 | 25,024 | 0.889950% | 62.15% |
| 복소수 | Multi-KNN | 12 | 27,626 | 0.913490% | 81.07% |
| 복소수 | Multi-RBF | 12 | 27,628 | 0.913535% | 81.06% |

개별 재실행 CSV의 `E5`, `E10`, `A5`, `A10`은 백분율이다. 내장 함수 CSV에서는 `nrmse_k10`과 `low_noise_threshold`가 무차원 비율이고 `avoidance_pct`는 백분율이다. `cases.csv`의 `stop`은 스캔 자체의 종료 사유이고 `strict_pass`는 정답을 사용한 사후 평가다.

## 재현 방법

저장소 루트에서 Python, NumPy, SciPy, pandas, Matplotlib, IPython, threadpoolctl을 사용할 수 있는 환경으로 실행한다. 병렬 프로세스 수는 장비에 맞게 조절할 수 있다. 각 프로세스의 선형대수 계산은 단일 스레드를 사용한다.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
python3 -B -m unittest test_adaptive_stopping test_budget test_benchmarks test_ranges results_adaptive_by_type.test_defaults results_stage_validation.test_stage_validation
out=$(mktemp -d)
python3 -B results_low_noise_default/verify_defaults.py --out "$out" --workers 14
python3 -B results_low_noise_default/verify_defaults.py --out "$out" --notebook --workers 4
python3 -B results_low_noise_default/benchmark_cases.py --out "$out"
```

### 기존 임계값 실험 재현

이전 실험은 실행 프로그램의 해시를 확인한다. 임계값 연구와 그에 사용한 기존 검증 코드를 다시 실행하려면 아래와 같이 [고정된 버전](https://github.com/inholeegithub/adaptive_grid_knn_ensemble/commit/4c040860bddb8d88ea9bb03f05c827097197ce9a)을 별도 폴더에 열고 각 실험의 재현 절차를 따른다. 현재 폴더의 소스와 결과는 유지된다.

```sh
work=$(mktemp -d)
git worktree add --detach "$work/controller" 4c040860bddb8d88ea9bb03f05c827097197ce9a
cd "$work/controller"
python3 -B results_low_noise_sweep/audit_metrics.py
```
