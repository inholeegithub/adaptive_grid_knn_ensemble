# 7단계 적응형 KNN 측정

## 노트북에서 시작하기

Python 3.10 이상을 사용합니다. NumPy, SciPy, Matplotlib이 설치된 Jupyter에서 `adaptive_scan.ipynb` 한 파일만 열어도 실행됩니다. 필요한 경우 노트북의 새 셀에서 `%pip install numpy scipy matplotlib`를 실행하고 커널을 다시 시작하세요.

첫 코드 셀을 변경한 뒤 **모두 실행**을 선택하세요. 저장된 그림은 기본 설정으로 실행한 예입니다.

| 설정 | 의미 |
|---|---|
| `SCAN_MODE = 1` | 7단계가 끝난 뒤 미측정 위치의 정답을 추가 계산해 오차를 분석합니다. |
| `SCAN_MODE = 2` | 적응형 알고리즘이 선택한 위치에서만 값을 얻습니다. 전체 정답과 오차 통계는 생성하지 않습니다. |
| `OPTION = 0` | 내장 함수 1~4번을 순서대로 실행합니다. |
| `OPTION = 3` | 단일 다이폴 모델을 실행합니다. |
| `OPTION = [2, 4]` | 평면 배열과 직사각형 개구면 모델을 실행합니다. |
| `OPTION = [1, 2, 3, 4, 5]` | 사용자 함수까지 포함합니다. 5번의 기본값은 예시 함수입니다. |
| `VALUE_TYPE` | `"real"` 또는 `"complex"`를 지정합니다. |
| `SHOW_PLOTS = False` | 그래프 생성을 생략합니다. |
| `PREDICT_K10 = False` | 비교 격자에 대한 추가 예측을 생략하고 비교 통계는 유지합니다. |

1번은 원형 단차, 간섭무늬, 결함, 잡음을 포함한 합성 신호입니다. 미측정 신호를 미리 계산하지 않도록 좌표별 시드와 고정된 진폭 변환을 사용합니다. 원본의 전체 격자 최솟값 및 최댓값 기반 정규화와는 결과가 달라질 수 있습니다. 2~4번의 실수 출력은 전기장 진폭(V/m), 복소수 출력은 복소 전기장입니다. 위치 단위는 m입니다.

5번은 두 번째 코드 셀에서 `CUSTOM_FUNCTION`에 한 점을 읽는 함수 이름을 지정합니다. **실제 장비는 반드시 순수 측정 모드에서만 호출하세요.** 정답 검증 모드에서는 측정 횟수와 검증용 추가 계산 횟수의 합이 전체 격자점 수가 됩니다. 검증에는 같은 위치에서 항상 같은 값을 반환하는 모의 함수를 사용하세요. `OPTION = 0`은 사용자 함수나 장비를 호출하지 않습니다.

## 결과 확인

- `results[n]`은 n번 함수의 결과, `summaries[n]`은 요약입니다. 여러 번호를 선택하면 번호 순서대로 비교표와 그래프를 표시합니다.
- `result`, `summary`, `mask`, `prediction`, `history` 등은 첫 번째로 선택된 함수의 결과입니다.
- `prediction`은 전체 격자에 대한 KNN 회귀 평균입니다. `reconstruction`은 측정한 위치에 측정값을 다시 채운 최종 복원입니다.
- `final_grid["avoidance_ratio"]`는 입력 격자 기준 회피율입니다. `grid_k10["avoidance_ratio"]`는 측정값에서 추정한 주파수로 정한 비교 격자 기준입니다. 비교 기준보다 측정 수가 많으면 음수가 될 수 있습니다.
- `n_reference_extra`는 오차 검증에만 사용한 추가 계산 수이며, 적응형 측정 수 `n_measured` 및 회피율 산정에서 제외합니다.
- 정답 검증 시 `ensemble_rmse`는 전체 격자, `unmeasured_rmse`는 미측정 위치의 회귀 평균 오차입니다. `summaries[n]["stage_rmse"]`는 각 단계 복원 맵의 RMSE입니다. 진폭이 0이면 위상 통계에서 제외하고 위상차를 주기 경계에 맞춥니다.

## Python 모듈 사용

압축을 풀고 네 개의 Python 파일을 같은 폴더에 둡니다. 노트북과 같은 임계값을 쓰려면 `var_threshold=4.5e-3`을 지정하세요. Python 모듈의 기존 기본 임계값은 `4.5e-4`입니다.

```python
from adaptive_scan import run_selected, scan_summary

results = run_selected(1, [2, 4], "complex", (129, 257), var_threshold=4.5e-3)
print(scan_summary(results[2]))
pure = run_selected(2, 5, "real", (129, 257), custom_function=lambda x, y: x + 2*y)
print(pure[5]["n_measured"])
```

명령행에서 내장 함수를 실행할 수도 있습니다. 직접 입력한 번호별로 결과 폴더가 분리됩니다. CSV 재분석과 세션 저장·재개가 필요한 경우 기존 `measurement_driver.py`의 사용 예시를 참고하세요.

```bash
python adaptive_scan.py --scan-mode 1 --option 2 4 --mode complex --shape 129 257 --threshold 0.0045
python adaptive_scan.py --scan-mode 2 --option 0 --mode real --shape 129 257 --threshold 0.0045
python -m unittest -v test_adaptive_scan
```
