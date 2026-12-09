# 혼합 CSR Attention의 선택형 워프 자동 선택

[English 및 재현 명령](README.md)

`sampled_csr_attention_hybrid(..., remainder_warps="auto")`는 실제 실행 경로가 SM86의 혼합 온라인 그리드이며 창과 짧은 행의 유효 QK 타일이 둘 다 32일 때 4워프를 선택한다. 혼합 whole-row, 분리 실행, CSR 전용에서는 2워프를 사용한다. 기존 기본값은 2이며 명시적으로 2 또는 4를 지정할 수 있다.

CPU 디스패치 검사로 SM86, 모의 SM89, 다른 QK 타일, whole-row·분리·CSR 전용 경로, 명시적 워프 지정을 확인했다. RTX 3080에서 표본 행 FP64 기준 비교, 같은 워프 수에서 CTA 배치 간 비트 일치, 입력 변경 후 CUDA Graph 재실행을 검증했다.

| 행렬과 실행 경로 | 기준 배치 지연 감소 | 교차 배치 지연 감소 |
|---|---:|---:|
| bcsstk17, 혼합 온라인 | 57.36% | 57.39% |
| wiki-Vote, 혼합 온라인 | 44.08% | 50.84% |
| p2p-Gnutella31, CSR 전용 온라인 | −0.03% | 0.32% |

표는 compact BF16 Q/K, QK 폭 33, 값 폭 67에서 명시적 2워프 대비 자동 옵션의 CUDA Graph 지연 감소율이다. 두 별도 프로세스에서 명시적 2·4와 자동 옵션을 같은 타이밍 라운드 안에서 측정했다. CSR 전용 경로에서는 CTA 교차 배치가 적용되지 않는다.

Nsight에서 bcsstk17의 자동 워프 옵션은 whole-row 실행에서 CTA당 64스레드, 온라인 실행에서 128스레드를 사용했다. 두 캡처는 디스패치 확인용이며 스케줄이 다르다. 표의 성능 비교에서는 스케줄을 고정했다. Python의 eager 선택 비용과 다른 실물 GPU의 성능은 측정하지 않았다.

사용자가 GPU 단독 사용을 확인한 뒤 공유 잠금으로 전체 실행을 보호했다. 실행 중 Windows 지표는 연속 수집하지 않았다.

[비교 집계](auto-effect.csv) · [Nsight](nsys-launch.csv) · [디스패치 검사](dispatch-check.log)
