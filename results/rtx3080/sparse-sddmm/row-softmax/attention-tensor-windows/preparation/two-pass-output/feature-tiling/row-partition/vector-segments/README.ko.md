# CSR CTA 구간 계획 생성 벡터화

[English 및 재현 방법](README.md)

공통 `make_segment_plan`은 CSR 행별 구간 수를 NumPy로 펼쳐 행과 첫 간선을 담은 int32 배열을 만든다. SDDMM과 SpMM이 사용하는 순서와 짧은 행 표시는 유지했다. 빈 행, 비연속·음수 뷰, 구간 경계, 큰 정수를 포함한 1,804개 CPU 계획이 기존 구현과 정확히 일치했다. GPU의 SDDMM과 SpMM 경계 조건 및 결정적 대체 경로 검사도 통과했다.

간선 16개 단위로 모든 행을 나누는 CPU 계획은 같은 프로세스에서 기존 Python 루프 대비 wiki-Vote **4.83→0.17ms**, ca-AstroPh **55.62→1.14ms**, cage12 **95.53→1.82ms**였다. 6행짜리 입력에서는 옵션에 따라 약 22–28µs 느렸다.

RTX 3080에서 [구간 분할 Attention 실험](../README.ko.md)을 다시 실행했다. 준비 비용에는 전체 목록 생성·필터링·GPU 업로드를 포함했다. 추정 회수 횟수는 각 시드에서 준비 시간과 짝을 맞춘 Graph 실행 시간 차이로 구한 뒤 중앙값을 냈다.

| 입력 | 준비 및 전송 비용 | Graph 지연 감소율 | 준비 비용 회수 추정 |
|---|---:|---:|---:|
| wiki-Vote | 1.16ms | 6.84% | 82회 |
| ca-AstroPh | 6.48ms | 8.60% | 84회 |

회수 횟수는 준비 시간과 Graph 지연을 조합한 추정값이다. Attention의 기본 실행 경로는 바뀌지 않았다. Nsight에서 wiki-Vote의 QK 커널 중앙값은 135.37µs였다. GPU 작업은 공유 잠금 아래 실행했고 Windows 지표는 연속 수집하지 않았다.

[CPU 실측](cpu-timing.csv) · [GPU 실측](summary.csv) · [검증](gpu-check.log) · [Nsight](nsys-kernels.csv)
