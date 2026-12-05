# RTX 4090 IEEE Linear·SDDMM·SpMM 후속 검증

[English 및 전체 결과](README.md) · [재현 명령](reproduce.md)

`main`의 `ad1323d` 커널을 RTX 4090에서 검증했습니다. 아래 지연은 CUDA Graph 중앙값입니다. 측정 중 GPU는 다른 프로세스와 공유했습니다.

- **IEEE Linear**는 BF16 M=1, N=4096, K=4096에서 packed weight로 **140.06 → 33.06 µs**로 줄었고 출력은 비트 단위로 일치했습니다. 단일 행 스케줄을 강제하면 대표 조건은 **14.84 µs**였지만, 전체 162건 중 12건에서만 tiled 경로보다 빨랐습니다. [IEEE Linear 결과](README.md#packed-ieee-linear)
- **CUTLASS SIMT**는 최신 `main`의 매칭 하네스로 104개 조건을 재현했습니다. BF16 M=32, N=K=4096에서 기본 Triton은 **63.42 µs**, CUTLASS는 **41.37 µs**, Triton의 128열 타일을 강제한 경로는 **37.63 µs**였습니다. [CUTLASS 비교](README.md#matched-cutlass-simt)
- **SDDMM**에서 bcsstk17의 per-segment 저장 방식은 출력 위치 메타데이터를 **241,496 → 91,182바이트**로 줄였습니다. BF16 width 128의 Graph 지연은 **14.23 → 14.39 µs**였습니다. 넓은 입력 벤치마크의 오차 검사는 기존 소수점 절대 허용치 대신 다른 SDDMM 하네스와 같은 FP64 기준을 사용합니다. [SDDMM 결과](README.md#hybrid-sddmm)
- **SpMM**의 FP16 bcsstk17, 출력 폭 128에서는 준비된 Triton 경로가 **9.57 µs**, cuSPARSE ALG3가 **14.37 µs**였습니다. 별도로 재현한 BlockSmith는 저자 기준으로 120건 중 98건을 통과했고, 허용치를 벗어난 22건은 모두 wiki-Vote에서 나왔습니다. [SpMM 결과](README.md#csr-spmm-and-native-blocksmith)
