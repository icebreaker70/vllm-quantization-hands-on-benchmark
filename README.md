# LLM 양자화 3종 벤치마크 자동화 (EC2 스팟 + S3)

BF16 / GPTQ-Int4 / FP8-dynamic 세 모델을 g6.2xlarge(NVIDIA L4) 스팟 인스턴스에서 순차 서빙하고,
동시성 1·10·100·300에서 vLLM 공식 `benchmark_serving.py`로 측정한 뒤 결과를 S3와 로컬로 수집한다.
인스턴스는 벤치가 끝나면 **스스로 terminate** 된다.

```
run_benchmark_ec2.py   # 로컬 오케스트레이터 (launch / status / collect / terminate)
bench_worker.py        # 인스턴스 안에서 도는 워커 (S3에서 내려받아 user-data가 실행)
plot_results.py        # 수집 결과 → 차트 3종 + summary.md
```

## 0. 사전 준비

```bash
pip install boto3 matplotlib numpy
aws s3 mb s3://my-llm-bench --region ap-northeast-2   # 결과 버킷
```

필요 권한: `ec2:RunInstances/DescribeInstances/TerminateInstances`, `ec2:CreateSecurityGroup`,
`ssm:GetParameter`, `s3:*` (해당 버킷), `iam:CreateRole/PutRolePolicy/...` (`--create-iam` 사용 시),
그리고 `iam:PassRole`.

## 1. 기동

```bash
python run_benchmark_ec2.py launch \
  --bucket my-llm-bench \
  --region ap-northeast-2 \
  --create-iam                # 최초 1회만. 이후에는 생략
```

기본 동작:

| 항목 | 기본값 |
|---|---|
| 인스턴스 | **g6.2xlarge** 스팟 (L4 24GB 1장 / 8 vCPU / 32 GiB RAM, one-time, 중단 시 terminate) |
| 스왑 | 32GB 스왑 파일 자동 생성 (호스트 RAM 스파이크 흡수, `--swap-gb 0`으로 끄기) |
| AMI | Deep Learning Base OSS Nvidia Driver GPU AMI (**Ubuntu 24.04**), SSM 파라미터로 자동 조회 |
| 볼륨 | gp3 250GB, 암호화, 종료 시 삭제 |
| 보안그룹 | **인바운드 규칙 없음** (vLLM은 127.0.0.1로만 호출) |
| 접속 | SSH 키 불필요. 디버깅은 SSM 세션 매니저 |
| 종료 | 벤치 완료 시 자체 종료 + 워치독 상한 180분 |

자주 쓰는 변형:

AMI는 `/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id`를
매번 조회하므로 항상 최신 빌드가 뜬다. 22.04로 되돌리려면:

```bash
python run_benchmark_ec2.py launch --bucket my-llm-bench \
  --ami-ssm-param /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
```

> Ubuntu 24.04는 Python 3.12 + PEP 668(externally-managed) 환경이다. 워커는 항상 `/opt/vllm-venv`
> 가상환경에 설치하고, `python3-venv`가 없으면 자동으로 설치한 뒤 재시도한다.

```bash
# 온디맨드로 확실하게
python run_benchmark_ec2.py launch --bucket my-llm-bench --on-demand

# KV cache까지 FP8로 양자화해서 비교
python run_benchmark_ec2.py launch --bucket my-llm-bench \
  --extra-serve-args "--kv-cache-dtype fp8"

# 부하 조합 변경 (동시성:프롬프트수)
python run_benchmark_ec2.py launch --bucket my-llm-bench \
  --load-points 1:10 32:64 128:256 512:512

# AWQ를 추가해 4종 비교
python run_benchmark_ec2.py launch --bucket my-llm-bench \
  --models Qwen/Qwen2.5-7B-Instruct \
           Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
           Qwen/Qwen2.5-7B-Instruct-AWQ \
           RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic

# 실제로 안 띄우고 설정만 확인
python run_benchmark_ec2.py launch --bucket my-llm-bench --dry-run
```

## 2. 진행 상황 확인

```bash
python run_benchmark_ec2.py status --bucket my-llm-bench --run-id 20260817-060000
```

```
인스턴스 i-0abc...: running (spot, g6.xlarge)

진행 상황:
  단계      : benchmarking
  현재 모델 : Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4
  완료 벤치 : 6 / 12
  갱신 시각 : 2026-08-17T06:41:12+00:00
```

부팅 후 10~20분은 vLLM 설치와 모델 다운로드 구간이라 `status.json`이 없을 수 있다.
인스턴스에 직접 붙어보려면 `aws ssm start-session --target i-xxxx` 후 `tail -f /var/log/llm-bench.log`.

## 3. 결과 수집과 차트

```bash
python run_benchmark_ec2.py collect --bucket my-llm-bench --run-id 20260817-060000
python plot_results.py --results ./results/20260817-060000/results/vllm_bench.json --out-dir ./charts
```

수집 구조:

```
results/<run-id>/
├── DONE                          # 정상 완주 마커
├── status.json
├── results/
│   ├── vllm_bench.json           # 측정값 (JSON Lines, 12줄)
│   └── engine_meta.json          # 모델별 GPU KV cache / 가중치 실측치
└── logs/
    ├── capabilities.json         # OS / Python / 드라이버 / vLLM 버전 / JIT 도구 유무 (블로그 '실습 환경' 표용)
    ├── nvidia-smi.txt
    ├── vllm-<model>.log          # 서버 로그
    ├── bench-<model>-c<N>.log    # 벤치 stdout
    └── worker.log
```

`engine_meta.json`에는 각 모델의 `GPU KV cache size: N tokens`와 `Model loading took X GiB`가 실측으로 남는다.
(블로그에서 FP8·Int4의 KV cache를 추정값으로 적었던 부분을 여기서는 실측으로 대체할 수 있다.)

## 4. 비용

| 구분 | 단가(us-east-1 참고) | RAM | 예상 소요 | 예상 비용 |
|---|---|---|---|---|
| g6.2xlarge 온디맨드 (기본) | $0.978/hr | 32 GiB | 1.0~1.5h | 약 $1.0~1.5 |
| g6.xlarge 온디맨드 | $0.8048/hr | 16 GiB | 1.0~1.5h | 약 $0.8~1.2 |
| 스팟 | 온디맨드의 60~90% (시세 변동) | — | 1.0~1.5h | 그에 비례 |

두 인스턴스의 **GPU는 L4 24GB 1장으로 동일**하다. 차이는 호스트 RAM(16 → 32 GiB)뿐이라
측정값은 서로 비교 가능하다. 비용을 아끼려면 `--instance-type g6.xlarge`로 내리되,
스왑(`--swap-gb 32`)은 켜둘 것.

여기에 gp3 250GB 약 $0.02/hr, S3 저장/전송 수 센트가 더해진다. 리전·시점에 따라 달라지므로
실제 청구는 Cost Explorer에서 `Project=llm-quant-bench` 태그로 확인하면 된다.

**과금 안전장치 3중**

1. `InstanceInitiatedShutdownBehavior=terminate` — 워커가 끝나며 `shutdown -h now` 하면 즉시 종료
2. user-data 워치독 — `--max-runtime-min` + 15분이 지나면 무조건 종료
3. 워커 내부 워치독 스레드 — 상한 도달 시 결과 업로드 후 종료

그래도 불안하면 언제든:

```bash
python run_benchmark_ec2.py terminate --bucket my-llm-bench --run-id 20260817-060000
```

## 5. 스팟 중단이 나면

워커가 IMDS의 스팟 회수 통지(2분 전)를 5초 주기로 감시하다가, 통지가 뜨면 그 시점까지의 결과를
S3에 올리고 정리한다. 벤치 1건이 끝날 때마다 체크포인트를 올리므로 **최대 손실은 진행 중이던 1건**이다.

같은 run-id로 다시 기동하면 S3의 기존 `vllm_bench.json`을 받아 완료된 (모델, 동시성) 조합을 건너뛴다.

```bash
python run_benchmark_ec2.py launch --bucket my-llm-bench --run-id 20260817-060000
```

## 6. vLLM 버전 호환성

vLLM은 0.8 → 0.27 사이에 CLI가 두 군데 크게 바뀌었다. 워커는 기동 시 `vllm --version`,
`vllm serve --help`, `vllm bench serve --help`를 실제로 실행해 지원 여부를 탐지하고
(`logs/capabilities.json`에 기록) 명령을 그에 맞춰 조립한다.

| | v0.8.x | v0.11 이상 (0.27 포함) |
|---|---|---|
| 요청 로그 끄기 | `vllm serve --disable-log-requests` | **플래그 제거됨**(기본이 비활성). 붙이면 argparse 오류로 `exit=2` |
| 벤치마크 실행 | `benchmarks/benchmark_serving.py` | **`vllm bench serve`**. 구 스크립트는 DEPRECATED 안내만 출력하고 `exit=1` |
| 리포지토리 clone | 필요 | 불필요(내장 CLI 사용) |

측정값 JSON 키(`model_id`, `max_concurrency`, `median_ttft_ms`, `median_tpot_ms`,
`output_throughput`, `duration`)와 서버 로그의 `GPU KV cache size:` 라인은 양쪽 버전이 동일해서,
`plot_results.py`와 `engine_meta.json` 추출은 버전과 무관하게 그대로 동작한다.

```bash
# 기본값: 최신 커널·최적화로 측정
python run_benchmark_ec2.py launch --bucket my-llm-bench

# 예전 글(0.8.5.post1) 조건을 그대로 재현하려면
python run_benchmark_ec2.py launch --bucket my-llm-bench --vllm-version 0.8.5.post1
```

> 버전이 다르면 커널 구현과 스케줄러가 달라 절대 수치는 바뀐다. 같은 표 안에서 비교할 값들은
> **반드시 같은 vLLM 버전으로** 측정할 것.

## 7. 서버 기동 실패 대응

vLLM은 실제 오류를 **EngineCore 하위 프로세스**에서 먼저 던지고, APIServer는
`RuntimeError: Engine core initialization failed. See root cause above.` 만 남긴다.
그래서 로그 끝부분만 보면 원인이 안 보인다. 워커는 서버 로그 **전체**를 훑어
근본 원인 후보(KV cache 부족, CUDA OOM, 커널 미지원, 양자화 미지원 등)를 뽑아 `worker.log`에 올린다.

```
>>> 근본 원인 후보:
    (EngineCore_DP0) ValueError: To serve at least one request with the model's max seq len
    (32768), (2.05 GiB KV cache is needed, which is larger than the available KV cache
    memory (1.31 GiB). ... the estimated maximum model length is 20944.
>>> 로그 마지막 20줄:
    ...
```

**증상별 판별**

| 로그 양상 | 원인 | 대응 |
|---|---|---|
| `exit=2`, argparse 오류 | 인자가 이 vLLM 버전에 없음 | 버전 확인 (`logs/capabilities.json`) |
| `ValueError: ... available KV cache memory` | GPU 메모리 부족 | `--max-model-len`↓ 또는 `--gpu-memory-utilization`↑ |
| `FileNotFoundError: 'ninja'` (flashinfer/jit) | FlashInfer 샘플러가 커널을 런타임 JIT 컴파일 | 기본값으로 `VLLM_USE_FLASHINFER_SAMPLER=0` 적용해 JIT 자체를 회피 (+ `ninja` 설치, PATH 보정) |
| **예외 줄이 하나도 없고** `Failed core proc(s): {}` | EngineCore가 파이썬 예외 없이 사라짐 = **커널 OOM killer** 유력 | 호스트 RAM 부족. 스왑 확보 또는 `g6.2xlarge`(32 GiB) |

**샘플러 백엔드** — vLLM 0.27은 기본적으로 FlashInfer의 top-k/top-p 샘플러를 쓰는데, 이 커널은
**첫 기동 때 런타임에 JIT 컴파일**된다(`ninja` + `nvcc` 필요, 수 분 소요, 실패 시 엔진 초기화 자체가 죽음).
그래서 워커는 기본적으로 `VLLM_USE_FLASHINFER_SAMPLER=0`을 주입해 PyTorch 네이티브 경로를 쓴다.
세 모델에 동일하게 적용되므로 비교에는 영향이 없지만, **블로그에 명시해 두는 편이 정확하다.**
FlashInfer 샘플러로 재고 싶으면 `--flashinfer-sampler`, 다른 환경변수는 `--env KEY=VALUE`로 넣는다.

> `Free memory on device (...)` 줄은 `logger.info`로 찍히는 **정보 로그**다. 에러가 아니다.
> 워커도 이 줄을 원인 후보가 아니라 "참고" 항목으로 분리해서 보여준다.
> 세 번째 행이 의심되면 `worker.log`의 `[OOM killer]` 섹션(dmesg)과 `[메모리]`(free -h)를 확인한다.

**자동 폴백** — 기본 인자로 서버가 안 뜨면 다음 순서로 재시도한다.

| 시도 | 인자 |
|---|---|
| 1 | `--extra-serve-args` 로 준 값 (기본: 없음) |
| 2 | `--max-model-len 8192 --gpu-memory-utilization 0.92` |
| 3 | `--max-model-len 4096 --gpu-memory-utilization 0.95 --enforce-eager` |

폴백이 한 번 채택되면 **이후 모든 모델에 같은 인자를 적용**한다. 서로 다른 조건으로 잰 값은
같은 표에 놓을 수 없기 때문이다. 채택된 인자는 `engine_meta.json`의 `serve_args`에 모델별로 기록되며,
이미 측정을 마친 모델이 있으면 워커가 "전체를 다시 돌리라"고 경고한다. 처음부터 조건을 고정하려면:

```bash
python run_benchmark_ec2.py launch --bucket my-llm-bench \
  --extra-serve-args "--max-model-len 8192 --gpu-memory-utilization 0.92"
```

폴백 없이 즉시 실패시키려면 `--no-serve-fallback`.

> **L4 24GB + 최신 vLLM 주의** — 0.8.x 대비 torch.compile/CUDA graph가 쓰는 메모리가 늘어,
> BF16 7B를 기본 `max_model_len=32768`로 띄우면 KV cache 공간이 모자랄 수 있다.
> 세 모델의 조건을 맞추려면 `--max-model-len`을 명시적으로 고정하는 편이 안전하다.

**벤치 CLI 탐지** — `vllm bench serve` 존재 여부는 **모듈 import**(`import vllm.benchmarks.serve`)로 판정한다.
vLLM의 `FlexibleArgumentParser`는 기본 `--help`에서 개별 플래그를 출력하지 않고 config 그룹 이름만
보여주기 때문에, 도움말 텍스트에서 `--max-concurrency`를 찾는 방식은 오탐한다.
추가 안전장치로, 구 `benchmark_serving.py`가 "DEPRECATED" 스텁이면 무조건 CLI로 전환한다.

**조기 중단** — 첫 모델의 첫 벤치마크가 실패하면 남은 조합을 시도하지 않고 즉시 종료한다.
설정 오류로 12건을 모두 실패시키면 모델 로딩만으로 15분 이상이 낭비되기 때문이다.

## 8. 알려진 함정

- **서버가 죽으면 `logs/vllm-<model>.log` 전문을 볼 것.** `exit=2`는 인자 오류,
  `exit=1` + `Engine core initialization failed`는 대개 메모리 문제다.
- **측정 0건이면 DONE 마커를 쓰지 않고 종료 코드 1로 끝난다.** `status.json`의 `stage`가
  `error`/`partial`인지 확인하면 "돌긴 돌았는데 아무것도 못 쟀다"를 놓치지 않는다.
- **모델 전환 시 GPU 메모리 반환 확인.** `stop_server()`가 `nvidia-smi`로 500MiB 아래로 떨어질 때까지
  기다린다. 이 과정을 생략하면 다음 모델의 KV cache 산정이 왜곡된다.
- **BF16 7B는 L4 24GB에 빠듯하다.** OOM이 나면 `--extra-serve-args "--max-model-len 8192"`로 줄인다.
- **저부하 구간(동시성 1·10)은 프롬프트 10개라 분산이 크다.** 비교의 신뢰도를 높이려면
  `--load-points 1:30 10:50 ...`처럼 표본을 늘리거나 같은 조건을 여러 번 돌린다.
- **속도만 측정한다.** 품질(정확도)은 별도로 `lm-evaluation-harness` 등으로 확인해야 한다.
