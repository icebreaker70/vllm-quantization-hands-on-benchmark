#!/usr/bin/env python3
"""EC2 인스턴스 안에서 실행되는 벤치마크 워커.

user-data가 S3에서 이 파일과 config.json을 내려받아 실행한다. 하는 일:

    1. vLLM 설치 + 벤치마크 스크립트/데이터셋 준비
    2. 설정된 모델을 하나씩 `vllm serve`로 띄우고 /health 로 기동 확인
    3. 서버 로그에서 GPU KV cache 크기와 디스크상 가중치 크기를 기록
    4. 동시성 조합별로 benchmark_serving.py 실행 (결과는 JSONL로 누적)
    5. 벤치 1건이 끝날 때마다 S3에 체크포인트 업로드 (스팟 중단 대비)
    6. 전부 끝나면 DONE 마커를 올리고 인스턴스를 종료

스팟 중단 통지(IMDS)를 감지하면 즉시 부분 결과를 업로드하고 빠져나간다.
같은 run-id로 다시 기동하면 이미 끝난 (모델, 동시성) 조합은 건너뛴다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

WORK_DIR = Path("/opt/bench")
VENV_DIR = Path("/opt/vllm-venv")
VLLM_SRC = Path("/opt/vllm-src")
RESULT_DIR = WORK_DIR / "results"
LOG_DIR = WORK_DIR / "logs"
RESULT_FILE = "vllm_bench.json"          # benchmark_serving.py가 JSON Lines로 append 한다
VLLM_PORT = 8000
HEALTH_URL = f"http://127.0.0.1:{VLLM_PORT}/health"

_state: dict = {"stage": "init", "current_model": None, "completed": 0, "total": 0, "message": ""}
_stop = threading.Event()

# vLLM 버전별 CLI 차이를 런타임에 탐지해 담아둔다.
#   - v0.8.x  : `vllm serve --disable-log-requests`, benchmarks/benchmark_serving.py 사용
#   - v0.11+  : `--disable-log-requests` 제거(기본이 비활성), benchmark_serving.py는 폐기 스텁 →
#               `vllm bench serve` 서브커맨드를 써야 한다
CAPS: dict = {}

# 서버/벤치 프로세스에 주입할 추가 환경변수(config.json의 "env"에서 채워진다)
EXTRA_ENV: dict = {}


# --------------------------------------------------------------------------------------
# 로깅 / 셸 유틸
# --------------------------------------------------------------------------------------

def log(msg: str) -> None:
    line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open("/var/log/llm-bench.log", "a") as fh:
        fh.write(line + "\n")


def run(cmd: list[str] | str, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    shell = isinstance(cmd, str)
    log(f"$ {cmd if shell else ' '.join(cmd)}")
    return subprocess.run(cmd, shell=shell, check=check, **kwargs)


def s3_cp(src: str, dst: str, recursive: bool = False) -> None:
    cmd = ["aws", "s3", "cp", src, dst]
    if recursive:
        cmd.append("--recursive")
    subprocess.run(cmd, check=False, capture_output=True)


# --------------------------------------------------------------------------------------
# 상태 보고 / 체크포인트
# --------------------------------------------------------------------------------------

def publish_status(cfg: dict, **updates) -> None:
    _state.update(updates)
    _state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = WORK_DIR / "status.json"
    path.write_text(json.dumps(_state, indent=2, ensure_ascii=False))
    s3_cp(str(path), f"{cfg['s3_uri']}/status.json")


def upload_artifacts(cfg: dict) -> None:
    """결과와 로그를 S3로 밀어 올린다. 벤치 1건마다 호출되는 체크포인트."""
    if RESULT_DIR.exists():
        s3_cp(str(RESULT_DIR), f"{cfg['s3_uri']}/results", recursive=True)
    if LOG_DIR.exists():
        s3_cp(str(LOG_DIR), f"{cfg['s3_uri']}/logs", recursive=True)
    if Path("/var/log/llm-bench.log").exists():
        s3_cp("/var/log/llm-bench.log", f"{cfg['s3_uri']}/logs/worker.log")


def completed_runs() -> set[tuple[str, int]]:
    """이미 측정이 끝난 (model_id, max_concurrency) 조합."""
    done: set[tuple[str, int]] = set()
    path = RESULT_DIR / RESULT_FILE
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            done.add((row["model_id"], int(row["max_concurrency"])))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return done


# --------------------------------------------------------------------------------------
# 스팟 중단 감시 / 워치독
# --------------------------------------------------------------------------------------

def imds_token() -> str | None:
    req = urllib.request.Request(
        "http://169.254.169.254/latest/api/token",
        method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.read().decode()
    except Exception:
        return None


def spot_watcher(cfg: dict) -> None:
    """스팟 회수 통지가 뜨면 부분 결과를 즉시 올리고 프로세스를 정리한다."""
    while not _stop.wait(5):
        token = imds_token()
        if not token:
            continue
        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/spot/instance-action",
            headers={"X-aws-ec2-metadata-token": token},
        )
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                notice = resp.read().decode()
        except urllib.error.HTTPError:
            continue          # 404 = 정상(회수 통지 없음)
        except Exception:
            continue
        log(f"!! 스팟 중단 통지 감지: {notice} — 부분 결과 업로드 후 종료")
        publish_status(cfg, stage="spot_interrupted", message=notice)
        upload_artifacts(cfg)
        _stop.set()
        os.kill(os.getpid(), signal.SIGTERM)
        return


def watchdog(cfg: dict, max_minutes: int) -> None:
    if _stop.wait(max_minutes * 60):
        return
    log(f"!! 워치독 상한({max_minutes}분) 초과 — 강제 종료")
    publish_status(cfg, stage="watchdog_timeout")
    upload_artifacts(cfg)
    _stop.set()
    os.kill(os.getpid(), signal.SIGTERM)


# --------------------------------------------------------------------------------------
# 환경 준비
# --------------------------------------------------------------------------------------

def probe_capabilities() -> dict:
    """설치된 vLLM의 CLI를 실제로 조회해 버전별 차이를 흡수한다.

    이 단계가 없으면 v0.27처럼 CLI가 바뀐 버전에서 `vllm serve`가 argparse 오류(exit=2)로
    즉사하고, 원인이 로그에 드러나지 않는다.
    """
    vllm_bin = str(VENV_DIR / "bin" / "vllm")
    caps: dict = {"vllm_bin": vllm_bin}

    # 재현성을 위해 OS/파이썬/드라이버 조합도 함께 기록한다(블로그 '실습 환경' 표에 그대로 쓸 수 있다)
    for key, cmd in (("os", ". /etc/os-release && echo $PRETTY_NAME"),
                     ("python", "python3 --version"),
                     ("nvidia_driver",
                      "nvidia-smi --query-gpu=driver_version,name --format=csv,noheader")):
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
        caps[key] = out.stdout.strip() or "unknown"

    def probe(*argv) -> subprocess.CompletedProcess:
        """vllm 실행파일 자체가 없을 수도 있으므로(설치 실패) 예외를 결과로 흡수한다."""
        try:
            return subprocess.run(argv, capture_output=True, text=True, check=False)
        except (FileNotFoundError, PermissionError) as exc:
            return subprocess.CompletedProcess(argv, 127, "", str(exc))

    ver = probe(vllm_bin, "--version")
    text = (ver.stdout or ver.stderr).strip()
    caps["version"] = text.splitlines()[-1] if text else "unknown"

    serve_help = probe(vllm_bin, "serve", "--help")
    caps["serve_ok"] = serve_help.returncode == 0
    caps["supports_disable_log_requests"] = "--disable-log-requests" in serve_help.stdout

    # `vllm bench serve` 존재 여부.
    # 주의: vLLM의 FlexibleArgumentParser는 기본 `--help`에서 개별 플래그를 출력하지 않고
    # config 그룹 이름만 보여준다. 따라서 도움말에서 '--max-concurrency'를 찾는 방식은
    # 실패한다. 모듈 import 가능 여부로 판정하는 것이 확실하다.
    mod = probe(str(VENV_DIR / "bin" / "python"), "-c",
                "import vllm.benchmarks.serve; print('OK')")
    bench_help = probe(vllm_bin, "bench", "serve", "--help=max-concurrency")
    help_text = (bench_help.stdout or "") + (bench_help.stderr or "")
    caps["bench_cli"] = mod.returncode == 0 or "--max-concurrency" in help_text
    caps["bench_probe"] = {
        "module_rc": mod.returncode,
        "module_err": (mod.stderr or "")[-300:],
        "help_rc": bench_help.returncode,
    }

    # JIT 빌드 도구(FlashInfer가 런타임에 커널을 컴파일할 때 필요)
    env = build_env()
    for tool in ("ninja", "nvcc", "g++"):
        caps[f"has_{tool}"] = shutil.which(tool, path=env["PATH"]) is not None
    if not all(caps[f"has_{t}"] for t in ("ninja", "nvcc", "g++")):
        log(f"!! JIT 빌드 도구 누락: "
            f"{[t for t in ('ninja', 'nvcc', 'g++') if not caps[f'has_{t}']]} "
            f"— FlashInfer 커널 컴파일 단계에서 서버가 죽을 수 있습니다.")

    log(f"환경: {caps['os']} / {caps['python']} / {caps['nvidia_driver']}")
    log(f"vLLM 버전: {caps['version']}")
    log(f"CLI 탐지: serve_ok={caps['serve_ok']}, "
        f"--disable-log-requests={caps['supports_disable_log_requests']}, "
        f"`vllm bench serve`={caps['bench_cli']}")
    if not caps["serve_ok"]:
        log("!! `vllm serve --help` 가 실패했습니다. 설치가 깨졌을 수 있습니다:")
        log((serve_help.stderr or "")[-1500:])
    return caps


def setup_environment(cfg: dict) -> None:
    publish_status(cfg, stage="setup", message="vLLM 설치 및 데이터셋 준비")
    for d in (WORK_DIR, RESULT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    run("nvidia-smi > /opt/bench/logs/nvidia-smi.txt 2>&1", check=False)

    if not (VENV_DIR / "bin" / "vllm").exists():
        # Ubuntu 24.04(Python 3.12)에는 python3-venv가 빠져 있는 이미지가 있고,
        # PEP 668 때문에 시스템 파이썬에 직접 설치할 수도 없다 → venv 생성 실패 시 한 번 복구한다.
        venv_ok = subprocess.run(["python3", "-m", "venv", str(VENV_DIR)], check=False)
        if venv_ok.returncode != 0:
            log("venv 생성 실패 — python3-venv 설치 후 재시도")
            run("apt-get update -qq && apt-get install -y -qq python3-venv python3-dev", check=False)
            run(["python3", "-m", "venv", str(VENV_DIR)])
        pip = str(VENV_DIR / "bin" / "pip")
        run([pip, "install", "--upgrade", "pip", "wheel"])
        # ninja: FlashInfer가 샘플링 커널을 런타임 JIT 컴파일할 때 PATH에서 찾는다.
        #        기본적으로는 VLLM_USE_FLASHINFER_SAMPLER=0 으로 JIT 자체를 피하지만,
        #        FlashInfer 경로를 켜서 쓸 때를 대비해 함께 설치해 둔다.
        run([pip, "install", f"vllm=={cfg['vllm_version']}", "pandas", "datasets", "ninja"])
        # JIT 컴파일에는 C++ 컴파일러도 필요하다(DLAMI에 보통 있지만 확인 겸 설치)
        if shutil.which("g++") is None:
            run("apt-get update -qq && apt-get install -y -qq build-essential", check=False)

    CAPS.update(probe_capabilities())
    (LOG_DIR / "capabilities.json").write_text(json.dumps(CAPS, indent=2))

    # `vllm bench serve`가 없는 구버전(≤0.10)일 때만 벤치마크 스크립트를 리포지토리에서 가져온다.
    # 최신 버전의 benchmarks/benchmark_serving.py는 "DEPRECATED" 안내만 출력하고 exit 1 한다.
    if not CAPS.get("bench_cli") and not VLLM_SRC.exists():
        run(["git", "clone", "--depth", "1", "--branch", f"v{cfg['vllm_version']}",
             "https://github.com/vllm-project/vllm.git", str(VLLM_SRC)], check=False)
        if not VLLM_SRC.exists():
            run(["git", "clone", "--depth", "1",
                 "https://github.com/vllm-project/vllm.git", str(VLLM_SRC)])

    dataset = WORK_DIR / "ShareGPT_V3_unfiltered_cleaned_split.json"
    if not dataset.exists():
        run(["wget", "-q", "-O", str(dataset), cfg["dataset_url"]])
    log(f"데이터셋 준비 완료: {dataset.stat().st_size / 1e6:.0f} MB")

    if cfg.get("hf_token_ssm_param"):
        out = subprocess.run(
            ["aws", "ssm", "get-parameter", "--with-decryption",
             "--name", cfg["hf_token_ssm_param"], "--query", "Parameter.Value", "--output", "text"],
            capture_output=True, text=True, check=False)
        if out.returncode == 0:
            os.environ["HF_TOKEN"] = out.stdout.strip()
            log("HF 토큰 로드 완료")

    # 같은 run-id로 재시작한 경우 기존 결과를 받아와 이어서 진행
    s3_cp(f"{cfg['s3_uri']}/results/{RESULT_FILE}", str(RESULT_DIR / RESULT_FILE))


# --------------------------------------------------------------------------------------
# 서빙 제어
# --------------------------------------------------------------------------------------

def model_tag(model_id: str) -> str:
    return model_id.replace("/", "__")


def tail_file(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="ignore").splitlines()[-lines:])
    except OSError:
        return "(로그 파일을 읽을 수 없음)"


# 실제 예외를 나타내는 신호. vLLM은 EngineCore 하위 프로세스에서 먼저 죽고 APIServer는
# "Engine core initialization failed. See root cause above."만 남기므로, 로그 끝부분만
# 봐서는 원인을 알 수 없다. 파일 전체에서 아래 신호를 찾는다.
ERROR_PATTERNS = (
    "available KV cache memory",       # KV cache 부족 → max-model-len↓ / gpu-memory-utilization↑
    "No available memory for the cache",
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "no kernel image is available",    # 드라이버/아키텍처 불일치
    "Quantization method",             # 양자화 커널 미지원
    "ValueError:",
    "RuntimeError:",
    "ImportError:",
    "AssertionError:",
    "Error:",
)
# 원인은 아니지만 판단에 필요한 참고 정보(INFO 레벨). 원인 후보와 섞지 않는다.
CONTEXT_PATTERNS = (
    "Free memory on device",           # logger.info — 메모리 배분 결과일 뿐 에러가 아니다
    "GPU KV cache size",
    "Model loading took",
)


def collect_host_diagnostics() -> str:
    """호스트 메모리/OOM killer 흔적을 모은다.

    EngineCore가 파이썬 예외 없이 사라지면(로그에 traceback이 전혀 없고
    `Failed core proc(s): {}`) 커널 OOM killer가 유력하다. g6.xlarge는 시스템 RAM이
    16GiB뿐이라 7B 모델 로딩·컴파일 중 호스트 메모리가 먼저 터질 수 있다.
    """
    parts = []
    for label, cmd in (
        ("메모리", "free -h"),
        ("OOM killer", "dmesg -T 2>/dev/null | grep -iE 'killed process|out of memory' | tail -5"),
    ):
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
        body = (out.stdout or out.stderr).strip()
        parts.append(f"[{label}]\n{body or '(없음)'}")
    return "\n".join(parts)


def summarize_server_failure(path: Path, max_hits: int = 10) -> str:
    """서버 로그 '전체'를 훑어 근본 원인 후보를 뽑고, 호스트 상태까지 함께 보고한다."""
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return "(로그 파일을 읽을 수 없음)"

    def collect(patterns) -> list[str]:
        hits, seen = [], set()
        for line in lines:
            if any(p in line for p in patterns):
                key = line.strip()[:160]
                if key not in seen:
                    seen.add(key)
                    hits.append(line.strip()[:400])
        return hits

    errors = collect(ERROR_PATTERNS)
    context = collect(CONTEXT_PATTERNS)
    # EngineCore 하위 프로세스가 직접 찍은 줄(= 진짜 원인이 있는 곳)
    core_lines = [ln.strip()[:400] for ln in lines if "(EngineCore" in ln]

    out = []
    if errors:
        out.append(">>> 예외/에러 줄:")
        out.extend(f"    {h}" for h in errors[-max_hits:])
    else:
        out.append(">>> 예외 줄 없음 — 파이썬 예외 없이 프로세스가 사라졌을 가능성(커널 OOM kill 등)")
    if core_lines:
        out.append(">>> EngineCore 프로세스 출력 마지막 10줄:")
        out.extend(f"    {h}" for h in core_lines[-10:])
    if context:
        out.append(">>> 참고(메모리 배분 정보, 에러 아님):")
        out.extend(f"    {h}" for h in context[-3:])
    out.append(">>> 호스트 상태:")
    out.append(collect_host_diagnostics())
    return "\n".join(out)


def build_env() -> dict:
    """서버/벤치 프로세스용 환경변수.

    핵심은 PATH다. vLLM을 절대경로로 실행하면 venv/bin이 PATH에 들어가지 않는데,
    FlashInfer는 JIT 컴파일 때 `ninja`를 PATH에서 찾는다(없으면 FileNotFoundError로 죽는다).
    nvcc도 마찬가지라 CUDA 툴킷 경로를 함께 넣는다.
    """
    env = dict(os.environ, **{k: str(v) for k, v in EXTRA_ENV.items()})
    extra_paths = [str(VENV_DIR / "bin")]
    if Path("/usr/local/cuda/bin").exists():
        extra_paths.append("/usr/local/cuda/bin")
        env.setdefault("CUDA_HOME", "/usr/local/cuda")
    env["PATH"] = ":".join(extra_paths + [env.get("PATH", "/usr/bin:/bin")])
    return env


def start_server(model_id: str, extra_args: str) -> tuple[subprocess.Popen, Path]:
    log_path = LOG_DIR / f"vllm-{model_tag(model_id)}.log"
    # --disable-log-requests 는 v0.11 이후 제거됐다(기본이 비활성). 지원하는 버전에서만 붙인다.
    quiet = "--disable-log-requests " if CAPS.get("supports_disable_log_requests") else ""
    cmd = f"{VENV_DIR}/bin/vllm serve {model_id} --port {VLLM_PORT} {quiet}{extra_args}".strip()
    env = build_env()
    log(f"서버 기동: {cmd}")
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
    return proc, log_path


def wait_healthy(proc: subprocess.Popen, log_path: Path, timeout_sec: int = 2400) -> bool:
    """모델 다운로드까지 포함해 최대 40분 대기한다(BF16 7B는 15GB를 받아야 한다)."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline and not _stop.is_set():
        if proc.poll() is not None:
            log(f"!! 서버 프로세스가 조기 종료됨 (exit={proc.returncode})")
            log(f"---- {log_path.name} 진단 ----\n{summarize_server_failure(log_path)}\n----")
            if proc.returncode == 2:
                log("   exit=2 는 argparse 오류입니다. vllm serve 인자가 이 버전에서 유효한지 확인하세요.")
            return False
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=5) as resp:
                if resp.status == 200:
                    log("서버 healthy")
                    return True
        except Exception:
            pass
        time.sleep(10)
    log("!! 서버 기동 타임아웃")
    return False


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    subprocess.run("pkill -f 'vllm serve'", shell=True, check=False)
    # 다음 모델의 KV cache 산정이 왜곡되지 않도록 GPU 메모리가 비워질 때까지 대기
    for _ in range(30):
        out = subprocess.run(
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
            shell=True, capture_output=True, text=True, check=False)
        used = out.stdout.strip().splitlines()[0] if out.stdout.strip() else "0"
        if used.isdigit() and int(used) < 500:
            log(f"GPU 메모리 반환 확인 ({used} MiB)")
            return
        time.sleep(5)
    log("!! GPU 메모리가 완전히 반환되지 않았습니다(그대로 진행)")


def extract_engine_meta(model_id: str, log_path: Path) -> dict:
    """서버 로그와 HF 캐시에서 KV cache 크기·가중치 크기를 뽑아 기록한다.

    (블로그 실험에서 추정으로 남겨야 했던 값을 여기서는 실측으로 남긴다)
    """
    meta: dict = {"model_id": model_id}
    try:
        text = log_path.read_text(errors="ignore")
    except OSError:
        return meta
    for line in text.splitlines():
        if "GPU KV cache size" in line:
            meta["gpu_kv_cache"] = line.split("GPU KV cache size:")[-1].strip()
        elif "Maximum concurrency for" in line:
            meta["max_concurrency_note"] = line.split("]")[-1].strip()
        elif "Model loading took" in line or "model weights take" in line:
            # 예: "Model loading took 15.2083 GiB and 43.5 seconds" → 가중치 실측치
            meta["model_weights"] = line.split("]")[-1].strip()
        elif "init engine" in line:
            meta["init_engine"] = line.split("]")[-1].strip()

    cache_dir = Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}"
    if cache_dir.exists():
        # HF 캐시는 snapshots/ 아래가 blobs/ 로의 심볼릭 링크라, 링크를 따라가면 용량이
        # 정확히 두 배로 잡힌다. 심볼릭 링크는 제외하고 실제 blob만 센다.
        total = sum(f.stat().st_size for f in cache_dir.rglob("*")
                    if f.is_file() and not f.is_symlink())
        meta["disk_bytes"] = total
        meta["disk_gib"] = round(total / 2**30, 2)
    return meta


# --------------------------------------------------------------------------------------
# 벤치마크 실행
# --------------------------------------------------------------------------------------

def run_benchmark(cfg: dict, model_id: str, concurrency: int, num_prompts: int) -> bool:
    # v0.11+ : `vllm bench serve` (구 benchmark_serving.py는 폐기 안내만 출력하고 종료)
    # v0.8.x : benchmarks/benchmark_serving.py
    script = VLLM_SRC / "benchmarks" / "benchmark_serving.py"
    use_cli = CAPS.get("bench_cli", False)

    # 안전장치: 탐지가 틀렸더라도 폐기된 스텁 스크립트는 절대 실행하지 않는다.
    # (스텁은 "DEPRECATED ... use vllm bench serve" 안내만 출력하고 exit 1 한다)
    if not use_cli and script.exists():
        head = script.read_text(errors="ignore")[:600]
        if "DEPRECATED" in head and "vllm bench serve" in head:
            log("!! benchmark_serving.py 가 폐기 스텁입니다 — `vllm bench serve` 로 전환합니다.")
            use_cli = True
            CAPS["bench_cli"] = True

    if use_cli:
        base = [CAPS.get("vllm_bin", str(VENV_DIR / "bin" / "vllm")), "bench", "serve"]
        cwd = str(WORK_DIR)
    else:
        base = [str(VENV_DIR / "bin" / "python"), str(script)]
        cwd = str(script.parent)

    cmd = base + [
        "--backend", "vllm",
        "--model", model_id,
        "--endpoint", "/v1/completions",
        "--dataset-name", "sharegpt",
        "--dataset-path", str(WORK_DIR / "ShareGPT_V3_unfiltered_cleaned_split.json"),
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency),
        "--percentile-metrics", "ttft,tpot,itl",
        "--metric-percentiles", "50,95,99",
        "--save-result", "--append-result",
        "--result-dir", str(RESULT_DIR),
        "--result-filename", RESULT_FILE,
    ]
    stdout_path = LOG_DIR / f"bench-{model_tag(model_id)}-c{concurrency}.log"
    log(f"벤치 실행: {model_id} / concurrency={concurrency} / prompts={num_prompts}")
    with open(stdout_path, "w") as fh:
        proc = subprocess.run(cmd, cwd=cwd, env=build_env(), stdout=fh,
                              stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        log(f"!! 벤치 실패 (exit={proc.returncode})")
        log(f"---- {stdout_path.name} 마지막 30줄 ----\n{tail_file(stdout_path)}\n----")
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    EXTRA_ENV.update(cfg.get("env", {}))
    if EXTRA_ENV:
        log(f"주입 환경변수: {EXTRA_ENV}")

    load_points = [(int(c), int(n)) for c, n in cfg["load_points"]]
    _state["total"] = len(cfg["models"]) * len(load_points)

    threading.Thread(target=spot_watcher, args=(cfg,), daemon=True).start()
    threading.Thread(target=watchdog, args=(cfg, cfg["max_runtime_min"]), daemon=True).start()

    try:
        setup_environment(cfg)

        # 프리플라이트: CLI가 통째로 깨진 상태라면 모델 3종을 헛돌리지 말고 즉시 멈춘다
        if not CAPS.get("serve_ok"):
            publish_status(cfg, stage="error",
                           message=f"vllm serve CLI 사용 불가 (버전 {CAPS.get('version')})")
            log("=== 실패: vLLM 설치/CLI 문제로 벤치마크를 시작할 수 없습니다 ===")
            upload_artifacts(cfg)
            return 1

        done = completed_runs()
        if done:
            log(f"이어서 진행: 이미 완료된 조합 {len(done)}건 건너뜀")
            _state["completed"] = len(done)

        engine_meta = []
        succeeded = 0
        adopted_args: str | None = None      # 폴백을 한 번 쓰면 전 모델에 동일 적용
        for model_id in cfg["models"]:
            pending = [(c, n) for c, n in load_points if (model_id, c) not in done]
            if not pending:
                log(f"건너뜀(완료됨): {model_id}")
                continue

            publish_status(cfg, stage="serving", current_model=model_id)

            # 기본 인자로 띄워보고, 실패하면 보수적인 인자로 순차 재시도한다.
            # 한 번 채택한 폴백 인자는 이후 모든 모델에 동일하게 적용해야 비교가 성립한다.
            if adopted_args is None:
                attempts = [cfg.get("extra_serve_args", "")] + list(cfg.get("serve_fallbacks", []))
                # --extra-serve-args 가 폴백 목록과 겹치면 같은 인자로 두 번 시도하게 된다(시간 낭비).
                attempts = list(dict.fromkeys(a.strip() for a in attempts))
            else:
                attempts = [adopted_args]

            proc = log_path = None
            used_args = None
            for i, attempt in enumerate(attempts):
                proc, log_path = start_server(model_id, attempt)
                if wait_healthy(proc, log_path):
                    used_args = attempt
                    break
                stop_server(proc)
                if i + 1 < len(attempts):
                    log(f"→ 폴백 인자로 재시도: '{attempts[i + 1]}'")

            if used_args is None:
                publish_status(cfg, stage="serve_failed", current_model=model_id,
                               message=f"서버 기동 실패({len(attempts)}회 시도). "
                                       f"logs/{log_path.name} 확인")
                upload_artifacts(cfg)
                continue

            if adopted_args is None and used_args != cfg.get("extra_serve_args", ""):
                adopted_args = used_args
                log(f"!! 폴백 인자를 채택했습니다: '{used_args}'")
                log("   이후 모든 모델에 같은 인자를 적용합니다.")
                if _state["completed"] > 0:
                    log("   경고: 앞서 측정한 모델은 다른 인자로 측정됐습니다. "
                        f"엄밀한 비교를 원하면 --extra-serve-args \"{used_args}\" 로 전체를 다시 도세요.")

            meta = extract_engine_meta(model_id, log_path)
            meta["serve_args"] = used_args
            engine_meta.append(meta)
            (RESULT_DIR / "engine_meta.json").write_text(
                json.dumps(engine_meta, indent=2, ensure_ascii=False))
            log(f"엔진 메타: {json.dumps(meta, ensure_ascii=False)}")

            for concurrency, num_prompts in pending:
                if _stop.is_set():
                    break
                publish_status(cfg, stage="benchmarking", current_model=model_id,
                               message=f"concurrency={concurrency}")
                ok = run_benchmark(cfg, model_id, concurrency, num_prompts)
                if ok:
                    _state["completed"] += 1
                    succeeded += 1
                upload_artifacts(cfg)            # 벤치 1건 = 체크포인트 1회

                # 첫 벤치가 실패하면 설정 문제다. 남은 11건과 모델 2종을 헛돌리지 말고 즉시 중단한다
                # (모델 로딩만 모델당 4분이라, 조용히 계속하면 15분 이상을 그냥 태운다).
                if not ok and succeeded == 0 and not done:
                    publish_status(cfg, stage="error", current_model=model_id,
                                   message=f"첫 벤치마크 실패 — logs/bench-{model_tag(model_id)}"
                                           f"-c{concurrency}.log 확인. 설정 문제일 가능성이 큽니다.")
                    log("=== 첫 벤치마크가 실패해 조기 중단합니다(설정 오류 추정) ===")
                    log(f"CLI 탐지 결과: bench_cli={CAPS.get('bench_cli')}, "
                        f"probe={CAPS.get('bench_probe')}")
                    stop_server(proc)
                    upload_artifacts(cfg)
                    return 1

            stop_server(proc)
            upload_artifacts(cfg)
            if _stop.is_set():
                break

        # 한 건도 성공하지 못했다면 '완료'가 아니라 실패다. DONE 마커를 쓰지 않고 종료 코드로 알린다.
        if succeeded == 0 and not done:
            publish_status(cfg, stage="error", current_model=None,
                           message="측정 성공 0건 — logs/vllm-*.log 와 capabilities.json 확인")
            log("=== 실패: 성공한 벤치마크가 하나도 없습니다 ===")
            log(f"vLLM 버전/CLI 탐지 결과: {json.dumps(CAPS, ensure_ascii=False)}")
            upload_artifacts(cfg)
            return 1

        stage = "done" if succeeded + len(done) >= _state["total"] else "partial"
        publish_status(cfg, stage=stage, current_model=None,
                       message=f"성공 {_state['completed']} / 전체 {_state['total']}")
        if stage == "done":
            (WORK_DIR / "DONE").write_text(datetime.now(timezone.utc).isoformat())
            s3_cp(str(WORK_DIR / "DONE"), f"{cfg['s3_uri']}/DONE")
        upload_artifacts(cfg)
        log(f"=== 벤치마크 종료: {_state['completed']}/{_state['total']} 건 성공 ===")
        return 0 if stage == "done" else 2
    except Exception as exc:                      # noqa: BLE001 - 어떤 실패든 로그를 남기고 종료
        log(f"!! 예외 발생: {exc!r}")
        publish_status(cfg, stage="error", message=repr(exc))
        upload_artifacts(cfg)
        return 1
    finally:
        _stop.set()
        if cfg.get("shutdown_on_finish", True):
            log("인스턴스를 종료합니다 (shutdown -h now)")
            subprocess.run("shutdown -h now", shell=True, check=False)


if __name__ == "__main__":
    sys.exit(main())
