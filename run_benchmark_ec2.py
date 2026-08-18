#!/usr/bin/env python3
"""LLM 양자화 3종 벤치마크용 EC2 오케스트레이터.

로컬에서 실행하며 다음을 수행한다.

    launch     : 워커 스크립트를 S3에 올리고 g6.xlarge 스팟 인스턴스를 기동한다.
                 인스턴스는 user-data로 벤치마크를 완주한 뒤 스스로 terminate 된다.
    status     : 인스턴스 상태와 S3에 올라온 진행 상황(status.json)을 조회한다.
    collect    : 결과 JSONL/로그를 로컬로 내려받는다.
    terminate  : 인스턴스를 즉시 종료한다(비용 차단용 비상 스위치).

사용 예:

    python run_benchmark_ec2.py launch  --bucket my-llm-bench --create-iam
    python run_benchmark_ec2.py status  --bucket my-llm-bench --run-id 20260817-1530
    python run_benchmark_ec2.py collect --bucket my-llm-bench --run-id 20260817-1530
    python run_benchmark_ec2.py terminate --run-id 20260817-1530

전제 조건:
    - boto3, 그리고 ec2/iam/s3/ssm 권한을 가진 AWS 자격증명
    - 기본 VPC 또는 --subnet-id 로 지정한 퍼블릭 서브넷(아웃바운드 인터넷 필요)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

# --------------------------------------------------------------------------------------
# 기본값
# --------------------------------------------------------------------------------------

# Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) - NVIDIA 드라이버 포함
# 22.04로 되돌리려면: --ami-ssm-param .../base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
DEFAULT_AMI_SSM_PARAM = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
    "RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic",
]

# (max_concurrency, num_prompts) — 저부하 구간은 프롬프트 10개로 짧게, 고부하는 동시성과 동일하게
DEFAULT_LOAD_POINTS = [(1, 10), (10, 10), (100, 100), (300, 300)]

# GPU는 g6.xlarge와 동일한 L4 24GB 1장이고 시스템 RAM만 16GiB → 32GiB로 늘어난다.
# 7B 모델 로딩과 torch.compile 구간에서 호스트 RAM이 먼저 터지는 것을 피하기 위한 기본값.
# GPU가 같으므로 측정값은 g6.xlarge와 비교 가능하다.
DEFAULT_INSTANCE_TYPE = "g6.2xlarge"     # NVIDIA L4 24GB (sm_89, FP8 지원) / 8 vCPU / 32 GiB RAM
DEFAULT_VOLUME_SIZE_GB = 250             # 모델 3종(약 30GB) + vLLM 의존성 + 여유
DEFAULT_SWAP_GB = 32                     # 호스트 메모리 스파이크 흡수용(EBS 사용, GPU 성능 무관)
DEFAULT_VLLM_VERSION = "0.27.1"          # 구버전(0.8.x)도 워커가 CLI를 탐지해 그대로 지원한다
DEFAULT_MAX_RUNTIME_MIN = 180            # 워치독: 이 시간을 넘기면 무조건 자체 종료

# 기본 인자로 서버가 안 뜰 때 순차적으로 시도할 보수적 설정.
# L4 24GB에서 최신 vLLM은 torch.compile/CUDA graph 메모리가 늘어 KV cache 공간이 부족해질 수 있다.
DEFAULT_SERVE_FALLBACKS = [
    "--max-model-len 8192 --gpu-memory-utilization 0.92",
    "--max-model-len 4096 --gpu-memory-utilization 0.95 --enforce-eager",
]
ROLE_NAME = "llm-quant-bench-ec2-role"
SG_NAME = "llm-quant-bench-sg"
TAG_PROJECT = "llm-quant-bench"

# 참고용 온디맨드 단가(us-east-1, 2026-08 기준). 실제 청구액은 리전/스팟 시세에 따라 달라진다.
REFERENCE_ONDEMAND_USD_PER_HOUR = {
    "g6.xlarge": 0.8048, "g6.2xlarge": 0.978, "g6e.xlarge": 1.861, "g5.xlarge": 1.006,
}


# --------------------------------------------------------------------------------------
# 공통 유틸
# --------------------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def session_for(args: argparse.Namespace) -> boto3.Session:
    return boto3.Session(region_name=args.region, profile_name=args.profile)


def s3_prefix(args: argparse.Namespace, run_id: str) -> str:
    return f"{args.prefix.strip('/')}/{run_id}"


# --------------------------------------------------------------------------------------
# 사전 리소스 준비 (IAM / SG / AMI)
# --------------------------------------------------------------------------------------

def ensure_iam_role(sess: boto3.Session, bucket: str, prefix: str) -> str:
    """인스턴스가 S3에 결과를 올릴 수 있도록 역할/인스턴스 프로파일을 멱등하게 만든다."""
    iam = sess.client("iam")
    assume = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "ec2.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }
    try:
        iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(assume),
            Description="LLM quantization benchmark worker (S3 write only)",
            Tags=[{"Key": "Project", "Value": TAG_PROJECT}],
        )
        log(f"IAM 역할 생성: {ROLE_NAME}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
        log(f"IAM 역할 재사용: {ROLE_NAME}")

    # 결과 버킷의 지정 프리픽스에만 쓰기 — 최소 권한
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["s3:PutObject", "s3:GetObject", "s3:AbortMultipartUpload"],
                "Resource": f"arn:aws:s3:::{bucket}/{prefix.strip('/')}/*",
            },
            {
                "Effect": "Allow",
                "Action": ["s3:ListBucket"],
                "Resource": f"arn:aws:s3:::{bucket}",
                "Condition": {"StringLike": {"s3:prefix": [f"{prefix.strip('/')}/*"]}},
            },
        ],
    }
    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName="bench-s3-write",
        PolicyDocument=json.dumps(policy),
    )
    # 세션 매니저로 인스턴스에 붙어 디버깅하고 싶을 때를 위한 관리형 정책(선택적이지만 유용)
    iam.attach_role_policy(
        RoleName=ROLE_NAME,
        PolicyArn="arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
    )

    try:
        iam.create_instance_profile(InstanceProfileName=ROLE_NAME)
        iam.add_role_to_instance_profile(InstanceProfileName=ROLE_NAME, RoleName=ROLE_NAME)
        log("인스턴스 프로파일 생성 — IAM 전파를 위해 15초 대기")
        time.sleep(15)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "EntityAlreadyExists":
            raise
    return ROLE_NAME


def ensure_security_group(sess: boto3.Session, vpc_id: str) -> str:
    """인바운드 규칙이 전혀 없는 보안그룹을 만든다(vLLM은 인스턴스 내부에서만 호출)."""
    ec2 = sess.client("ec2")
    found = ec2.describe_security_groups(Filters=[
        {"Name": "group-name", "Values": [SG_NAME]},
        {"Name": "vpc-id", "Values": [vpc_id]},
    ])["SecurityGroups"]
    if found:
        return found[0]["GroupId"]

    sg_id = ec2.create_security_group(
        GroupName=SG_NAME,
        Description="LLM bench worker - no inbound, egress only",
        VpcId=vpc_id,
        TagSpecifications=[{
            "ResourceType": "security-group",
            "Tags": [{"Key": "Project", "Value": TAG_PROJECT}],
        }],
    )["GroupId"]
    log(f"보안그룹 생성(인바운드 없음): {sg_id}")
    return sg_id


def default_subnet(sess: boto3.Session) -> tuple[str, str]:
    """기본 VPC의 퍼블릭 서브넷 하나를 고른다."""
    ec2 = sess.client("ec2")
    subnets = ec2.describe_subnets(Filters=[{"Name": "default-for-az", "Values": ["true"]}])["Subnets"]
    if not subnets:
        raise SystemExit("기본 서브넷을 찾지 못했습니다. --subnet-id 로 직접 지정하세요.")
    return subnets[0]["SubnetId"], subnets[0]["VpcId"]


def resolve_ami(sess: boto3.Session, ssm_param: str) -> str:
    ami = sess.client("ssm").get_parameter(Name=ssm_param)["Parameter"]["Value"]
    log(f"AMI 확인: {ami}")
    return ami


# --------------------------------------------------------------------------------------
# user-data 부트스트랩
# --------------------------------------------------------------------------------------

USER_DATA_TEMPLATE = """#!/bin/bash
# 최소 부트스트랩: 워커 스크립트를 S3에서 받아 실행한다.
# (user-data는 16KB 제한이 있어 본체 로직은 S3에 두고 여기서는 내려받기만 한다)
set -uxo pipefail
exec > >(tee -a /var/log/llm-bench-bootstrap.log) 2>&1

export AWS_DEFAULT_REGION={region}
export BENCH_S3_URI="s3://{bucket}/{key_prefix}"
export BENCH_RUN_ID="{run_id}"

# 스왑 확보: g6.xlarge는 시스템 RAM이 16GiB뿐이라 7B 모델 로딩과 torch.compile 중
# 호스트 메모리가 먼저 바닥나 EngineCore가 커널 OOM killer에 죽는 일이 있다.
# GPU 성능에는 영향이 없고(로딩 구간의 일시적 스파이크만 흡수) EBS 용량만 쓴다.
if [ ! -f /swapfile ]; then
  fallocate -l {swap_gb}G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  sysctl -w vm.swappiness=10
  free -h
fi

# 워치독: 어떤 이유로든 워커가 멈춰도 지정 시간 뒤 반드시 인스턴스를 종료한다(과금 차단)
nohup bash -c "sleep {watchdog_sec}; aws s3 cp /var/log/llm-bench.log $BENCH_S3_URI/logs/watchdog-timeout.log || true; shutdown -h now" >/dev/null 2>&1 &

for i in $(seq 1 30); do
  aws s3 cp "$BENCH_S3_URI/bench_worker.py" /opt/bench_worker.py && break
  echo "worker 다운로드 재시도 $i"; sleep 10
done
aws s3 cp "$BENCH_S3_URI/config.json" /opt/bench_config.json

python3 /opt/bench_worker.py --config /opt/bench_config.json
rc=$?
echo "worker exit code: $rc"

# 워커가 비정상 종료했더라도 로그는 남기고 인스턴스는 반드시 내린다
aws s3 cp /var/log/llm-bench-bootstrap.log "$BENCH_S3_URI/logs/bootstrap.log" || true
shutdown -h now
"""


# --------------------------------------------------------------------------------------
# 서브커맨드
# --------------------------------------------------------------------------------------

def cmd_launch(args: argparse.Namespace) -> None:
    sess = session_for(args)
    ec2 = sess.client("ec2")
    s3 = sess.client("s3")
    run_id = args.run_id or new_run_id()
    key_prefix = s3_prefix(args, run_id)

    worker_path = Path(__file__).with_name("bench_worker.py")
    if not worker_path.exists():
        raise SystemExit(f"워커 스크립트를 찾을 수 없습니다: {worker_path}")

    load_points = [tuple(int(x) for x in p.split(":")) for p in args.load_points]
    config = {
        "run_id": run_id,
        "s3_uri": f"s3://{args.bucket}/{key_prefix}",
        "models": args.models,
        "load_points": load_points,
        "vllm_version": args.vllm_version,
        "dataset_url": ("https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/"
                        "resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"),
        "extra_serve_args": args.extra_serve_args,
        "serve_fallbacks": [] if args.no_serve_fallback else args.serve_fallbacks,
        "env": {
            # FlashInfer 샘플러는 첫 기동 시 커널을 JIT 컴파일한다(ninja+nvcc 필요, 수 분 소요).
            # 기본적으로 끄고 PyTorch 네이티브 top-k/top-p 경로를 쓴다. 세 모델에 동일 적용되므로
            # 비교에는 영향이 없다. --flashinfer-sampler 로 켤 수 있다.
            **({} if args.flashinfer_sampler else {"VLLM_USE_FLASHINFER_SAMPLER": "0"}),
            "HF_XET_HIGH_PERFORMANCE": "1",   # 모델 다운로드 가속(구 HF_HUB_ENABLE_HF_TRANSFER 대체)
            **dict(kv.split("=", 1) for kv in args.env),
        },
        "max_runtime_min": args.max_runtime_min,
        "hf_token_ssm_param": args.hf_token_ssm_param,
        "shutdown_on_finish": not args.no_shutdown,
    }

    est_hours = args.max_runtime_min / 60
    unit = REFERENCE_ONDEMAND_USD_PER_HOUR.get(args.instance_type)
    if unit:
        mode = "스팟(보통 온디맨드의 60~90%)" if args.spot else "온디맨드"
        log(f"예상 상한 비용: {mode} 기준 최대 약 ${unit * est_hours:.2f} "
            f"(온디맨드 ${unit}/hr × 워치독 상한 {est_hours:.1f}h)")

    if args.dry_run:
        print(json.dumps(config, indent=2, ensure_ascii=False))
        log("--dry-run 이므로 여기서 종료합니다.")
        return

    # 1) 워커/설정 업로드
    s3.put_object(Bucket=args.bucket, Key=f"{key_prefix}/bench_worker.py",
                  Body=worker_path.read_bytes())
    s3.put_object(Bucket=args.bucket, Key=f"{key_prefix}/config.json",
                  Body=json.dumps(config, indent=2).encode())
    log(f"S3 업로드 완료: s3://{args.bucket}/{key_prefix}/")

    # 2) 네트워크/권한 준비
    if args.subnet_id:
        subnet_id = args.subnet_id
        vpc_id = ec2.describe_subnets(SubnetIds=[subnet_id])["Subnets"][0]["VpcId"]
    else:
        subnet_id, vpc_id = default_subnet(sess)
    sg_id = args.security_group_id or ensure_security_group(sess, vpc_id)
    role_name = ensure_iam_role(sess, args.bucket, args.prefix) if args.create_iam else args.iam_role
    ami_id = args.ami_id or resolve_ami(sess, args.ami_ssm_param)

    user_data = USER_DATA_TEMPLATE.format(
        region=sess.region_name,
        bucket=args.bucket,
        key_prefix=key_prefix,
        run_id=run_id,
        watchdog_sec=int(args.max_runtime_min * 60) + 900,  # 워커 자체 워치독보다 15분 뒤
        swap_gb=args.swap_gb,
    )

    params: dict = {
        "ImageId": ami_id,
        "InstanceType": args.instance_type,
        "MinCount": 1,
        "MaxCount": 1,
        "UserData": user_data,
        "IamInstanceProfile": {"Name": role_name},
        "InstanceInitiatedShutdownBehavior": "terminate",  # shutdown -h now → 즉시 terminate
        "MetadataOptions": {"HttpTokens": "required", "HttpPutResponseHopLimit": 2},
        "BlockDeviceMappings": [{
            "DeviceName": "/dev/sda1",
            "Ebs": {"VolumeSize": args.volume_size, "VolumeType": "gp3",
                    "DeleteOnTermination": True, "Encrypted": True},
        }],
        "NetworkInterfaces": [{
            "DeviceIndex": 0,
            "SubnetId": subnet_id,
            "Groups": [sg_id],
            "AssociatePublicIpAddress": True,  # HF/PyPI 다운로드용 아웃바운드
            "DeleteOnTermination": True,
        }],
        "TagSpecifications": [{
            "ResourceType": "instance",
            "Tags": [
                {"Key": "Name", "Value": f"llm-quant-bench-{run_id}"},
                {"Key": "Project", "Value": TAG_PROJECT},
                {"Key": "RunId", "Value": run_id},
            ],
        }],
    }
    if args.key_name:
        params["KeyName"] = args.key_name
    if args.spot:
        params["InstanceMarketOptions"] = {
            "MarketType": "spot",
            "SpotOptions": {
                "SpotInstanceType": "one-time",
                "InstanceInterruptionBehavior": "terminate",
            },
        }
        if args.max_spot_price:
            params["InstanceMarketOptions"]["SpotOptions"]["MaxPrice"] = str(args.max_spot_price)

    resp = ec2.run_instances(**params)
    instance_id = resp["Instances"][0]["InstanceId"]

    log(f"인스턴스 기동: {instance_id} ({'spot' if args.spot else 'on-demand'}, {args.instance_type})")
    log(f"run-id: {run_id}")
    print()
    print("다음 명령으로 진행 상황을 확인하세요:")
    print(f"  python {Path(__file__).name} status  --bucket {args.bucket} --run-id {run_id}")
    print(f"  python {Path(__file__).name} collect --bucket {args.bucket} --run-id {run_id}")
    print(f"  python {Path(__file__).name} terminate --run-id {run_id}   # 비상 종료")


def cmd_status(args: argparse.Namespace) -> None:
    sess = session_for(args)
    ec2, s3 = sess.client("ec2"), sess.client("s3")
    key_prefix = s3_prefix(args, args.run_id)

    reservations = ec2.describe_instances(Filters=[
        {"Name": "tag:RunId", "Values": [args.run_id]},
    ])["Reservations"]
    instances = [i for r in reservations for i in r["Instances"]]
    if not instances:
        print("해당 run-id의 인스턴스를 찾을 수 없습니다(이미 종료되어 기록이 만료됐을 수 있음).")
    for inst in instances:
        print(f"인스턴스 {inst['InstanceId']}: {inst['State']['Name']} "
              f"({inst.get('InstanceLifecycle', 'on-demand')}, {inst['InstanceType']})")

    try:
        body = s3.get_object(Bucket=args.bucket, Key=f"{key_prefix}/status.json")["Body"].read()
        status = json.loads(body)
        print("\n진행 상황:")
        print(f"  단계      : {status.get('stage')}")
        print(f"  현재 모델 : {status.get('current_model')}")
        print(f"  완료 벤치 : {status.get('completed')} / {status.get('total')}")
        print(f"  갱신 시각 : {status.get('updated_at')}")
        if status.get("message"):
            print(f"  메시지    : {status['message']}")
    except ClientError:
        print("\n아직 status.json이 올라오지 않았습니다(부팅/설치 단계, 보통 10~20분 소요).")


def cmd_collect(args: argparse.Namespace) -> None:
    sess = session_for(args)
    s3 = sess.client("s3")
    key_prefix = s3_prefix(args, args.run_id)
    out_dir = Path(args.out_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    paginator = s3.get_paginator("list_objects_v2")
    count = 0
    for page in paginator.paginate(Bucket=args.bucket, Prefix=key_prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(key_prefix):].lstrip("/")
            dest = out_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(args.bucket, obj["Key"], str(dest))
            count += 1
            log(f"내려받음: {rel} ({obj['Size']:,} bytes)")

    if count == 0:
        print("수집할 객체가 없습니다. run-id와 버킷을 확인하세요.")
        return
    print(f"\n총 {count}개 파일 → {out_dir}")
    results = out_dir / "results" / "vllm_bench.json"
    if results.exists():
        print(f"차트 생성:  python plot_results.py --results {results}")


def cmd_terminate(args: argparse.Namespace) -> None:
    sess = session_for(args)
    ec2 = sess.client("ec2")
    reservations = ec2.describe_instances(Filters=[
        {"Name": "tag:RunId", "Values": [args.run_id]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]},
    ])["Reservations"]
    ids = [i["InstanceId"] for r in reservations for i in r["Instances"]]
    if not ids:
        print("종료할 인스턴스가 없습니다.")
        return
    ec2.terminate_instances(InstanceIds=ids)
    log(f"종료 요청: {', '.join(ids)}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # 모든 서브커맨드가 공유하는 옵션 (서브커맨드 뒤에 붙인다)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--region", default=os.environ.get("AWS_REGION", "ap-northeast-2"))
    common.add_argument("--profile", default=os.environ.get("AWS_PROFILE"))
    common.add_argument("--bucket", required=True, help="결과를 저장할 S3 버킷")
    common.add_argument("--prefix", default="llm-quant-bench", help="S3 키 프리픽스")

    sub = p.add_subparsers(dest="command", required=True)

    lp = sub.add_parser("launch", parents=[common],
                        help="스팟 인스턴스를 기동하고 벤치마크를 시작한다")
    lp.add_argument("--run-id", help="미지정 시 UTC 타임스탬프로 생성")
    lp.add_argument("--instance-type", default=DEFAULT_INSTANCE_TYPE)
    lp.add_argument("--volume-size", type=int, default=DEFAULT_VOLUME_SIZE_GB)
    lp.add_argument("--swap-gb", type=int, default=DEFAULT_SWAP_GB,
                    help="스왑 파일 크기(GB). 0이면 만들지 않는다")
    lp.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    lp.add_argument("--load-points", nargs="+",
                    default=[f"{c}:{n}" for c, n in DEFAULT_LOAD_POINTS],
                    help="'동시성:프롬프트수' 목록. 예: 1:10 10:10 100:100 300:300")
    lp.add_argument("--vllm-version", default=DEFAULT_VLLM_VERSION)
    lp.add_argument("--extra-serve-args", default="",
                    help="vllm serve에 덧붙일 인자. 예: '--max-model-len 8192 --kv-cache-dtype fp8'")
    lp.add_argument("--flashinfer-sampler", action="store_true",
                    help="FlashInfer 샘플러를 사용한다(첫 기동 시 커널 JIT 컴파일로 수 분 추가)")
    lp.add_argument("--env", nargs="+", default=[], metavar="KEY=VALUE",
                    help="서버/벤치 프로세스에 주입할 추가 환경변수")
    lp.add_argument("--serve-fallbacks", nargs="+", default=DEFAULT_SERVE_FALLBACKS,
                    help="기본 인자로 서버가 안 뜰 때 순서대로 재시도할 인자 조합")
    lp.add_argument("--no-serve-fallback", action="store_true",
                    help="폴백 없이 첫 시도 실패 시 바로 넘어간다")
    lp.add_argument("--max-runtime-min", type=int, default=DEFAULT_MAX_RUNTIME_MIN,
                    help="워치독 상한(분). 초과 시 무조건 인스턴스를 종료한다")
    lp.add_argument("--spot", action="store_true", default=True)
    lp.add_argument("--on-demand", dest="spot", action="store_false")
    lp.add_argument("--max-spot-price", type=float, help="스팟 상한가(USD/hr). 미지정 시 온디맨드가")
    lp.add_argument("--ami-id", help="직접 AMI 지정(미지정 시 DLAMI SSM 파라미터 조회)")
    lp.add_argument("--ami-ssm-param", default=DEFAULT_AMI_SSM_PARAM)
    lp.add_argument("--subnet-id")
    lp.add_argument("--security-group-id")
    lp.add_argument("--key-name", help="SSH 접속이 필요할 때만 지정(기본은 SSM 세션 매니저 사용)")
    lp.add_argument("--iam-role", default=ROLE_NAME, help="기존 인스턴스 프로파일 이름")
    lp.add_argument("--create-iam", action="store_true", help="역할/프로파일을 자동 생성한다")
    lp.add_argument("--hf-token-ssm-param", help="게이트된 모델용 HF 토큰이 담긴 SSM 파라미터 이름")
    lp.add_argument("--no-shutdown", action="store_true",
                    help="벤치 종료 후에도 인스턴스를 남긴다(디버깅용, 과금 주의)")
    lp.add_argument("--dry-run", action="store_true")
    lp.set_defaults(func=cmd_launch)

    sp = sub.add_parser("status", parents=[common], help="진행 상황 조회")
    sp.add_argument("--run-id", required=True)
    sp.set_defaults(func=cmd_status)

    cp = sub.add_parser("collect", parents=[common], help="결과를 로컬로 내려받는다")
    cp.add_argument("--run-id", required=True)
    cp.add_argument("--out-dir", default="./results")
    cp.set_defaults(func=cmd_collect)

    tp = sub.add_parser("terminate", parents=[common], help="인스턴스 즉시 종료")
    tp.add_argument("--run-id", required=True)
    tp.set_defaults(func=cmd_terminate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
