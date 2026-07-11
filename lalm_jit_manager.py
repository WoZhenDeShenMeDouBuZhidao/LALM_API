import uuid
import getpass
import psutil
import asyncio
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


# =========================
# Basic config
# =========================

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = int(os.environ.get("LALM_BACKEND_PORT", "8101"))

# JIT manager 對外 port 建議用 8000，不要跟 backend 8101 衝突
MANAGER_API_KEY = os.environ.get("LALM_API_KEY", "xuejiang")
BACKEND_API_KEY = os.environ.get("LALM_BACKEND_API_KEY", MANAGER_API_KEY)

REQUIRE_MANAGER_AUTH = os.environ.get("LALM_REQUIRE_AUTH", "1") == "1"

LOG_DIR = Path(os.environ.get("LALM_MANAGER_LOG_DIR", "logs/lalm_jit_manager"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

STARTUP_TIMEOUT_SEC = int(os.environ.get("LALM_STARTUP_TIMEOUT_SEC", "600"))
GRACEFUL_SHUTDOWN_SEC = int(os.environ.get("LALM_GRACEFUL_SHUTDOWN_SEC", "5"))
POST_UNLOAD_SLEEP_SEC = float(os.environ.get("LALM_POST_UNLOAD_SLEEP_SEC", "5"))

# idle 幾秒後自動 unload；設成 0 可關閉
IDLE_UNLOAD_SEC = int(os.environ.get("LALM_IDLE_UNLOAD_SEC", "600"))

# 新 model 來時，如果舊 model 還在 inference：
# 0 = 無限等待；>0 = 最多等待 N 秒，超過就回 409
SWITCH_WAIT_TIMEOUT_SEC = int(os.environ.get("LALM_SWITCH_WAIT_TIMEOUT_SEC", "0"))

# 如果想做啟動前 VRAM guard，可以在 ModelSpec.required_free_vram_gb 填值。
# 目前先預設 0，代表不啟用，因為你已經確認 command 都能跑。
ENABLE_VRAM_PREFLIGHT = os.environ.get("LALM_ENABLE_VRAM_PREFLIGHT", "0") == "1"


def one_line(command: str) -> str:
    command = re.sub(r"\\\s*\n", " ", command.strip())
    return " ".join(command.strip().split())


def replace_option_value(command: str, option: str, value: str | int) -> str:
    pattern = re.compile(
        rf"(?<!\S){re.escape(option)}(?P<space>\s+)(?P<value>'[^']*'|\"[^\"]*\"|\S+)"
    )
    if not pattern.search(command):
        return command
    return pattern.sub(
        lambda match: f"{option}{match.group('space')}{shlex.quote(str(value))}",
        command,
        count=1,
    )


SERVE_CMD_PATH = Path(
    os.environ.get(
        "LALM_SERVE_CMD_PATH",
        str(Path(__file__).resolve().with_name("serve_cmd.md")),
    )
)
SERVE_CMD_BLOCK_RE = re.compile(
    r"^### `([^`]+)`\s*\n```bash\n(.*?)\n```",
    re.MULTILINE | re.DOTALL,
)


@dataclass
class ModelSpec:
    served_model: str
    command: str

    # optional VRAM guard
    required_free_vram_gb: float = 0.0

    # per-model startup timeout
    startup_timeout_sec: int = STARTUP_TIMEOUT_SEC


# =========================
# Model registry
# =========================

def render_command(command: str) -> str:
    command = one_line(command)
    command = replace_option_value(command, "--api-key", BACKEND_API_KEY)
    command = replace_option_value(command, "--port", BACKEND_PORT)
    return command


def validate_model_spec(spec: ModelSpec) -> None:
    tokens = shlex.split(spec.command)

    if "--served-model-name" in tokens:
        index = tokens.index("--served-model-name")
        if index + 1 >= len(tokens):
            raise ValueError(f"{spec.served_model}: missing --served-model-name value")
        actual = tokens[index + 1]
        if actual != spec.served_model:
            raise ValueError(
                f"{spec.served_model}: markdown heading does not match "
                f"--served-model-name {actual}"
            )

    if "LALM.moss" in tokens and "--model-size" in tokens:
        index = tokens.index("--model-size")
        if index + 1 >= len(tokens):
            raise ValueError(f"{spec.served_model}: missing --model-size value")
        expected = f"moss-audio-{tokens[index + 1]}-instruct"
        if spec.served_model != expected:
            raise ValueError(
                f"{spec.served_model}: markdown heading does not match "
                f"MOSS model name {expected}"
            )


def load_model_specs(path: Path = SERVE_CMD_PATH) -> List[ModelSpec]:
    text = path.read_text(encoding="utf-8")
    specs = []
    seen = set()

    for match in SERVE_CMD_BLOCK_RE.finditer(text):
        served_model = match.group(1).strip()
        command = render_command(match.group(2))

        if not served_model:
            raise ValueError(f"{path}: empty model heading")
        if served_model in seen:
            raise ValueError(f"{path}: duplicate model heading {served_model}")

        spec = ModelSpec(served_model=served_model, command=command)
        validate_model_spec(spec)
        specs.append(spec)
        seen.add(served_model)

    if not specs:
        raise ValueError(f"{path}: no model command blocks found")

    return specs


MODEL_LIST: List[ModelSpec] = load_model_specs()

MODEL_SPECS: Dict[str, ModelSpec] = {m.served_model: m for m in MODEL_LIST}


# =========================
# Runtime state
# =========================

@dataclass
class RuntimeState:
    current_model: Optional[str] = None
    loading_model: Optional[str] = None
    process: Optional[subprocess.Popen] = None
    active_requests: int = 0
    last_used: float = 0.0

    # 用來辨識這次 backend launch 產生的所有 child / orphan process
    manager_token: Optional[str] = None


state = RuntimeState()
state_lock = asyncio.Lock()
state_cond = asyncio.Condition(state_lock)

app = FastAPI(title="LALM JIT Manager")


# =========================
# Utility
# =========================

def resolve_model_name(model_name: str) -> Optional[str]:
    if not isinstance(model_name, str):
        return None
    if model_name not in MODEL_SPECS:
        return None
    return model_name


def is_process_alive(proc: Optional[subprocess.Popen]) -> bool:
    return proc is not None and proc.poll() is None


def is_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def wait_port_closed(host: str, port: int, timeout_sec: int = 60) -> bool:
    start = time.time()
    while time.time() - start < timeout_sec:
        if not is_port_open(host, port):
            return True
        await asyncio.sleep(1)
    return False


def log_path_for(model_name: str) -> Path:
    safe = model_name.replace("/", "_").replace(" ", "_")
    return LOG_DIR / f"{safe}.log"


def tail_file(path: Path, max_bytes: int = 8000) -> str:
    if not path.exists():
        return ""

    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes), os.SEEK_SET)
        data = f.read()

    return data.decode("utf-8", errors="replace")


def make_error(
    status_code: int,
    error_type: str,
    message: str,
    **extra: Any,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "type": error_type,
                "message": message,
                **extra,
            }
        },
    )


def check_manager_auth(request: Request) -> Optional[JSONResponse]:
    if not REQUIRE_MANAGER_AUTH:
        return None

    auth = request.headers.get("authorization", "")
    expected = f"Bearer {MANAGER_API_KEY}"

    if auth != expected:
        return make_error(
            401,
            "unauthorized",
            "Invalid or missing API key for LALM JIT Manager.",
        )

    return None


def get_free_vram_gb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        values_mb = []
        for line in out.splitlines():
            line = line.strip()
            if line:
                values_mb.append(float(line))
        if not values_mb:
            return None
        return sum(values_mb) / 1024.0
    except Exception:
        return None


async def wait_backend_ready(spec: ModelSpec, proc: subprocess.Popen) -> None:
    start = time.time()
    health_url = f"http://{BACKEND_HOST}:{BACKEND_PORT}/health"
    models_url = f"http://{BACKEND_HOST}:{BACKEND_PORT}/v1/models"

    headers = {"Authorization": f"Bearer {BACKEND_API_KEY}"}

    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.time() - start < spec.startup_timeout_sec:
            code = proc.poll()
            if code is not None:
                log_tail = tail_file(log_path_for(spec.served_model))
                raise RuntimeError(
                    f"backend process exited during startup, returncode={code}\n\n"
                    f"===== log tail =====\n{log_tail}"
                )

            if is_port_open(BACKEND_HOST, BACKEND_PORT):
                # vLLM usually has /health.
                try:
                    r = await client.get(health_url, headers=headers)
                    # 200: ready
                    # 404/401/403/405: server is up but endpoint may not exist / auth route differs
                    # 5xx: likely not ready
                    if r.status_code < 500 and r.status_code != 503:
                        return
                except Exception:
                    pass

                # fallback: OpenAI-compatible /v1/models
                try:
                    r = await client.get(models_url, headers=headers)
                    if r.status_code < 500 and r.status_code != 503:
                        return
                except Exception:
                    pass

            await asyncio.sleep(2)

    log_tail = tail_file(log_path_for(spec.served_model))
    raise TimeoutError(
        f"Timed out waiting for backend model {spec.served_model}.\n\n"
        f"===== log tail =====\n{log_tail}"
    )


async def terminate_current_process(reason: str = "switch") -> None:
    proc = state.process
    token = state.manager_token

    root_pid = proc.pid if is_process_alive(proc) else None

    print(
        f"[manager] terminating backend, reason={reason}, "
        f"root_pid={root_pid}, token={token}"
    )

    candidate_pids = set()

    if root_pid is not None:
        candidate_pids.add(root_pid)
        candidate_pids.update(get_descendant_pids(root_pid))

    # port 和 GPU 上可能有 orphan process
    candidate_pids.update(get_port_pids(BACKEND_PORT))

    for pid in get_gpu_pids():
        if proc_has_manager_token(pid, token):
            candidate_pids.add(pid)

    print(f"[manager] candidate pids before terminate: {sorted(candidate_pids)}")

    # 1. 先 SIGTERM process group
    if root_pid is not None:
        try:
            pgid = os.getpgid(root_pid)
            print(f"[manager] SIGTERM process group pgid={pgid}")
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception as e:
            print(f"[manager] SIGTERM process group failed: {e}")

    # 2. SIGTERM all token processes / port processes / GPU token processes
    killed_term = []
    killed_term += kill_token_processes(token, sig=signal.SIGTERM)
    killed_term += kill_backend_port_processes(token, sig=signal.SIGTERM)
    killed_term += kill_gpu_token_processes(token, sig=signal.SIGTERM)

    candidate_pids.update(killed_term)

    gone = await wait_pids_gone(list(candidate_pids), timeout_sec=GRACEFUL_SHUTDOWN_SEC)

    # 3. 還沒死就 SIGKILL
    if not gone:
        print("[manager] graceful shutdown timeout; escalating to SIGKILL")

        # process group SIGKILL
        if root_pid is not None and psutil.pid_exists(root_pid):
            try:
                pgid = os.getpgid(root_pid)
                print(f"[manager] SIGKILL process group pgid={pgid}")
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as e:
                print(f"[manager] SIGKILL process group failed: {e}")

        killed_kill = []
        killed_kill += kill_token_processes(token, sig=signal.SIGKILL)
        killed_kill += kill_backend_port_processes(token, sig=signal.SIGKILL)
        killed_kill += kill_gpu_token_processes(token, sig=signal.SIGKILL)

        candidate_pids.update(killed_kill)

        await wait_pids_gone(list(candidate_pids), timeout_sec=20)

    # 4. 最後確認 GPU 上是否還有 token process
    remaining_gpu = [
        pid for pid in get_gpu_pids()
        if proc_has_manager_token(pid, token)
    ]

    if remaining_gpu:
        print(f"[manager] warning: GPU token processes still alive: {remaining_gpu}")
        for pid in remaining_gpu:
            print(f"[manager] force SIGKILL remaining GPU pid: {safe_proc_info(pid)}")
            terminate_pid(pid, sig=signal.SIGKILL)
        await wait_pids_gone(remaining_gpu, timeout_sec=10)

    # 5. 等 port 釋放
    closed = await wait_port_closed(BACKEND_HOST, BACKEND_PORT, timeout_sec=60)
    if not closed:
        print(f"[manager] warning: backend port {BACKEND_PORT} is still open")

        # 再做一次 port token kill
        kill_backend_port_processes(token, sig=signal.SIGKILL)
        await wait_port_closed(BACKEND_HOST, BACKEND_PORT, timeout_sec=10)

    if POST_UNLOAD_SLEEP_SEC > 0:
        await asyncio.sleep(POST_UNLOAD_SLEEP_SEC)

    state.process = None
    state.manager_token = None


async def switch_to_model(model_name: str) -> Optional[JSONResponse]:
    spec = MODEL_SPECS[model_name]

    await terminate_current_process(reason=f"switch_to_{model_name}")
    state.current_model = None

    if is_port_open(BACKEND_HOST, BACKEND_PORT):
        return make_error(
            503,
            "backend_port_busy",
            f"Backend port {BACKEND_PORT} is still occupied after unloading old model.",
            model=model_name,
            backend_port=BACKEND_PORT,
        )

    if ENABLE_VRAM_PREFLIGHT and spec.required_free_vram_gb > 0:
        free_gb = get_free_vram_gb()
        if free_gb is not None and free_gb < spec.required_free_vram_gb:
            return make_error(
                507,
                "insufficient_gpu_memory",
                (
                    f"Not enough free VRAM to load {spec.served_model}. "
                    f"Required ~{spec.required_free_vram_gb:.1f} GB, "
                    f"available ~{free_gb:.1f} GB."
                ),
                model=spec.served_model,
                required_free_vram_gb=spec.required_free_vram_gb,
                free_vram_gb=free_gb,
            )

    log_path = log_path_for(model_name)
    print(f"[manager] launching model={model_name}")
    print(f"[manager] command: {spec.command}")
    print(f"[manager] log: {log_path}")

    log_f = log_path.open("ab", buffering=0)

    manager_token = uuid.uuid4().hex
    backend_env = os.environ.copy()
    backend_env["LALM_MANAGER_TOKEN"] = manager_token

    # 建議：vLLM multiprocessing 用 spawn，對 CUDA 子程序比較穩
    backend_env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    try:
        proc = subprocess.Popen(
            spec.command,
            shell=True,
            executable="/bin/bash",
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=backend_env,
        )
    finally:
        log_f.close()

    state.process = proc
    state.manager_token = manager_token

    try:
        await wait_backend_ready(spec, proc)
    except Exception as e:
        if is_process_alive(proc):
            await terminate_current_process(reason=f"startup_failed_{model_name}")

        return make_error(
            503,
            "model_load_failed",
            str(e),
            model=spec.served_model,
            log_path=str(log_path),
            log_tail=tail_file(log_path),
        )

    print(f"[manager] model ready: {spec.served_model}")
    return None


async def wait_for_no_active_requests_locked() -> bool:
    if SWITCH_WAIT_TIMEOUT_SEC <= 0:
        while state.active_requests > 0:
            await state_cond.wait()
        return True

    deadline = time.time() + SWITCH_WAIT_TIMEOUT_SEC

    while state.active_requests > 0:
        remain = deadline - time.time()
        if remain <= 0:
            return False
        try:
            await asyncio.wait_for(state_cond.wait(), timeout=remain)
        except asyncio.TimeoutError:
            return False

    return True


async def acquire_model_for_request(model_name: str) -> Optional[JSONResponse]:
    while True:
        async with state_cond:
            while state.loading_model is not None:
                await state_cond.wait()

            current_alive = is_process_alive(state.process)

            if state.current_model == model_name and current_alive:
                state.active_requests += 1
                state.last_used = time.time()
                return None

            if state.active_requests > 0:
                ok = await wait_for_no_active_requests_locked()
                if not ok:
                    return make_error(
                        409,
                        "backend_busy",
                        (
                            "Another request is still running on the current model. "
                            "Switching model would kill the active request, so the switch was rejected."
                        ),
                        requested_model=model_name,
                        current_model=state.current_model,
                        active_requests=state.active_requests,
                    )
                continue

            state.loading_model = model_name
            break

    error = await switch_to_model(model_name)

    async with state_cond:
        state.loading_model = None

        if error is None:
            state.current_model = model_name
            state.active_requests += 1
            state.last_used = time.time()
        else:
            state.current_model = None

        state_cond.notify_all()

    return error


async def release_model_request() -> None:
    async with state_cond:
        state.active_requests = max(0, state.active_requests - 1)
        state.last_used = time.time()
        state_cond.notify_all()


def get_proc_env(pid: int) -> Dict[str, str]:
    """
    Read /proc/<pid>/environ.
    Works on Linux. If permission denied or process exited, return {}.
    """
    env = {}
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
        for item in raw.split(b"\x00"):
            if not item or b"=" not in item:
                continue
            k, v = item.split(b"=", 1)
            env[k.decode(errors="ignore")] = v.decode(errors="ignore")
    except Exception:
        pass
    return env


def proc_has_manager_token(pid: int, token: Optional[str]) -> bool:
    if not token:
        return False
    env = get_proc_env(pid)
    return env.get("LALM_MANAGER_TOKEN") == token


def safe_proc_info(pid: int) -> str:
    try:
        p = psutil.Process(pid)
        return f"pid={pid}, name={p.name()}, cmdline={' '.join(p.cmdline())}"
    except Exception:
        return f"pid={pid}"


def get_descendant_pids(root_pid: int) -> List[int]:
    try:
        parent = psutil.Process(root_pid)
        children = parent.children(recursive=True)
        return [p.pid for p in children]
    except Exception:
        return []


def get_port_pids(port: int) -> List[int]:
    """
    Return PIDs listening/using TCP port.
    """
    pids = set()

    try:
        for c in psutil.net_connections(kind="inet"):
            if c.laddr and c.laddr.port == port and c.pid:
                pids.add(c.pid)
    except Exception:
        pass

    return sorted(pids)


def get_gpu_pids() -> List[int]:
    """
    Query nvidia-smi compute processes.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        pids = []
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit():
                pids.append(int(line))
        return sorted(set(pids))
    except Exception:
        return []


async def wait_pids_gone(pids: List[int], timeout_sec: int = 20) -> bool:
    deadline = time.time() + timeout_sec
    pids = list(set(pids))

    while time.time() < deadline:
        alive = []
        for pid in pids:
            if psutil.pid_exists(pid):
                alive.append(pid)

        if not alive:
            return True

        await asyncio.sleep(0.5)

    return False


def terminate_pid(pid: int, sig=signal.SIGTERM):
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        print(f"[manager] permission denied killing {safe_proc_info(pid)}")
    except Exception as e:
        print(f"[manager] failed killing {safe_proc_info(pid)}: {e}")


def kill_token_processes(token: Optional[str], sig=signal.SIGTERM) -> List[int]:
    """
    Kill all processes owned by current user that inherited LALM_MANAGER_TOKEN.
    """
    if not token:
        return []

    current_user = getpass.getuser()
    killed = []

    for p in psutil.process_iter(["pid", "username"]):
        pid = p.info["pid"]

        try:
            if p.info.get("username") != current_user:
                continue
        except Exception:
            continue

        if proc_has_manager_token(pid, token):
            print(f"[manager] killing token process: {safe_proc_info(pid)}")
            terminate_pid(pid, sig=sig)
            killed.append(pid)

    return killed


def kill_backend_port_processes(token: Optional[str], sig=signal.SIGTERM) -> List[int]:
    """
    Kill processes using BACKEND_PORT only if they have our token.
    This avoids killing unrelated services on the same machine.
    """
    killed = []

    for pid in get_port_pids(BACKEND_PORT):
        if proc_has_manager_token(pid, token):
            print(f"[manager] killing backend port process: {safe_proc_info(pid)}")
            terminate_pid(pid, sig=sig)
            killed.append(pid)
        else:
            print(
                f"[manager] port {BACKEND_PORT} occupied by non-managed process, skip: "
                f"{safe_proc_info(pid)}"
            )

    return killed


def kill_gpu_token_processes(token: Optional[str], sig=signal.SIGTERM) -> List[int]:
    """
    Kill GPU processes only if they have our manager token.
    """
    killed = []

    for pid in get_gpu_pids():
        if proc_has_manager_token(pid, token):
            print(f"[manager] killing GPU token process: {safe_proc_info(pid)}")
            terminate_pid(pid, sig=sig)
            killed.append(pid)
        else:
            # 不要誤殺其他實驗
            pass

    return killed


# =========================
# API routes
# =========================

@app.get("/v1/models")
async def list_openai_models(request: Request):
    auth_error = check_manager_auth(request)
    if auth_error is not None:
        return auth_error

    async with state_cond:
        current_model = state.current_model
        loading_model = state.loading_model
        active_requests = state.active_requests

    return {
        "object": "list",
        "data": [
            {
                "id": spec.served_model,
                "object": "model",
                "owned_by": "local-lalm-jit-manager",
                "loaded": spec.served_model == current_model and is_process_alive(state.process),
                "loading": spec.served_model == loading_model,
                "active_requests": active_requests if spec.served_model == current_model else 0,
            }
            for spec in MODEL_LIST
        ],
    }


@app.api_route("/v1/{path:path}", methods=["POST"])
async def proxy_openai_post(path: str, request: Request):
    auth_error = check_manager_auth(request)
    if auth_error is not None:
        return auth_error

    try:
        body: Dict[str, Any] = await request.json()
    except Exception:
        return make_error(400, "bad_request", "Request body must be valid JSON.")

    requested_model = body.get("model")
    model_name = resolve_model_name(requested_model)

    if model_name is None:
        return make_error(
            404,
            "model_not_found",
            f"Unknown model: {requested_model}",
            requested_model=requested_model,
            available_models=[spec.served_model for spec in MODEL_LIST],
        )

    spec = MODEL_SPECS[model_name]

    acquire_error = await acquire_model_for_request(model_name)
    if acquire_error is not None:
        return acquire_error

    # Forward 時一律換成 backend 真正 served-model-name
    body["model"] = spec.served_model

    target_url = f"http://{BACKEND_HOST}:{BACKEND_PORT}/v1/{path}"
    headers = {
        "Authorization": f"Bearer {BACKEND_API_KEY}",
        "Content-Type": "application/json",
    }

    is_stream = bool(body.get("stream", False))

    if not is_stream:
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                upstream = await client.post(target_url, json=body, headers=headers)
                content_type = upstream.headers.get("content-type", "application/json")
                return Response(
                    content=upstream.content,
                    status_code=upstream.status_code,
                    media_type=content_type,
                )
        except Exception as e:
            return make_error(
                502,
                "backend_proxy_failed",
                str(e),
                model=spec.served_model,
                target_url=target_url,
            )
        finally:
            await release_model_request()

    async def stream_generator():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST",
                    target_url,
                    json=body,
                    headers=headers,
                ) as upstream:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
        except Exception as e:
            payload = {
                "error": {
                    "type": "backend_stream_failed",
                    "message": str(e),
                    "model": spec.served_model,
                }
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        finally:
            await release_model_request()

    return StreamingResponse(stream_generator(), media_type="text/event-stream")


@app.get("/manager/status")
async def manager_status():
    async with state_cond:
        current_model = state.current_model
        loading_model = state.loading_model
        active_requests = state.active_requests
        last_used = state.last_used
        alive = is_process_alive(state.process)
        pid = state.process.pid if alive and state.process is not None else None
        token = state.manager_token

    gpu_token_pids = [
        pid for pid in get_gpu_pids()
        if proc_has_manager_token(pid, token)
    ]

    return {
        "current_model": current_model,
        "loading_model": loading_model,
        "active_requests": active_requests,
        "process_alive": alive,
        "pid": pid,
        "manager_token": token,
        "backend": f"http://{BACKEND_HOST}:{BACKEND_PORT}",
        "backend_port_open": is_port_open(BACKEND_HOST, BACKEND_PORT),
        "backend_port_pids": get_port_pids(BACKEND_PORT),
        "gpu_token_pids": gpu_token_pids,
        "free_vram_gb": get_free_vram_gb(),
        "last_used": last_used,
        "idle_seconds": time.time() - last_used if last_used else None,
        "idle_unload_sec": IDLE_UNLOAD_SEC,
    }


@app.post("/manager/load/{model_name:path}")
async def manager_load(model_name: str):
    resolved_model = resolve_model_name(model_name)
    if resolved_model is None:
        return make_error(
            404,
            "model_not_found",
            f"Unknown model: {model_name}",
            available_models=[spec.served_model for spec in MODEL_LIST],
        )

    error = await acquire_model_for_request(resolved_model)
    if error is not None:
        return error

    await release_model_request()

    return {
        "ok": True,
        "loaded": resolved_model,
    }


@app.post("/manager/unload")
async def manager_unload():
    async with state_cond:
        while state.loading_model is not None:
            await state_cond.wait()

        if state.active_requests > 0:
            return make_error(
                409,
                "backend_busy",
                "Cannot unload while requests are still running.",
                active_requests=state.active_requests,
                current_model=state.current_model,
            )

        if not is_process_alive(state.process):
            state.current_model = None
            state.process = None
            return {"ok": True, "message": "No active backend process."}

        state.loading_model = "__manual_unload__"

    await terminate_current_process(reason="manual_unload")

    async with state_cond:
        state.current_model = None
        state.loading_model = None
        state_cond.notify_all()

    return {"ok": True, "message": "Backend unloaded."}


@app.get("/manager/logs/{model_name:path}")
async def manager_logs(model_name: str, max_bytes: int = 12000):
    resolved_model = resolve_model_name(model_name)
    if resolved_model is None:
        return make_error(404, "model_not_found", f"Unknown model: {model_name}")

    path = log_path_for(resolved_model)
    return Response(
        content=tail_file(path, max_bytes=max_bytes),
        media_type="text/plain",
    )


# =========================
# Idle unload loop
# =========================

async def idle_unload_loop():
    if IDLE_UNLOAD_SEC <= 0:
        return

    while True:
        await asyncio.sleep(10)

        should_unload = False

        async with state_cond:
            if (
                state.loading_model is None
                and state.current_model is not None
                and is_process_alive(state.process)
                and state.active_requests == 0
                and state.last_used > 0
            ):
                idle = time.time() - state.last_used
                if idle >= IDLE_UNLOAD_SEC:
                    state.loading_model = "__idle_unload__"
                    should_unload = True

        if should_unload:
            print(f"[manager] idle unload after {IDLE_UNLOAD_SEC} sec")
            await terminate_current_process(reason="idle_unload")

            async with state_cond:
                state.current_model = None
                state.loading_model = None
                state_cond.notify_all()


@app.on_event("startup")
async def startup_event():
    print("[manager] LALM JIT Manager started")
    print(f"[manager] backend port: {BACKEND_PORT}")
    print(f"[manager] idle unload sec: {IDLE_UNLOAD_SEC}")
    print(f"[manager] available models: {[m.served_model for m in MODEL_LIST]}")
    asyncio.create_task(idle_unload_loop())


@app.on_event("shutdown")
async def shutdown_event():
    async with state_cond:
        if not is_process_alive(state.process):
            state.process = None
            state.current_model = None
            state.loading_model = None
            state.manager_token = None
            state_cond.notify_all()
            return
        state.loading_model = "__shutdown__"
        state_cond.notify_all()

    try:
        await terminate_current_process(reason="manager_shutdown")
    finally:
        async with state_cond:
            state.current_model = None
            state.loading_model = None
            state_cond.notify_all()
