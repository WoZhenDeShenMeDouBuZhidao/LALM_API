import asyncio
import getpass
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import psutil
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = int(os.environ.get("LALM_ATTENTION_BACKEND_PORT", "8201"))

MANAGER_API_KEY = os.environ.get("LALM_API_KEY", "xuejiang")
BACKEND_API_KEY = os.environ.get("LALM_ATTENTION_BACKEND_API_KEY", MANAGER_API_KEY)
REQUIRE_MANAGER_AUTH = os.environ.get("LALM_REQUIRE_AUTH", "1") == "1"

LOG_DIR = Path(os.environ.get("LALM_ATTENTION_MANAGER_LOG_DIR", "logs/attention_jit_manager"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

STARTUP_TIMEOUT_SEC = int(os.environ.get("LALM_ATTENTION_STARTUP_TIMEOUT_SEC", "900"))
GRACEFUL_SHUTDOWN_SEC = int(os.environ.get("LALM_ATTENTION_GRACEFUL_SHUTDOWN_SEC", "5"))
POST_UNLOAD_SLEEP_SEC = float(os.environ.get("LALM_ATTENTION_POST_UNLOAD_SLEEP_SEC", "3"))
IDLE_UNLOAD_SEC = int(os.environ.get("LALM_ATTENTION_IDLE_UNLOAD_SEC", "600"))
SWITCH_WAIT_TIMEOUT_SEC = int(os.environ.get("LALM_ATTENTION_SWITCH_WAIT_TIMEOUT_SEC", "0"))

SERVE_CMD_PATH = Path(
    os.environ.get(
        "LALM_ATTENTION_SERVE_CMD_PATH",
        str(Path(__file__).resolve().with_name("attention_serve_cmd.md")),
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
    startup_timeout_sec: int = STARTUP_TIMEOUT_SEC


@dataclass
class RuntimeState:
    current_model: Optional[str] = None
    loading_model: Optional[str] = None
    process: Optional[subprocess.Popen] = None
    active_requests: int = 0
    last_used: float = 0.0
    manager_token: Optional[str] = None


def one_line(command: str) -> str:
    command = re.sub(r"\\\s*\n", " ", command.strip())
    return " ".join(command.strip().split())


def render_command(command: str) -> str:
    command = one_line(command)
    return command.replace("--api-key xuejiang", f"--api-key {shlex.quote(BACKEND_API_KEY)}")


def validate_model_spec(spec: ModelSpec) -> None:
    tokens = shlex.split(spec.command)
    if "--model-name" not in tokens:
        raise ValueError(f"{spec.served_model}: command must include --model-name")
    index = tokens.index("--model-name")
    if index + 1 >= len(tokens):
        raise ValueError(f"{spec.served_model}: missing --model-name value")
    actual = tokens[index + 1]
    if actual != spec.served_model:
        raise ValueError(
            f"{spec.served_model}: markdown heading does not match --model-name {actual}"
        )


def load_model_specs(path: Path = SERVE_CMD_PATH) -> List[ModelSpec]:
    text = path.read_text(encoding="utf-8")
    specs = []
    seen = set()
    for match in SERVE_CMD_BLOCK_RE.finditer(text):
        model_name = match.group(1).strip()
        if model_name in seen:
            raise ValueError(f"{path}: duplicate model heading {model_name}")
        spec = ModelSpec(served_model=model_name, command=render_command(match.group(2)))
        validate_model_spec(spec)
        specs.append(spec)
        seen.add(model_name)
    if not specs:
        raise ValueError(f"{path}: no model command blocks found")
    return specs


MODEL_LIST = load_model_specs()
MODEL_SPECS: Dict[str, ModelSpec] = {spec.served_model: spec for spec in MODEL_LIST}

state = RuntimeState()
state_cond = asyncio.Condition()
app = FastAPI(title="LALM Attention JIT Manager")


def resolve_model_name(model_name: str) -> Optional[str]:
    if not isinstance(model_name, str):
        return None
    return model_name if model_name in MODEL_SPECS else None


def is_process_alive(proc: Optional[subprocess.Popen]) -> bool:
    return proc is not None and proc.poll() is None


def is_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def wait_port_closed(host: str, port: int, timeout_sec: int = 60) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if not is_port_open(host, port):
            return True
        await asyncio.sleep(1)
    return False


def log_path_for(model_name: str) -> Path:
    safe = model_name.replace("/", "_").replace(" ", "_")
    return LOG_DIR / f"{safe}.log"


def tail_file(path: Path, max_bytes: int = 12000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes), os.SEEK_SET)
        data = f.read()
    return data.decode("utf-8", errors="replace")


def make_error(status_code: int, error_type: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"type": error_type, "message": message, **extra}},
    )


def check_manager_auth(request: Request) -> Optional[JSONResponse]:
    if not REQUIRE_MANAGER_AUTH:
        return None
    if request.headers.get("authorization", "") != f"Bearer {MANAGER_API_KEY}":
        return make_error(401, "unauthorized", "Invalid or missing API key for LALM Attention JIT Manager.")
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
                for url in (health_url, models_url):
                    try:
                        response = await client.get(url, headers=headers)
                        if response.status_code < 500 and response.status_code != 503:
                            return
                    except Exception:
                        pass
            await asyncio.sleep(2)

    log_tail = tail_file(log_path_for(spec.served_model))
    raise TimeoutError(
        f"Timed out waiting for attention backend model {spec.served_model}.\n\n"
        f"===== log tail =====\n{log_tail}"
    )


def get_proc_env(pid: int) -> Dict[str, str]:
    env = {}
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
        for item in raw.split(b"\x00"):
            if item and b"=" in item:
                key, value = item.split(b"=", 1)
                env[key.decode(errors="ignore")] = value.decode(errors="ignore")
    except Exception:
        pass
    return env


def proc_has_manager_token(pid: int, token: Optional[str]) -> bool:
    if not token:
        return False
    return get_proc_env(pid).get("LALM_ATTENTION_MANAGER_TOKEN") == token


def get_port_pids(port: int) -> List[int]:
    pids = set()
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr and conn.laddr.port == port and conn.pid:
                pids.add(conn.pid)
    except Exception:
        pass
    return sorted(pids)


def get_descendant_pids(root_pid: int) -> List[int]:
    try:
        parent = psutil.Process(root_pid)
        return [child.pid for child in parent.children(recursive=True)]
    except Exception:
        return []


def safe_proc_info(pid: int) -> str:
    try:
        process = psutil.Process(pid)
        return f"pid={pid}, name={process.name()}, cmdline={' '.join(process.cmdline())}"
    except Exception:
        return f"pid={pid}"


def terminate_pid(pid: int, sig=signal.SIGTERM) -> None:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
    except Exception as exc:
        print(f"[attention-manager] failed killing {safe_proc_info(pid)}: {exc}")


def is_pid_active(pid: int) -> bool:
    try:
        process = psutil.Process(pid)
        return process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except Exception:
        return psutil.pid_exists(pid)


def kill_token_processes(token: Optional[str], sig=signal.SIGTERM) -> List[int]:
    if not token:
        return []
    current_user = getpass.getuser()
    killed = []
    for process in psutil.process_iter(["pid", "username"]):
        try:
            if process.info.get("username") != current_user:
                continue
            pid = process.info["pid"]
            if proc_has_manager_token(pid, token):
                print(f"[attention-manager] killing token process: {safe_proc_info(pid)}")
                terminate_pid(pid, sig=sig)
                killed.append(pid)
        except Exception:
            continue
    return killed


async def wait_pids_gone(pids: List[int], timeout_sec: int = 20) -> bool:
    deadline = time.time() + timeout_sec
    pids = sorted(set(pids))
    while time.time() < deadline:
        alive = [pid for pid in pids if is_pid_active(pid)]
        if not alive:
            return True
        await asyncio.sleep(0.5)
    return False


async def terminate_current_process(reason: str = "switch") -> None:
    proc = state.process
    if proc is not None:
        proc.poll()
    token = state.manager_token
    root_pid = proc.pid if is_process_alive(proc) else None

    print(f"[attention-manager] terminating backend, reason={reason}, root_pid={root_pid}, token={token}")
    candidate_pids = set()
    if root_pid is not None:
        candidate_pids.add(root_pid)
        candidate_pids.update(get_descendant_pids(root_pid))
    candidate_pids.update(pid for pid in get_port_pids(BACKEND_PORT) if proc_has_manager_token(pid, token))

    if root_pid is not None:
        try:
            os.killpg(os.getpgid(root_pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception as exc:
            print(f"[attention-manager] SIGTERM process group failed: {exc}")

    candidate_pids.update(kill_token_processes(token, sig=signal.SIGTERM))
    gone = await wait_pids_gone(list(candidate_pids), timeout_sec=GRACEFUL_SHUTDOWN_SEC)
    if not gone:
        print("[attention-manager] graceful shutdown timeout; escalating to SIGKILL")
        if root_pid is not None and psutil.pid_exists(root_pid):
            try:
                os.killpg(os.getpgid(root_pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as exc:
                print(f"[attention-manager] SIGKILL process group failed: {exc}")
        candidate_pids.update(kill_token_processes(token, sig=signal.SIGKILL))
        await wait_pids_gone(list(candidate_pids), timeout_sec=20)

    if proc is not None:
        proc.poll()
    await wait_port_closed(BACKEND_HOST, BACKEND_PORT, timeout_sec=60)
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
            f"Attention backend port {BACKEND_PORT} is still occupied after unloading old model.",
            model=model_name,
            backend_port=BACKEND_PORT,
        )

    log_path = log_path_for(model_name)
    print(f"[attention-manager] launching model={model_name}")
    print(f"[attention-manager] command: {spec.command}")
    print(f"[attention-manager] log: {log_path}")

    manager_token = uuid.uuid4().hex
    backend_env = os.environ.copy()
    backend_env["LALM_ATTENTION_MANAGER_TOKEN"] = manager_token
    backend_env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    log_f = log_path.open("ab", buffering=0)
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
    except Exception as exc:
        if is_process_alive(proc):
            await terminate_current_process(reason=f"startup_failed_{model_name}")
        return make_error(
            503,
            "model_load_failed",
            str(exc),
            model=spec.served_model,
            log_path=str(log_path),
            log_tail=tail_file(log_path),
        )

    print(f"[attention-manager] model ready: {spec.served_model}")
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

            if state.current_model == model_name and is_process_alive(state.process):
                state.active_requests += 1
                state.last_used = time.time()
                return None

            if state.active_requests > 0:
                ok = await wait_for_no_active_requests_locked()
                if not ok:
                    return make_error(
                        409,
                        "backend_busy",
                        "Another attention request is still running on the current model.",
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
                "owned_by": "local-lalm-attention-jit-manager",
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
        except Exception as exc:
            return make_error(
                502,
                "backend_proxy_failed",
                str(exc),
                model=spec.served_model,
                target_url=target_url,
            )
        finally:
            await release_model_request()

    async def stream_generator():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", target_url, json=body, headers=headers) as upstream:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
        except Exception as exc:
            payload = {
                "error": {
                    "type": "backend_stream_failed",
                    "message": str(exc),
                    "model": spec.served_model,
                }
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        finally:
            await release_model_request()

    return StreamingResponse(stream_generator(), media_type="text/event-stream")


@app.get("/v1/attention_tensors/{payload_id}")
async def proxy_attention_tensors(payload_id: str, request: Request):
    auth_error = check_manager_auth(request)
    if auth_error is not None:
        return auth_error

    async with state_cond:
        while state.loading_model is not None:
            await state_cond.wait()
        if not is_process_alive(state.process):
            return make_error(503, "backend_not_loaded", "No active attention backend process.")
        state.active_requests += 1
        state.last_used = time.time()

    target_url = f"http://{BACKEND_HOST}:{BACKEND_PORT}/v1/attention_tensors/{payload_id}"
    headers = {"Authorization": f"Bearer {BACKEND_API_KEY}"}
    client = httpx.AsyncClient(timeout=None)
    stream_cm = client.stream("GET", target_url, headers=headers)

    try:
        upstream = await stream_cm.__aenter__()
    except Exception as exc:
        await client.aclose()
        await release_model_request()
        return make_error(
            502,
            "backend_proxy_failed",
            str(exc),
            target_url=target_url,
        )

    async def tensor_stream():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await stream_cm.__aexit__(None, None, None)
            await client.aclose()
            await release_model_request()

    media_type = upstream.headers.get("content-type", "application/octet-stream")
    response_headers = {}
    content_length = upstream.headers.get("content-length")
    if content_length:
        response_headers["Content-Length"] = content_length
    cache_control = upstream.headers.get("cache-control")
    if cache_control:
        response_headers["Cache-Control"] = cache_control
    return StreamingResponse(
        tensor_stream(),
        status_code=upstream.status_code,
        media_type=media_type,
        headers=response_headers,
    )


@app.get("/manager/status")
async def manager_status():
    async with state_cond:
        current_model = state.current_model
        loading_model = state.loading_model
        active_requests = state.active_requests
        alive = is_process_alive(state.process)
        pid = state.process.pid if alive and state.process is not None else None
        last_used = state.last_used

    return {
        "current_model": current_model,
        "loading_model": loading_model,
        "active_requests": active_requests,
        "process_alive": alive,
        "pid": pid,
        "backend": f"http://{BACKEND_HOST}:{BACKEND_PORT}",
        "backend_port_open": is_port_open(BACKEND_HOST, BACKEND_PORT),
        "backend_port_pids": get_port_pids(BACKEND_PORT),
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
    return {"ok": True, "loaded": resolved_model}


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
            return {"ok": True, "message": "No active attention backend process."}
        state.loading_model = "__manual_unload__"

    try:
        await terminate_current_process(reason="manual_unload")
    finally:
        async with state_cond:
            state.current_model = None
            state.loading_model = None
            state_cond.notify_all()
    return {"ok": True, "message": "Attention backend unloaded."}


@app.get("/manager/logs/{model_name:path}")
async def manager_logs(model_name: str, max_bytes: int = 12000):
    resolved_model = resolve_model_name(model_name)
    if resolved_model is None:
        return make_error(404, "model_not_found", f"Unknown model: {model_name}")
    return Response(
        content=tail_file(log_path_for(resolved_model), max_bytes=max_bytes),
        media_type="text/plain",
    )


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
            print(f"[attention-manager] idle unload after {IDLE_UNLOAD_SEC} sec")
            try:
                await terminate_current_process(reason="idle_unload")
            finally:
                async with state_cond:
                    state.current_model = None
                    state.loading_model = None
                    state_cond.notify_all()


@app.on_event("startup")
async def startup_event():
    print("[attention-manager] LALM Attention JIT Manager started")
    print(f"[attention-manager] backend port: {BACKEND_PORT}")
    print(f"[attention-manager] idle unload sec: {IDLE_UNLOAD_SEC}")
    print(f"[attention-manager] available models: {[spec.served_model for spec in MODEL_LIST]}")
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
