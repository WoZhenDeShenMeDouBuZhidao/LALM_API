import os
import time
import uuid
import base64
import tempfile
import argparse
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from LALM.moss_src.src.audio_io import load_audio
from LALM.moss_src.src.modeling_moss_audio import MossAudioModel
from LALM.moss_src.src.processing_moss_audio import MossAudioProcessor


# =========================
# Config
# =========================

MODEL_PATHS = {
    "4b": "/home/user/model/OpenMOSS-Team/MOSS-Audio-4B-Instruct",
    "8b": "/home/user/model/OpenMOSS-Team/MOSS-Audio-8B-Instruct",
}

DEFAULT_MODEL_SIZE = os.getenv("MOSS_MODEL_SIZE", "8b").lower()
MODEL_SIZE = DEFAULT_MODEL_SIZE
MODEL_PATH = os.getenv("MODEL_PATH", MODEL_PATHS.get(MODEL_SIZE, MODEL_PATHS["8b"]))

MODEL_NAME = f"moss-audio-{MODEL_SIZE}-instruct"

API_KEY = os.getenv("API_KEY", "xuejiang")
DEVICE_MAP = os.getenv("DEVICE_MAP", "cuda:1")
LOCAL_FILES_ONLY = os.getenv("LOCAL_FILES_ONLY", "true").lower() == "true"

DEFAULT_TEMPERATURE = float(os.getenv("TEMPERATURE", "0.001"))
DEFAULT_TOP_P = float(os.getenv("TOP_P", "1.0"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "1"))

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8101"))


# =========================
# Request Schema
# =========================

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]

    max_completion_tokens: Optional[int] = Field(default=1024)
    max_tokens: Optional[int] = Field(default=None)

    temperature: Optional[float] = Field(default=None)
    top_p: Optional[float] = Field(default=None)
    top_k: Optional[int] = Field(default=None)

    stream: Optional[bool] = Field(default=False)


# =========================
# Model Wrapper
# =========================

class MossAudioEngine:
    def __init__(self, model_path: str):
        print(f"[INFO] Loading MOSS-Audio model from: {model_path}")
        print(f"[INFO] MODEL_SIZE: {MODEL_SIZE}")
        print(f"[INFO] MODEL_NAME: {MODEL_NAME}")
        print(f"[INFO] DEVICE_MAP: {DEVICE_MAP}")
        print(f"[INFO] LOCAL_FILES_ONLY: {LOCAL_FILES_ONLY}")

        self.model = MossAudioModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype="auto",
            device_map=DEVICE_MAP,
            local_files_only=LOCAL_FILES_ONLY,
        )
        self.model.eval()

        self.processor = MossAudioProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            enable_time_marker=True,
            local_files_only=LOCAL_FILES_ONLY,
        )

        self.lock = threading.Lock()

        print("[INFO] MOSS-Audio model loaded.")

    @property
    def device(self):
        return self.model.device

    @property
    def dtype(self):
        return self.model.dtype

    def generate(
        self,
        prompt: str,
        audio_paths: List[str],
        max_new_tokens: int = 1024,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
    ) -> Dict[str, Any]:

        if len(audio_paths) == 0:
            raise HTTPException(
                status_code=400,
                detail="MOSS-Audio requires at least one audio input.",
            )

        raw_audios = [
            load_audio(audio_path, sample_rate=self.processor.config.mel_sr)
            for audio_path in audio_paths
        ]

        with self.lock:
            with torch.no_grad():
                inputs = self.processor(
                    text=prompt,
                    audios=raw_audios,
                    return_tensors="pt",
                )

                inputs = inputs.to(self.model.device)

                if inputs.get("audio_data") is not None:
                    inputs["audio_data"] = inputs["audio_data"].to(self.model.dtype)

                audio_input_mask = inputs["input_ids"] == self.processor.audio_token_id
                inputs["audio_input_mask"] = audio_input_mask

                input_len = int(inputs["input_ids"].shape[1])

                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    num_beams=1,
                    temperature=temperature if temperature > 0 else DEFAULT_TEMPERATURE,
                    top_p=top_p,
                    top_k=top_k,
                    use_cache=True,
                )

                gen_len = int(generated_ids.shape[-1])

                if gen_len > input_len:
                    output_ids = generated_ids[0, input_len:]
                    completion_tokens = gen_len - input_len
                else:
                    # fallback：避免某些 remote code 只回 completion tokens
                    output_ids = generated_ids[0]
                    completion_tokens = gen_len

                text = self.processor.decode(
                    output_ids,
                    skip_special_tokens=True,
                ).strip()

        return {
            "text": text,
            "prompt_tokens": input_len,
            "completion_tokens": completion_tokens,
        }


# =========================
# Message Conversion
# =========================

def decode_base64_audio(data: str, audio_format: str) -> str:
    if data.startswith("data:"):
        try:
            data = data.split(",", 1)[1]
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Invalid data URL audio format.",
            )

    try:
        audio_bytes = base64.b64decode(data)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 audio data.",
        )

    suffix = f".{audio_format.lower()}"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.close()

    return tmp.name


def convert_openai_messages_to_moss_input(
    messages: List[Dict[str, Any]],
) -> Tuple[str, List[str], List[str]]:
    """
    Convert OpenAI style messages to MOSS input.

    Output:
        prompt: str
        audio_paths: List[str]
        temp_audio_paths: List[str]
    """
    text_parts = []
    audio_paths = []
    temp_audio_paths = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
            continue

        if isinstance(content, str):
            text_parts.append(content)

        elif isinstance(content, list):
            for item in content:
                item_type = item.get("type")

                if item_type == "text":
                    text_parts.append(item.get("text", ""))

                elif item_type == "input_audio":
                    input_audio = item.get("input_audio", {})
                    data = input_audio.get("data")
                    audio_format = input_audio.get("format", "wav")

                    if not data:
                        raise HTTPException(
                            status_code=400,
                            detail="input_audio.data is required.",
                        )

                    audio_path = decode_base64_audio(data, audio_format)
                    temp_audio_paths.append(audio_path)
                    audio_paths.append(audio_path)

                elif item_type == "audio":
                    # optional internal format:
                    # {"type": "audio", "path": "..."}
                    audio_path = item.get("path")
                    if not audio_path:
                        raise HTTPException(
                            status_code=400,
                            detail="audio.path is required.",
                        )
                    audio_paths.append(audio_path)

                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported content type: {item_type}",
                    )
        else:
            raise HTTPException(
                status_code=400,
                detail="message.content must be string or list.",
            )

    prompt = "\n".join(x for x in text_parts if x).strip()

    if not prompt:
        prompt = "Describe this audio."

    return prompt, audio_paths, temp_audio_paths


# =========================
# FastAPI
# =========================

app = FastAPI()
model_engine: Optional[MossAudioEngine] = None


@app.on_event("startup")
def load_model():
    global model_engine
    model_engine = MossAudioEngine(MODEL_PATH)


def check_api_key(request: Request):
    if not API_KEY:
        return

    auth = request.headers.get("authorization", "")
    expected = f"Bearer {API_KEY}"

    if auth != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/v1/models")
def list_models(request: Request):
    check_api_key(request)

    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest, request: Request):
    check_api_key(request)

    if req.stream:
        raise HTTPException(
            status_code=400,
            detail="stream=True is not supported.",
        )

    if req.model != MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail=f"Model {req.model} not found. Available model: {MODEL_NAME}",
        )

    if model_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet.",
        )

    max_new_tokens = req.max_completion_tokens or req.max_tokens or 1024
    temperature = DEFAULT_TEMPERATURE if req.temperature is None else req.temperature
    top_p = DEFAULT_TOP_P if req.top_p is None else req.top_p
    top_k = DEFAULT_TOP_K if req.top_k is None else req.top_k

    temp_audio_paths = []

    try:
        prompt, audio_paths, temp_audio_paths = convert_openai_messages_to_moss_input(
            req.messages
        )

        print("[DEBUG] prompt:", repr(prompt[:500]))
        print("[DEBUG] audio_paths:", audio_paths)
        print("[DEBUG] max_new_tokens:", max_new_tokens)
        print("[DEBUG] temperature:", temperature)
        print("[DEBUG] top_p:", top_p)
        print("[DEBUG] top_k:", top_k)

        result = model_engine.generate(
            prompt=prompt,
            audio_paths=audio_paths,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        prompt_tokens = result["prompt_tokens"]
        completion_tokens = result["completion_tokens"]

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result["text"],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    finally:
        for p in temp_audio_paths:
            try:
                os.remove(p)
            except Exception:
                pass


# =========================
# Launcher with arguments
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-size",
        type=str,
        default=os.getenv("MOSS_MODEL_SIZE", "8b"),
        choices=["4b", "8b"],
        help="Choose MOSS-Audio model size.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional custom model path.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--api-key", type=str, default=os.getenv("API_KEY", ""))
    parser.add_argument("--device-map", type=str, default=os.getenv("DEVICE_MAP", "cuda:1"))
    parser.add_argument("--local-files-only", action="store_true")

    args = parser.parse_args()

    os.environ["MOSS_MODEL_SIZE"] = args.model_size
    os.environ["MODEL_PATH"] = args.model_path or MODEL_PATHS[args.model_size]
    os.environ["API_KEY"] = args.api_key
    os.environ["DEVICE_MAP"] = args.device_map

    if args.local_files_only:
        os.environ["LOCAL_FILES_ONLY"] = "true"

    import uvicorn

    uvicorn.run(
        "LALM.moss:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()