import os
import time
import uuid
import base64
import tempfile
import threading
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer


# =========================
# Config
# =========================

MODEL_NAME = "midashenglm"
MODEL_PATH = "/home/user/model/mispeech/midashenglm-7b-1021-bf16"

API_KEY = "xuejiang"
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "8101"))


# =========================
# Request / Response Schema
# =========================

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]

    max_completion_tokens: Optional[int] = Field(default=1024)
    max_tokens: Optional[int] = Field(default=1024)

    temperature: Optional[float] = Field(default=0.0)
    top_p: Optional[float] = Field(default=1.0)

    stream: Optional[bool] = Field(default=False)


# =========================
# Model Wrapper
# =========================

class MidashengLM7B:
    def __init__(self, model_path: str):
        print(f"[INFO] Loading model from: {model_path}")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map="balanced",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        self.model.eval()
        self.lock = threading.Lock()

        print("[INFO] Model loaded.")

    def _get_input_device(self):
        return next(self.model.parameters()).device

    def _move_inputs_to_model(self, model_inputs):
        device = self._get_input_device()
        dtype = getattr(self.model, "dtype", torch.bfloat16)

        for k, v in model_inputs.items():
            if torch.is_tensor(v):
                if torch.is_floating_point(v):
                    model_inputs[k] = v.to(device=device, dtype=dtype)
                else:
                    model_inputs[k] = v.to(device=device)

        return model_inputs

    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int = 1024,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:

        do_sample = temperature is not None and temperature > 0

        generation_kwargs = {
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
        }

        if do_sample:
            generation_kwargs["temperature"] = temperature
            if top_p is not None:
                generation_kwargs["top_p"] = top_p
        else:
            generation_kwargs["temperature"] = None
            generation_kwargs["top_k"] = None
            generation_kwargs["top_p"] = None

        with self.lock:
            with torch.no_grad():
                model_inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    add_special_tokens=True,
                    return_dict=True,
                )

                model_inputs = self._move_inputs_to_model(model_inputs)

                input_len = int(model_inputs["input_ids"].shape[-1])

                generation = self.model.generate(
                    **model_inputs,
                    **generation_kwargs,
                )

                gen_len = int(generation.shape[-1])

                # Some models return:
                #   1. [prompt + completion]
                # Some remote-code audio/chat models return:
                #   2. [completion only]
                if gen_len > input_len:
                    # Normal HF causal LM behavior
                    generated_ids = generation[:, input_len:]
                    text = self.tokenizer.batch_decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )[0].strip()
                    completion_tokens = gen_len - input_len
                else:
                    # midashenglm behavior: generation already contains completion only
                    text = self.tokenizer.batch_decode(
                        generation,
                        skip_special_tokens=True,
                    )[0].strip()
                    completion_tokens = gen_len

        return {
            "text": text,
            "prompt_tokens": input_len,
            "completion_tokens": completion_tokens,
        }


# =========================
# FastAPI
# =========================

app = FastAPI()
model_engine: Optional[MidashengLM7B] = None


@app.on_event("startup")
def load_model():
    global model_engine
    model_engine = MidashengLM7B(MODEL_PATH)


def check_api_key(request: Request):
    if not API_KEY:
        return

    auth = request.headers.get("authorization", "")
    expected = f"Bearer {API_KEY}"

    if auth != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


def decode_base64_audio(data: str, audio_format: str) -> str:
    """
    Decode OpenAI-style input_audio base64 data into a temporary audio file.
    Returns the temp file path.
    """
    if data.startswith("data:"):
        # support data URL:
        # data:audio/mp3;base64,xxxx
        try:
            data = data.split(",", 1)[1]
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid data URL audio format")

    suffix = f".{audio_format.lower()}"
    audio_bytes = base64.b64decode(data)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.close()

    return tmp.name


def convert_openai_messages_to_model_messages(
    messages: List[Dict[str, Any]]
) -> tuple[List[Dict[str, Any]], List[str]]:
    """
    Convert OpenAI chat messages into the format expected by processor.apply_chat_template.

    Supports:
    - {"type": "text", "text": "..."}
    - {"type": "input_audio", "input_audio": {"data": base64, "format": "mp3"}}
    - plain string content
    """
    converted_messages = []
    temp_audio_paths = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        converted_content = []

        if isinstance(content, str):
            converted_content.append({
                "type": "text",
                "text": content,
            })

        elif isinstance(content, list):
            for item in content:
                item_type = item.get("type")

                if item_type == "text":
                    converted_content.append({
                        "type": "text",
                        "text": item.get("text", ""),
                    })

                elif item_type == "input_audio":
                    input_audio = item.get("input_audio", {})
                    data = input_audio.get("data")
                    audio_format = input_audio.get("format", "wav")

                    if not data:
                        raise HTTPException(
                            status_code=400,
                            detail="input_audio.data is required",
                        )

                    audio_path = decode_base64_audio(data, audio_format)
                    temp_audio_paths.append(audio_path)

                    converted_content.append({
                        "type": "audio",
                        "path": audio_path,
                    })

                elif item_type == "audio":
                    # Optional support for your original internal format:
                    # {"type": "audio", "path": "..."}
                    audio_path = item.get("path")
                    if not audio_path:
                        raise HTTPException(
                            status_code=400,
                            detail="audio.path is required",
                        )
                    converted_content.append({
                        "type": "audio",
                        "path": audio_path,
                    })

                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported content type: {item_type}",
                    )

        else:
            raise HTTPException(
                status_code=400,
                detail="message.content must be string or list",
            )

        converted_messages.append({
            "role": role,
            "content": converted_content,
        })

    return converted_messages, temp_audio_paths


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
            detail="stream=True is not supported in this simple server.",
        )

    if req.model != MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail=f"Model {req.model} not found. Available model: {MODEL_NAME}",
        )

    if model_engine is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    max_new_tokens = req.max_completion_tokens or req.max_tokens or 1024

    temp_audio_paths = []

    try:
        model_messages, temp_audio_paths = convert_openai_messages_to_model_messages(
            req.messages
        )

        result = model_engine.generate(
            messages=model_messages,
            max_new_tokens=max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api_server:app",
        host=HOST,
        port=PORT,
        reload=False,
    )