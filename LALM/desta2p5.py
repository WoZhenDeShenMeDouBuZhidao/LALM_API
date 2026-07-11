# import torch
# from typing import List
# from tqdm import tqdm
# from desta.models.modeling_desta25 import DeSTA25AudioModel

# class DeSTA25_Audio_Llama_31_8B():
#     def __init__(self, MODEL_PATH: str="DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B"):
#         self.model = DeSTA25AudioModel.from_pretrained(MODEL_PATH, dtype=torch.float32)
#         self.device = "cuda:1" if torch.cuda.is_available() else "cpu"
#         self.model.to(self.device)
    
#     def inference(self, audio_paths: List[str], prompts: List[str]) -> List[str]:
#         text_outputs = []
#         for audio_path, prompt in tqdm(zip(audio_paths, prompts), total=len(audio_paths), desc="DeSTA2.5-Audio-Llama-3.1-8B inference"):
#             messages = [
#                 {
#                     "role": "system",
#                     "content": "Focus on the audio clips and instructions."
#                 },
#                 {
#                     "role": "user",
#                     "content": f"<|AUDIO|>\n{prompt}", # Describe this audio.
#                     "audios": [{
#                         "audio": audio_path,  # Path to your audio file
#                         "text": None
#                     }]
#                 }
#             ]
#             outputs = self.model.generate(
#                 messages=messages,
#                 do_sample=False,
#                 top_p=1.0,
#                 temperature=0.0,
#                 max_new_tokens=1024
#             )
#             text_outputs += outputs.text

#         return text_outputs
    
import os
import time
import uuid
import base64
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .desta.models.modeling_desta25 import DeSTA25AudioModel


# =========================
# Config
# =========================

MODEL_NAME = "desta2p5"
MODEL_PATH = "DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B"

API_KEY = "xuejiang"
DEVICE = os.getenv("DEVICE", "cuda:1" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "8101"))


# =========================
# Request Schema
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

class DeSTA25AudioLlama31_8B:
    def __init__(self, model_path: str):
        print(f"[INFO] Loading DeSTA model from: {model_path}")
        print(f"[INFO] Device: {DEVICE}")

        self.model = DeSTA25AudioModel.from_pretrained(
            model_path,
            dtype=DTYPE,
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.device = DEVICE
        self.lock = threading.Lock()

        print("[INFO] DeSTA model loaded.")

    def _safe_count_tokens(self, text: str) -> int:
        """
        Best-effort token counting.
        DeSTA wrapper may not expose tokenizer in a stable public attribute.
        """
        if not text:
            return 0

        candidate_tokenizers = [
            getattr(self.model, "tokenizer", None),
            getattr(self.model, "llm_tokenizer", None),
            getattr(getattr(self.model, "llm", None), "tokenizer", None),
        ]

        for tok in candidate_tokenizers:
            if tok is not None:
                try:
                    return len(tok.encode(text))
                except Exception:
                    pass

        # fallback: rough estimate
        return max(1, len(text.split()))
    
    def _count_completion_tokens_from_outputs(self, outputs, text: str) -> int:
        """
        DeSTA GenerationOutput usually contains generated_ids.
        For DeSTA audio path, generated_ids are completion-only ids.
        """
        generated_ids = getattr(outputs, "generated_ids", None)

        if generated_ids is not None:
            try:
                # generated_ids can be List[List[int]]
                if isinstance(generated_ids, list):
                    if len(generated_ids) == 0:
                        return 0
                    if isinstance(generated_ids[0], list):
                        return len(generated_ids[0])
                    return len(generated_ids)

                # generated_ids can be Tensor
                if torch.is_tensor(generated_ids):
                    if generated_ids.ndim == 2:
                        return int(generated_ids.shape[-1])
                    return int(generated_ids.numel())
            except Exception:
                pass

        return self._safe_count_tokens(text)

    def _count_desta_prompt_tokens_with_audio(
        self,
        messages: List[Dict[str, Any]],
        outputs,
    ) -> Dict[str, int]:
        """
        Count DeSTA prompt tokens after audio expansion.

        DeSTA internally replaces each <|AUDIO|> with:
            config.prompt_size audio placeholder tokens
            + transcription placeholder tokens

        This approximates the actual LLM context length used by DeSTA.
        """
        if not hasattr(self.model, "tokenizer"):
            self.model._setup_generation()

        tokenizer = self.model.tokenizer

        audio_locator = getattr(self.model, "audio_locator", "<|AUDIO|>")
        placeholder_token = getattr(
            self.model,
            "placeholder_token",
            "<|reserved_special_token_87|>",
        )
        prompt_size = int(getattr(self.model.config, "prompt_size", 64))

        output_audios = getattr(outputs, "audios", []) or []
        num_audios = len(output_audios)

        # outputs.audios is usually [(audio_path, transcription), ...]
        transcriptions = []
        for item in output_audios:
            try:
                _, transcription = item
            except Exception:
                transcription = None

            if transcription is None or str(transcription).strip() == "":
                transcription = " "

            transcriptions.append(str(transcription))

        audio_tokens = num_audios * prompt_size

        transcription_token_sizes = [
            len(tokenizer.tokenize(t, add_special_tokens=False))
            for t in transcriptions
        ]
        audio_transcription_tokens = sum(transcription_token_sizes)

        try:
            audio_context = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            token_list = tokenizer.tokenize(audio_context)

            expanded_len = 0
            audio_idx = 0

            for tok in token_list:
                if tok == audio_locator:
                    if audio_idx < num_audios:
                        expanded_len += prompt_size + transcription_token_sizes[audio_idx]
                        audio_idx += 1
                    else:
                        # fallback: count unexpected audio locator as normal text token
                        expanded_len += 1
                else:
                    expanded_len += 1

            text_tokens = max(
                0,
                expanded_len - audio_tokens - audio_transcription_tokens,
            )

            if audio_idx != num_audios:
                print(
                    "[WARN] Audio token counting mismatch:",
                    f"found_locator={audio_idx}, num_audios={num_audios}",
                )

            return {
                "prompt_tokens": int(expanded_len),
                "text_tokens": int(text_tokens),
                "audio_tokens": int(audio_tokens),
                "audio_transcription_tokens": int(audio_transcription_tokens),
            }

        except Exception as e:
            print("[WARN] Failed to count DeSTA audio prompt tokens:", repr(e))

            # fallback: old behavior + rough audio tokens
            prompt_text = flatten_prompt_text_for_usage(messages)
            text_tokens = self._safe_count_tokens(prompt_text)
            prompt_tokens = text_tokens + audio_tokens + audio_transcription_tokens

            return {
                "prompt_tokens": int(prompt_tokens),
                "text_tokens": int(text_tokens),
                "audio_tokens": int(audio_tokens),
                "audio_transcription_tokens": int(audio_transcription_tokens),
            }

    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Dict[str, Any]:

        do_sample = temperature is not None and temperature > 0

        with self.lock:
            with torch.no_grad():
                outputs = self.model.generate(
                    messages=messages,
                    do_sample=do_sample,
                    top_p=top_p,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                )

        # Offline code uses:
        # text_outputs += outputs.text
        if hasattr(outputs, "text"):
            if isinstance(outputs.text, list):
                text = outputs.text[0] if len(outputs.text) > 0 else ""
            else:
                text = str(outputs.text)
        elif isinstance(outputs, list):
            text = outputs[0] if len(outputs) > 0 else ""
        else:
            text = str(outputs)

        text = text.strip()

        usage = self._count_desta_prompt_tokens_with_audio(
            messages=messages,
            outputs=outputs,
        )

        completion_tokens = self._count_completion_tokens_from_outputs(
            outputs=outputs,
            text=text,
        )

        return {
            "text": text,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": completion_tokens,

            # Extra details
            "text_tokens": usage["text_tokens"],
            "audio_tokens": usage["audio_tokens"],
            "audio_transcription_tokens": usage["audio_transcription_tokens"],
        }


# =========================
# OpenAI message conversion
# =========================

def decode_base64_audio(data: str, audio_format: str) -> str:
    """
    Convert OpenAI input_audio base64 data to temp audio file.
    """
    if data.startswith("data:"):
        try:
            data = data.split(",", 1)[1]
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Invalid data URL audio format",
            )

    try:
        audio_bytes = base64.b64decode(data)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 audio data",
        )

    suffix = f".{audio_format.lower()}"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.close()

    return tmp.name


def convert_openai_messages_to_desta_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Convert OpenAI-style messages to DeSTA messages.

    Input OpenAI format:
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "..."},
            {
                "type": "input_audio",
                "input_audio": {
                    "data": base64,
                    "format": "mp3"
                }
            }
        ]
    }

    Output DeSTA format:
    {
        "role": "user",
        "content": "<|AUDIO|>\\n{prompt}",
        "audios": [{"audio": audio_path, "text": None}]
    }
    """
    desta_messages = []
    temp_audio_paths = []

    has_system = False

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            has_system = True

            if isinstance(content, str):
                system_text = content
            elif isinstance(content, list):
                system_text = "\n".join(
                    item.get("text", "")
                    for item in content
                    if item.get("type") == "text"
                )
            else:
                system_text = ""

            desta_messages.append({
                "role": "system",
                "content": system_text or "Focus on the audio clips and instructions.",
            })
            continue

        text_parts = []
        audio_paths = []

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
                            detail="input_audio.data is required",
                        )

                    audio_path = decode_base64_audio(data, audio_format)
                    temp_audio_paths.append(audio_path)
                    audio_paths.append(audio_path)

                elif item_type == "audio":
                    # Optional internal format:
                    # {"type": "audio", "path": "..."}
                    audio_path = item.get("path")
                    if not audio_path:
                        raise HTTPException(
                            status_code=400,
                            detail="audio.path is required",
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
                detail="message.content must be string or list",
            )

        prompt = "\n".join(p for p in text_parts if p).strip()

        if len(audio_paths) > 0:
            audio_prefix = "\n".join(["<|AUDIO|>"] * len(audio_paths))
            desta_content = f"{audio_prefix}\n{prompt}".strip()

            desta_messages.append({
                "role": role,
                "content": desta_content,
                "audios": [
                    {
                        "audio": audio_path,
                        "text": None,
                    }
                    for audio_path in audio_paths
                ],
            })
        else:
            desta_messages.append({
                "role": role,
                "content": prompt,
            })

    if not has_system:
        desta_messages.insert(0, {
            "role": "system",
            "content": "Focus on the audio clips and instructions.",
        })

    return desta_messages, temp_audio_paths


def flatten_prompt_text_for_usage(messages: List[Dict[str, Any]]) -> str:
    texts = []

    for msg in messages:
        content = msg.get("content", "")

        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))

    return "\n".join(texts)


# =========================
# FastAPI
# =========================

app = FastAPI()
model_engine: Optional[DeSTA25AudioLlama31_8B] = None


@app.on_event("startup")
def load_model():
    global model_engine
    model_engine = DeSTA25AudioLlama31_8B(MODEL_PATH)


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
            detail="stream=True is not supported in this server.",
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
    temperature = 0.0 if req.temperature is None else req.temperature
    top_p = 1.0 if req.top_p is None else req.top_p

    temp_audio_paths = []

    try:
        desta_messages, temp_audio_paths = convert_openai_messages_to_desta_messages(
            req.messages
        )

        print("[DEBUG] DeSTA messages:", desta_messages)

        result = model_engine.generate(
            messages=desta_messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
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
        "api_server_desta:app",
        host=HOST,
        port=PORT,
        reload=False,
    )