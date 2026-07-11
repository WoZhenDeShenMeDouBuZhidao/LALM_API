import argparse
import base64
import gc
from contextlib import nullcontext
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, ORJSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

try:
    import orjson as _orjson
except Exception:
    _orjson = None


MODEL_NAME = os.getenv("ATTENTION_MODEL_NAME", "unknown")
MODEL_PATH = os.getenv("ATTENTION_MODEL_PATH", "")
LOADER = os.getenv("ATTENTION_LOADER", "auto_causal_lm")
API_KEY = os.getenv("ATTENTION_API_KEY", "xuejiang")
DEVICE_MAP = os.getenv("ATTENTION_DEVICE_MAP", "auto")
DEVICE = os.getenv("ATTENTION_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = os.getenv("ATTENTION_TORCH_DTYPE", "bfloat16")
ATTN_IMPLEMENTATION = os.getenv("ATTENTION_ATTN_IMPLEMENTATION", "eager")
LOCAL_FILES_ONLY = os.getenv("ATTENTION_LOCAL_FILES_ONLY", "1") == "1"
UNSUPPORTED_REASON = os.getenv("ATTENTION_UNSUPPORTED_REASON", "")
MAX_MEMORY = os.getenv("ATTENTION_MAX_MEMORY", "")
OFFLOAD_FOLDER = os.getenv("ATTENTION_OFFLOAD_FOLDER", "")
OFFLOAD_STATE_DICT = os.getenv("ATTENTION_OFFLOAD_STATE_DICT", "0") == "1"
LOW_CPU_MEM_USAGE = os.getenv("ATTENTION_LOW_CPU_MEM_USAGE", "0") == "1"
TENSOR_CACHE_TTL_SEC = int(os.getenv("ATTENTION_TENSOR_CACHE_TTL_SEC", "300"))
TENSOR_CACHE_MAX_ENTRIES = int(os.getenv("ATTENTION_TENSOR_CACHE_MAX_ENTRIES", "4"))
TENSOR_CACHE_MAX_BYTES = int(os.getenv("ATTENTION_TENSOR_CACHE_MAX_BYTES", str(8 * 1024**3)))
DEFAULT_TENSOR_FILE_DIR = "/dev/shm/lalm_attention_tensors" if Path("/dev/shm").exists() else "/tmp/lalm_attention_tensors"
TENSOR_FILE_DIR = Path(os.getenv("ATTENTION_TENSOR_FILE_DIR", DEFAULT_TENSOR_FILE_DIR))


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]

    max_completion_tokens: Optional[int] = Field(default=64)
    max_tokens: Optional[int] = Field(default=None)

    temperature: Optional[float] = Field(default=0.0)
    top_p: Optional[float] = Field(default=1.0)
    top_k: Optional[int] = Field(default=None)

    stream: Optional[bool] = Field(default=False)

    # Attention-specific options. The attention backend always computes weights
    # over input plus generated output and returns the selected tensors.
    attention_layer_indices: Optional[List[int]] = Field(default=None)
    attention_output_to_audio: Optional[bool] = Field(default=False)
    attention_head_mean: Optional[bool] = Field(default=False)


app = FastAPI(title="LALM Attention Backend")
engine = None
tensor_payload_cache: dict[str, tuple[float, Path]] = {}
tensor_payload_cache_lock = threading.Lock()


def check_api_key(request: Request) -> None:
    if not API_KEY:
        return
    expected = f"Bearer {API_KEY}"
    if request.headers.get("authorization", "") != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


def json_response(content: Any):
    if _orjson is not None:
        return ORJSONResponse(content)
    return JSONResponse(content)


def release_cuda_cache_for_large_model() -> None:
    if LOADER != "qwen3_omni":
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tensor_payload_path(payload_id: str) -> Path:
    return TENSOR_FILE_DIR / f"attention-{payload_id}.pt"


def prune_tensor_payload_cache(
    now: Optional[float] = None,
    protected_ids: Optional[set[str]] = None,
) -> None:
    now = time.time() if now is None else now
    protected_ids = protected_ids or set()
    expired = [
        payload_id
        for payload_id, (created, _path) in tensor_payload_cache.items()
        if payload_id not in protected_ids and now - created > TENSOR_CACHE_TTL_SEC
    ]
    for payload_id in expired:
        entry = tensor_payload_cache.pop(payload_id, None)
        if entry is not None:
            remove_tensor_payload_file(entry[1])

    while len(tensor_payload_cache) > TENSOR_CACHE_MAX_ENTRIES:
        candidates = [key for key in tensor_payload_cache if key not in protected_ids]
        if not candidates:
            break
        oldest_id = min(candidates, key=lambda key: tensor_payload_cache[key][0])
        entry = tensor_payload_cache.pop(oldest_id, None)
        if entry is not None:
            remove_tensor_payload_file(entry[1])

    while sum(tensor_payload_file_nbytes(path) for _created, path in tensor_payload_cache.values()) > TENSOR_CACHE_MAX_BYTES:
        candidates = [key for key in tensor_payload_cache if key not in protected_ids]
        if not candidates:
            break
        oldest_id = min(candidates, key=lambda key: tensor_payload_cache[key][0])
        entry = tensor_payload_cache.pop(oldest_id, None)
        if entry is not None:
            remove_tensor_payload_file(entry[1])


def tensor_payload_file_nbytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def remove_tensor_payload_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass


def store_tensor_payload_file(payload_id: str, path: Path) -> str:
    with tensor_payload_cache_lock:
        tensor_payload_cache[payload_id] = (time.time(), path)
        prune_tensor_payload_cache(protected_ids={payload_id})
    return payload_id


def pop_tensor_payload_file(payload_id: str) -> Optional[Path]:
    with tensor_payload_cache_lock:
        prune_tensor_payload_cache()
        entry = tensor_payload_cache.pop(payload_id, None)
    if entry is not None:
        return entry[1]
    path = tensor_payload_path(payload_id)
    return path if path.exists() else None


def decode_base64_audio(data: str, audio_format: str) -> str:
    if data.startswith("data:"):
        try:
            data = data.split(",", 1)[1]
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid data URL audio format")

    try:
        audio_bytes = base64.b64decode(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 audio data")

    suffix = f".{audio_format.lower()}"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.close()
    return tmp.name


def split_openai_messages(messages: List[Dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], str]:
    converted = []
    temp_audio_paths = []
    flat_text = []

    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        converted_content = []

        if isinstance(content, str):
            converted_content.append({"type": "text", "text": content})
            if role != "assistant":
                flat_text.append(content)
        elif isinstance(content, list):
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    text = item.get("text", "")
                    converted_content.append({"type": "text", "text": text})
                    if role != "assistant":
                        flat_text.append(text)
                elif item_type == "input_audio":
                    input_audio = item.get("input_audio", {})
                    data = input_audio.get("data")
                    audio_format = input_audio.get("format", "wav")
                    if not data:
                        raise HTTPException(status_code=400, detail="input_audio.data is required")
                    audio_path = decode_base64_audio(data, audio_format)
                    temp_audio_paths.append(audio_path)
                    converted_content.append({
                        "type": "audio",
                        "path": audio_path,
                    })
                elif item_type == "audio":
                    audio_path = item.get("path") or item.get("audio")
                    if not audio_path:
                        raise HTTPException(status_code=400, detail="audio.path is required")
                    converted_content.append({
                        "type": "audio",
                        "path": audio_path,
                    })
                else:
                    raise HTTPException(status_code=400, detail=f"Unsupported content type: {item_type}")
        else:
            raise HTTPException(status_code=400, detail="message.content must be string or list")

        converted.append({"role": role, "content": converted_content})

    return converted, temp_audio_paths, "\n".join(x for x in flat_text if x).strip()


def message_text(message: Dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if item.get("type") == "text" and item.get("text")
        ).strip()
    return ""


def final_assistant_text(messages: list[dict[str, Any]]) -> str:
    if messages and messages[-1].get("role") == "assistant":
        return message_text(messages[-1])
    return ""


def torch_dtype_from_name(name: str):
    if name == "auto":
        return "auto"
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if name in {"float16", "fp16"}:
        return torch.float16
    if name in {"float32", "fp32"}:
        return torch.float32
    return torch.bfloat16


def parse_max_memory(value: str) -> Optional[dict[Any, str]]:
    if not value:
        return None
    result: dict[Any, str] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid max-memory item: {item!r}")
        key, memory = item.split("=", 1)
        key = key.strip()
        memory = memory.strip()
        result[int(key) if key.isdigit() else key] = memory
    return result or None


def first_model_device(model) -> torch.device:
    if hasattr(model, "device"):
        try:
            return torch.device(model.device)
        except Exception:
            pass
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device(DEVICE)


def first_model_dtype(model):
    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        return dtype
    try:
        return next(model.parameters()).dtype
    except Exception:
        return torch.bfloat16


def move_to_device(value, device: torch.device, dtype=None):
    if torch.is_tensor(value):
        if torch.is_floating_point(value) and dtype is not None:
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    if isinstance(value, Mapping):
        return {k: move_to_device(v, device, dtype) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device, dtype) for v in value)
    if isinstance(value, list):
        return [move_to_device(v, device, dtype) for v in value]
    if hasattr(value, "to"):
        try:
            return value.to(device)
        except Exception:
            pass
    return value


def inference_autocast_context(model):
    device = first_model_device(model)
    dtype = first_model_dtype(model)
    if device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def output_ids_from_generation(generated: Any) -> torch.Tensor:
    if torch.is_tensor(generated):
        return generated
    if isinstance(generated, (tuple, list)) and generated:
        return output_ids_from_generation(generated[0])
    sequences = getattr(generated, "sequences", None)
    if sequences is not None:
        return sequences
    raise RuntimeError(f"Cannot extract generated sequences from {type(generated)}")


def decode_ids(processor, tokenizer, token_ids: torch.Tensor) -> str:
    if token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    decoder = getattr(processor, "batch_decode", None) or getattr(tokenizer, "batch_decode", None)
    if decoder is None:
        raise RuntimeError("Processor/tokenizer does not expose batch_decode")
    return decoder(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def encode_text_ids(processor, text: str, device: torch.device) -> torch.Tensor:
    tokenizer = getattr(processor, "tokenizer", None) or getattr(processor, "_base_tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Processor does not expose a tokenizer")
    encoded = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
    if not torch.is_tensor(encoded):
        encoded = torch.tensor([encoded], dtype=torch.long)
    return encoded.to(device=device)


def token_strings_from_ids(processor, tokenizer, input_ids: Optional[torch.Tensor]) -> list[str]:
    if input_ids is None:
        return []
    if input_ids.ndim > 1:
        input_ids = input_ids[0]
    ids = [int(token_id) for token_id in input_ids.detach().cpu().tolist()]

    tokenizer = (
        tokenizer
        or getattr(processor, "tokenizer", None)
        or getattr(processor, "_base_tokenizer", None)
    )
    if tokenizer is not None and hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            return [str(token) for token in tokenizer.convert_ids_to_tokens(ids)]
        except Exception:
            pass

    decoder = getattr(tokenizer, "decode", None) or getattr(processor, "decode", None)
    if decoder is not None:
        tokens = []
        for token_id in ids:
            try:
                tokens.append(str(decoder([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)))
            except Exception:
                tokens.append(str(token_id))
        return tokens

    return [str(token_id) for token_id in ids]


def token_strings_from_inputs(processor, tokenizer, inputs: Any) -> list[str]:
    if isinstance(inputs, Mapping):
        input_ids = inputs.get("input_ids")
    else:
        input_ids = getattr(inputs, "input_ids", None)
    if torch.is_tensor(input_ids):
        return token_strings_from_ids(processor, tokenizer, input_ids)
    return []


MODEL_AUDIO_TOKENS = {
    "audio-flamingo-3": {"<sound>"},
    "audio-flamingo-next": {"<sound>"},
    "fun-audio-chat": {"<|AUDIO|>"},
    "midashenglm": {"<|AUDIO|>"},
    "phi-4": {"<|endoftext11|>"},
    "qwen3-omni": {"<|audio_pad|>"},
    "voxtral-mini": {"[AUDIO]"},
    "voxtral-small": {"[AUDIO]"},
    "moss-audio-4b-instruct": {"<|vision_pad|>"},
    "moss-audio-8b-instruct": {"<|vision_pad|>"},
}


OUTPUT_TRAILING_TOKENS = {
    "<|im_end|>",
    "<|end|>",
    "<|eot_id|>",
    "</s>",
    "Ċ",
    "\n",
}


def audio_token_indices(tokens: list[str]) -> list[int]:
    return [
        idx
        for idx, token in enumerate(tokens)
        if token in MODEL_AUDIO_TOKENS.get(MODEL_NAME, set())
    ]


def output_token_indices(tokens: list[str], input_tokens: int) -> list[int]:
    indices = list(range(input_tokens, len(tokens)))
    while indices and tokens[indices[-1]] in OUTPUT_TRAILING_TOKENS:
        indices.pop()
    return indices


def normalize_layer_indices(total_layers: int, requested: Optional[Sequence[int]]) -> list[int]:
    if total_layers <= 0:
        return []
    values = list(requested) if requested else [-1]
    normalized = []
    for idx in values:
        real_idx = total_layers + idx if idx < 0 else idx
        if 0 <= real_idx < total_layers and real_idx not in normalized:
            normalized.append(real_idx)
    return normalized


def attention_shape_without_batch(tensor: torch.Tensor) -> list[int]:
    shape = list(tensor.shape)
    if shape and shape[0] == 1:
        return shape[1:]
    return shape


def attention_tensor_without_batch(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach()
    if tensor.ndim > 0 and tensor.shape[0] == 1:
        return tensor.squeeze(0)
    return tensor


def reduce_attention_tensor(
    tensor: torch.Tensor,
    request: ChatCompletionRequest,
    output_indices: Optional[list[int]],
    audio_indices: Optional[list[int]],
) -> torch.Tensor:
    tensor = attention_tensor_without_batch(tensor)
    if request.attention_output_to_audio:
        tensor = tensor[:, output_indices, :][:, :, audio_indices]
    if request.attention_head_mean:
        tensor = tensor.float().mean(dim=0)
    return tensor


def summarize_attentions(
    attentions,
    request: ChatCompletionRequest,
    tokens: Optional[list[str]] = None,
    input_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    if attentions is None:
        return {
            "reason": "model_forward_returned_no_attentions",
        }

    if not isinstance(attentions, (tuple, list)):
        return {
            "reason": f"unexpected_attentions_type:{type(attentions).__name__}",
        }

    if (
        len(attentions) > 0
        and isinstance(attentions[0], (tuple, list))
        and len(attentions[0]) > 0
        and torch.is_tensor(attentions[0][0])
    ):
        # HF generate() returns attentions as step -> layer tensors.
        # Report only the last decoding step to keep the response bounded.
        attentions = attentions[-1]

    total_layers = len(attentions)
    layer_indices = normalize_layer_indices(total_layers, request.attention_layer_indices)
    if not layer_indices:
        return {
            "reason": "no_attention_layers_selected",
            "total_layers": total_layers,
        }

    output_indices_list = None
    audio_indices_list = None
    if request.attention_output_to_audio:
        if tokens is None or input_tokens is None:
            raise RuntimeError("attention_output_to_audio requires tokens and input_tokens")
        output_indices_list = output_token_indices(tokens, input_tokens)
        audio_indices_list = audio_token_indices(tokens)

    layers = []
    tensors = {}

    for idx in layer_indices:
        tensor = attentions[idx]
        if not torch.is_tensor(tensor):
            layers.append({
                "index": idx,
                "type": type(tensor).__name__,
                "shape": None,
            })
            continue

        tensor = reduce_attention_tensor(
            tensor,
            request,
            output_indices_list,
            audio_indices_list,
        )

        layers.append({
            "index": idx,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        })
        tensors[idx] = tensor.cpu()

    if not any(layer.get("shape") is not None for layer in layers):
        return {
            "reason": "selected_attention_layers_are_not_tensors",
            "layers": layers,
        }

    result = {
        "total_layers": total_layers,
        "layers": layers,
    }
    if tokens:
        result["tokens"] = tokens
    if request.attention_output_to_audio or request.attention_head_mean:
        result["reduction"] = {
            "output_to_audio": bool(request.attention_output_to_audio),
            "head_mean": bool(request.attention_head_mean),
        }
        if output_indices_list is not None:
            result["reduction"]["output_indices"] = output_indices_list
            result["reduction"]["audio_indices"] = audio_indices_list
    if tensors:
        TENSOR_FILE_DIR.mkdir(parents=True, exist_ok=True)
        payload_id = uuid.uuid4().hex
        temp_path = tensor_payload_path(payload_id)
        try:
            torch.save(
                {
                    "layer_indices": list(tensors.keys()),
                    "attentions": tensors,
                },
                temp_path,
            )
            raw_payload_bytes = temp_path.stat().st_size
        except Exception:
            remove_tensor_payload_file(temp_path)
            raise

        payload_id = store_tensor_payload_file(payload_id, temp_path)
        result["tensor_data"] = {
            "format": "torch.save",
            "encoding": "file",
            "num_bytes": raw_payload_bytes,
            "path": str(temp_path),
            "url": f"/v1/attention_tensors/{payload_id}",
            "expires_in_seconds": TENSOR_CACHE_TTL_SEC,
        }
    return result


def extend_sequence_mask(mask: Optional[torch.Tensor], target_len: int, pad_value: int | bool) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    current_len = int(mask.shape[-1])
    if current_len == target_len:
        return mask
    if current_len > target_len:
        return mask[..., :target_len]
    pad_shape = (*mask.shape[:-1], target_len - current_len)
    pad = torch.full(pad_shape, pad_value, dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, pad], dim=-1)


def load_audio_array(path: str, target_sr: Optional[int] = None):
    try:
        import librosa

        audio, _ = librosa.load(path, sr=target_sr, mono=True)
        return audio
    except Exception:
        import soundfile as sf

        audio, sr = sf.read(path)
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        if target_sr is not None and sr != target_sr:
            try:
                import torchaudio

                waveform = torch.tensor(audio).float().unsqueeze(0)
                audio = torchaudio.functional.resample(waveform, sr, target_sr).squeeze(0).numpy()
            except Exception:
                pass
        return audio


def patch_phi4_runtime_compat() -> None:
    try:
        from peft import PeftModel
        from peft.mapping import MODEL_TYPE_TO_PEFT_MODEL_MAPPING
    except Exception:
        pass
    else:
        MODEL_TYPE_TO_PEFT_MODEL_MAPPING["CAUSAL_LM"] = PeftModel
        try:
            from peft.utils import TaskType

            MODEL_TYPE_TO_PEFT_MODEL_MAPPING[TaskType.CAUSAL_LM] = PeftModel
        except Exception:
            pass

    try:
        from transformers.cache_utils import Cache, DynamicCache, SlidingWindowCache, StaticCache
    except Exception:
        return

    def get_usable_length(self, new_seq_length=None, layer_idx: int = 0):
        previous_seq_length = self.get_seq_length(layer_idx)
        max_length = self.get_max_cache_shape(layer_idx)
        if max_length is not None and new_seq_length is not None:
            if previous_seq_length + new_seq_length > max_length:
                return max_length - new_seq_length
        return previous_seq_length

    for cls in (Cache, DynamicCache, SlidingWindowCache, StaticCache):
        if not hasattr(cls, "get_usable_length"):
            setattr(cls, "get_usable_length", get_usable_length)


class UnsupportedEngine:
    def run(self, request: ChatCompletionRequest) -> Dict[str, Any]:
        raise HTTPException(
            status_code=501,
            detail=UNSUPPORTED_REASON or f"{MODEL_NAME} does not have a HF attention backend.",
        )


class GenericHFEngine:
    def __init__(self):
        from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            local_files_only=LOCAL_FILES_ONLY,
        )

        if LOADER == "auto_model":
            cls = AutoModel
        elif LOADER == "audio_flamingo_3":
            from transformers import AudioFlamingo3ForConditionalGeneration as cls
        elif LOADER == "music_flamingo":
            from transformers import MusicFlamingoForConditionalGeneration as cls
        elif LOADER == "voxtral":
            from transformers import VoxtralForConditionalGeneration as cls
        elif LOADER == "qwen3_omni":
            from transformers import Qwen3OmniMoeForConditionalGeneration as cls
        else:
            cls = AutoModelForCausalLM

        self.model = self._load_model(cls)
        self.model.eval()
        self.lock = threading.Lock()
        self.tokenizer = getattr(self.processor, "tokenizer", None)

    def _load_model(self, cls):
        if LOADER == "phi4mm":
            patch_phi4_runtime_compat()
        if LOADER == "qwen3_omni":
            no_split = list(getattr(cls, "_no_split_modules", None) or [])
            for name in (
                "Qwen3OmniMoeThinkerTextDecoderLayer",
                "Qwen3OmniMoeDecoderLayer",
                "Qwen3OmniMoeVisionBlock",
                "Qwen3OmniMoeAudioEncoder",
            ):
                if name not in no_split:
                    no_split.append(name)
            cls._no_split_modules = no_split

        kwargs = {
            "trust_remote_code": True,
            "local_files_only": LOCAL_FILES_ONLY,
        }
        dtype = torch_dtype_from_name(TORCH_DTYPE)
        if dtype != "auto":
            kwargs["torch_dtype"] = dtype
        else:
            kwargs["torch_dtype"] = "auto"
        if DEVICE_MAP:
            kwargs["device_map"] = DEVICE_MAP
        if ATTN_IMPLEMENTATION:
            if LOADER == "phi4mm":
                kwargs["_attn_implementation"] = ATTN_IMPLEMENTATION
            else:
                kwargs["attn_implementation"] = ATTN_IMPLEMENTATION
        if LOADER == "qwen3_omni":
            kwargs["enable_audio_output"] = False
        max_memory = parse_max_memory(MAX_MEMORY)
        if max_memory:
            kwargs["max_memory"] = max_memory
        if OFFLOAD_FOLDER:
            Path(OFFLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
            kwargs["offload_folder"] = OFFLOAD_FOLDER
        if OFFLOAD_STATE_DICT:
            kwargs["offload_state_dict"] = True
        if LOW_CPU_MEM_USAGE:
            kwargs["low_cpu_mem_usage"] = True

        attempts = [dict(kwargs)]
        if "attn_implementation" in kwargs:
            alt = dict(kwargs)
            alt["_attn_implementation"] = alt.pop("attn_implementation")
            attempts.append(alt)
        if "enable_audio_output" in kwargs:
            alt = dict(kwargs)
            alt.pop("enable_audio_output", None)
            attempts.append(alt)
            if "attn_implementation" in alt:
                alt2 = dict(alt)
                alt2["_attn_implementation"] = alt2.pop("attn_implementation")
                attempts.append(alt2)

        last_error = None
        for attempt in attempts:
            try:
                return cls.from_pretrained(MODEL_PATH, **attempt)
            except TypeError as exc:
                last_error = exc
        raise last_error

    def _prepare_generic_chat_inputs(
        self,
        messages,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
    ):
        primary_kwargs = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
            "return_dict": True,
        }
        if continue_final_message:
            primary_kwargs["continue_final_message"] = True

        if continue_final_message and LOADER == "voxtral":
            processor_kwargs = dict(primary_kwargs.get("processor_kwargs") or {})
            text_kwargs = dict(processor_kwargs.get("text_kwargs") or {})
            text_kwargs.update({
                "add_generation_prompt": add_generation_prompt,
                "continue_final_message": True,
                "return_dict": primary_kwargs["return_dict"],
                "tokenize": primary_kwargs["tokenize"],
            })
            processor_kwargs["text_kwargs"] = text_kwargs
            primary_kwargs["processor_kwargs"] = processor_kwargs

        attempts = [
            (messages, primary_kwargs),
            ([messages], primary_kwargs),
        ]
        if continue_final_message:
            fallback_kwargs = dict(primary_kwargs)
            fallback_kwargs.pop("continue_final_message", None)
            attempts.extend([
                (messages, fallback_kwargs),
                ([messages], fallback_kwargs),
            ])
        attempts.append((messages, {}))
        errors = []
        for payload, kwargs in attempts:
            try:
                inputs = self.processor.apply_chat_template(payload, **kwargs)
                if isinstance(inputs, Mapping) or hasattr(inputs, "input_ids"):
                    return inputs
                errors.append(f"apply_chat_template returned {type(inputs).__name__}")
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        raise RuntimeError(f"processor.apply_chat_template failed: {' | '.join(errors)}")

    def _inputs_with_input_ids(self, inputs, input_ids: torch.Tensor):
        attn_inputs = dict(inputs)
        target_len = int(input_ids.shape[-1])
        attn_inputs["input_ids"] = input_ids
        attn_inputs["attention_mask"] = extend_sequence_mask(
            attn_inputs.get("attention_mask"),
            target_len,
            1,
        )
        for key in ("position_ids", "cache_position"):
            value = attn_inputs.get(key)
            if torch.is_tensor(value) and int(value.shape[-1]) != target_len:
                attn_inputs.pop(key, None)
        return attn_inputs

    def _inputs_with_output_ids(self, inputs, output_ids: torch.Tensor):
        if output_ids.ndim == 1:
            output_ids = output_ids.unsqueeze(0)
        output_ids = output_ids.to(device=inputs["input_ids"].device)
        full_ids = torch.cat([inputs["input_ids"], output_ids], dim=-1)
        return self._inputs_with_input_ids(inputs, full_ids)

    def _prepare_qwen3_omni_inputs(self, messages, add_generation_prompt: bool = True):
        qwen_messages = []
        audio_paths = []
        for message in messages:
            content = []
            for item in message.get("content", []):
                if item.get("type") == "text":
                    content.append({"type": "text", "text": item.get("text", "")})
                elif item.get("type") == "audio":
                    audio_path = item.get("audio") or item.get("path")
                    content.append({"type": "audio", "audio": audio_path})
                    audio_paths.append(audio_path)
            qwen_messages.append({"role": message.get("role", "user"), "content": content})

        text = self.processor.apply_chat_template(
            qwen_messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
        )
        target_sr = getattr(getattr(self.processor, "feature_extractor", None), "sampling_rate", None)
        audios = [load_audio_array(path, target_sr=target_sr) for path in audio_paths] or None
        return self.processor(
            text=text,
            audio=audios,
            images=None,
            videos=None,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )

    def _prepare_audio_flamingo_3_inputs(self, messages, add_generation_prompt: bool = True):
        template_messages = []
        audio_paths = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                template_content = content
            else:
                template_content = []
                for item in content:
                    if item.get("type") == "text":
                        template_content.append({"type": "text", "text": item.get("text", "")})
                    elif item.get("type") == "audio":
                        audio_path = item.get("audio") or item.get("path")
                        audio_paths.append(audio_path)
                        template_content.append({"type": "audio", "path": audio_path})
            template_messages.append({
                "role": message.get("role", "user"),
                "content": template_content,
            })

        text = self.processor.apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        target_sr = getattr(getattr(self.processor, "feature_extractor", None), "sampling_rate", None)
        audios = [load_audio_array(path, target_sr=target_sr) for path in audio_paths] or None
        return self.processor(
            text=text,
            audio=audios,
            return_tensors="pt",
        )

    def _prepare_phi4_inputs(self, messages, flat_text: str, assistant_text: Optional[str] = None):
        import soundfile as sf

        audio_paths = [
            item.get("audio") or item.get("path")
            for message in messages
            for item in message.get("content", [])
            if item.get("type") == "audio"
        ]
        audio_placeholders = "".join(f"<|audio_{i + 1}|>" for i in range(len(audio_paths)))
        prompt = f"<|user|>{audio_placeholders}{flat_text}<|end|><|assistant|>"
        if assistant_text:
            prompt = f"{prompt}{assistant_text}<|end|>"
        audios = [sf.read(path) for path in audio_paths] or None
        return self.processor(text=prompt, audios=audios, return_tensors="pt")

    def _prepare_inputs(
        self,
        messages,
        flat_text: str,
        add_generation_prompt: bool = True,
        assistant_text: Optional[str] = None,
    ):
        if LOADER == "qwen3_omni":
            inputs = self._prepare_qwen3_omni_inputs(messages, add_generation_prompt=add_generation_prompt)
        elif LOADER == "audio_flamingo_3":
            inputs = self._prepare_audio_flamingo_3_inputs(messages, add_generation_prompt=add_generation_prompt)
        elif LOADER == "phi4mm":
            inputs = self._prepare_phi4_inputs(messages, flat_text, assistant_text=assistant_text)
        else:
            continue_final_message = bool(
                assistant_text is not None
                and messages
                and messages[-1].get("role") == "assistant"
            )
            inputs = self._prepare_generic_chat_inputs(
                messages,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
            )

        device = first_model_device(self.model)
        dtype = first_model_dtype(self.model)
        if LOADER in {"audio_flamingo_3", "music_flamingo"}:
            dtype = None
        return move_to_device(inputs, device, dtype)

    def _generation_kwargs(self, request: ChatCompletionRequest):
        max_new_tokens = request.max_completion_tokens or request.max_tokens or 64
        temperature = 0.0 if request.temperature is None else request.temperature
        do_sample = temperature > 0
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs["temperature"] = temperature
            if request.top_p is not None:
                kwargs["top_p"] = request.top_p
            if request.top_k is not None:
                kwargs["top_k"] = request.top_k
        if LOADER == "qwen3_omni":
            kwargs["return_audio"] = False
            kwargs["thinker_max_new_tokens"] = max_new_tokens
        if LOADER == "phi4mm":
            kwargs["num_logits_to_keep"] = 0
        return kwargs

    def _forward_with_attentions(self, inputs, request: ChatCompletionRequest):
        target_model = self.model
        forward_inputs = inputs
        if LOADER == "qwen3_omni" and hasattr(self.model, "thinker"):
            target_model = self.model.thinker
            allowed = {
                "input_ids",
                "input_features",
                "pixel_values",
                "pixel_values_videos",
                "image_grid_thw",
                "video_grid_thw",
                "attention_mask",
                "feature_attention_mask",
                "audio_feature_lengths",
                "position_ids",
                "inputs_embeds",
                "use_audio_in_video",
                "video_second_per_grid",
            }
            forward_inputs = {key: value for key, value in inputs.items() if key in allowed}

        try:
            return target_model(
                **forward_inputs,
                output_attentions=True,
                return_dict=True,
                use_cache=False,
            )
        except TypeError:
            return target_model(
                **forward_inputs,
                output_attentions=True,
                return_dict=True,
            )

    def run(self, request: ChatCompletionRequest) -> Dict[str, Any]:
        messages, temp_audio_paths, flat_text = split_openai_messages(request.messages)
        prefilled_text = final_assistant_text(messages)

        try:
            with self.lock:
                with torch.no_grad(), inference_autocast_context(self.model):
                    if prefilled_text:
                        prompt_inputs = self._prepare_inputs(
                            messages[:-1],
                            flat_text,
                            add_generation_prompt=True,
                        )
                        input_len = int(prompt_inputs["input_ids"].shape[-1]) if "input_ids" in prompt_inputs else 0
                        output_ids = encode_text_ids(
                            self.processor,
                            prefilled_text,
                            prompt_inputs["input_ids"].device,
                        )
                        attn_inputs = self._inputs_with_output_ids(prompt_inputs, output_ids)
                        outputs = self._forward_with_attentions(attn_inputs, request)
                        tokens = token_strings_from_inputs(self.processor, self.tokenizer, attn_inputs)
                        attention = summarize_attentions(
                            getattr(outputs, "attentions", None),
                            request,
                            tokens=tokens,
                            input_tokens=input_len,
                        )
                        target_len = int(attn_inputs["input_ids"].shape[-1]) if "input_ids" in attn_inputs else input_len
                        return {
                            "text": prefilled_text,
                            "prompt_tokens": input_len,
                            "completion_tokens": max(0, target_len - input_len),
                            "attention": attention,
                        }

                    inputs = self._prepare_inputs(messages, flat_text, add_generation_prompt=True)
                    input_len = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0

                    generated = self.model.generate(
                        **inputs,
                        **self._generation_kwargs(request),
                    )
                    sequences = output_ids_from_generation(generated)
                    if input_len > 0 and sequences.shape[-1] > input_len:
                        full_ids = sequences.to(device=inputs["input_ids"].device)
                        output_ids = sequences[:, input_len:]
                    else:
                        full_ids = torch.cat(
                            [inputs["input_ids"], sequences.to(device=inputs["input_ids"].device)],
                            dim=-1,
                        )
                        output_ids = sequences
                    text = decode_ids(self.processor, self.tokenizer, output_ids)

                    attn_inputs = self._inputs_with_input_ids(inputs, full_ids)
                    outputs = self._forward_with_attentions(attn_inputs, request)
                    tokens = token_strings_from_inputs(self.processor, self.tokenizer, attn_inputs)
                    attention = summarize_attentions(
                        getattr(outputs, "attentions", None),
                        request,
                        tokens=tokens,
                        input_tokens=input_len,
                    )

                    completion_tokens = int(output_ids.shape[-1])
                    return {
                        "text": text,
                        "prompt_tokens": input_len,
                        "completion_tokens": completion_tokens,
                        "attention": attention,
                    }
        finally:
            for path in temp_audio_paths:
                try:
                    os.remove(path)
                except Exception:
                    pass


class MossAttentionEngine:
    def __init__(self):
        from LALM.moss_src.src.modeling_moss_audio import MossAudioModel
        from LALM.moss_src.src.processing_moss_audio import MossAudioProcessor

        self.model = MossAudioModel.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            dtype="auto",
            device_map=DEVICE_MAP,
            local_files_only=LOCAL_FILES_ONLY,
        )
        if hasattr(self.model, "set_attn_implementation"):
            self.model.set_attn_implementation("eager")
        elif hasattr(getattr(self.model, "config", None), "_attn_implementation"):
            self.model.config._attn_implementation = "eager"
        self.model.eval()
        self.processor = MossAudioProcessor.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            enable_time_marker=True,
            local_files_only=LOCAL_FILES_ONLY,
        )
        self.lock = threading.Lock()

    def run(self, request: ChatCompletionRequest) -> Dict[str, Any]:
        from LALM.moss_src.src.audio_io import load_audio

        messages, temp_audio_paths, flat_text = split_openai_messages(request.messages)
        prefilled_text = final_assistant_text(messages)
        audio_paths = [
            item.get("audio") or item.get("path")
            for message in messages
            for item in message.get("content", [])
            if item.get("type") == "audio"
        ]
        if not audio_paths:
            raise HTTPException(status_code=400, detail="MOSS-Audio requires at least one audio input")

        try:
            raw_audios = [
                load_audio(path, sample_rate=self.processor.config.mel_sr)
                for path in audio_paths
            ]
            prompt = flat_text or "Describe this audio."

            with self.lock:
                with torch.no_grad(), inference_autocast_context(self.model):
                    inputs = self.processor(text=prompt, audios=raw_audios, return_tensors="pt")
                    inputs = move_to_device(inputs, first_model_device(self.model), first_model_dtype(self.model))
                    if inputs.get("audio_data") is not None:
                        inputs["audio_data"] = inputs["audio_data"].to(first_model_dtype(self.model))
                    inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id

                    input_len = int(inputs["input_ids"].shape[-1])
                    if prefilled_text:
                        output_ids = encode_text_ids(
                            self.processor,
                            prefilled_text,
                            inputs["input_ids"].device,
                        )
                        full_ids = torch.cat([inputs["input_ids"], output_ids], dim=-1)
                        text = prefilled_text
                    else:
                        max_new_tokens = request.max_completion_tokens or request.max_tokens or 64
                        temperature = 0.001 if not request.temperature else request.temperature

                        generated_ids = self.model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            num_beams=1,
                            temperature=temperature,
                            top_p=1.0 if request.top_p is None else request.top_p,
                            top_k=1 if request.top_k is None else request.top_k,
                            use_cache=True,
                        )
                        if generated_ids.shape[-1] > input_len:
                            full_ids = generated_ids
                            output_ids = generated_ids[:, input_len:]
                        else:
                            full_ids = torch.cat([inputs["input_ids"], generated_ids], dim=-1)
                            output_ids = generated_ids
                        text = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()

                    attn_inputs = dict(inputs)
                    target_len = int(full_ids.shape[-1])
                    attn_inputs["input_ids"] = full_ids
                    attn_inputs["attention_mask"] = extend_sequence_mask(
                        attn_inputs.get("attention_mask"),
                        target_len,
                        1,
                    )
                    attn_inputs["audio_input_mask"] = extend_sequence_mask(
                        attn_inputs.get("audio_input_mask"),
                        target_len,
                        False,
                    )
                    outputs = self.model(
                        **attn_inputs,
                        output_attentions=True,
                        return_dict=True,
                        use_cache=False,
                    )
                    attention = summarize_attentions(
                        getattr(outputs, "attentions", None),
                        request,
                        tokens=token_strings_from_inputs(self.processor, None, attn_inputs),
                        input_tokens=input_len,
                    )

                    return {
                        "text": text,
                        "prompt_tokens": input_len,
                        "completion_tokens": int(output_ids.shape[-1]),
                        "attention": attention,
                    }
        finally:
            for path in temp_audio_paths:
                try:
                    os.remove(path)
                except Exception:
                    pass


class FunAudioChatAttentionEngine:
    def __init__(self):
        import sys

        repo_path = Path(
            os.getenv(
                "FUNAUDIOCHAT_REPO_PATH",
                str(Path(__file__).resolve().parents[1] / ".external" / "Fun-Audio-Chat"),
            )
        )
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        from funaudiochat.register import register_funaudiochat
        from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor

        register_funaudiochat()
        config = AutoConfig.from_pretrained(
            MODEL_PATH,
            local_files_only=LOCAL_FILES_ONLY,
        )
        self.processor = AutoProcessor.from_pretrained(
            MODEL_PATH,
            local_files_only=LOCAL_FILES_ONLY,
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_PATH,
            config=config,
            torch_dtype=torch_dtype_from_name(TORCH_DTYPE),
            device_map=DEVICE_MAP,
            local_files_only=LOCAL_FILES_ONLY,
        )
        self.model.sp_gen_kwargs.update({"text_greedy": True, "disable_speech": True})
        language_model = getattr(self.model, "language_model", None)
        if hasattr(language_model, "set_attn_implementation"):
            language_model.set_attn_implementation("eager")
        elif hasattr(getattr(language_model, "config", None), "_attn_implementation"):
            language_model.config._attn_implementation = "eager"
        self.model.eval()
        self.lock = threading.Lock()

    def _prepare_inputs(self, messages, flat_text: str, assistant_text: Optional[str] = None):
        import librosa
        from utils.constant import AUDIO_TEMPLATE, DEFAULT_S2T_PROMPT

        audio_paths = [
            item.get("audio") or item.get("path")
            for message in messages
            for item in message.get("content", [])
            if item.get("type") == "audio"
        ]
        if not audio_paths:
            raise HTTPException(status_code=400, detail="Fun-Audio-Chat requires at least one audio input")

        user_content = AUDIO_TEMPLATE
        if flat_text:
            user_content = f"{user_content}\n{flat_text}"
        conversation = [
            {"role": "system", "content": DEFAULT_S2T_PROMPT},
            {"role": "user", "content": user_content},
        ]
        if assistant_text:
            conversation.append({"role": "assistant", "content": assistant_text})
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=assistant_text is None,
            tokenize=False,
        )
        audios = [librosa.load(path, sr=16000)[0] for path in audio_paths]
        inputs = self.processor(
            text=text,
            audio=audios,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        return move_to_device(inputs, first_model_device(self.model), first_model_dtype(self.model))

    def run(self, request: ChatCompletionRequest) -> Dict[str, Any]:
        messages, temp_audio_paths, flat_text = split_openai_messages(request.messages)
        prefilled_text = final_assistant_text(messages)

        try:
            with self.lock:
                with torch.no_grad(), inference_autocast_context(self.model):
                    if prefilled_text:
                        prompt_inputs = self._prepare_inputs(messages[:-1], flat_text)
                        input_len = int(prompt_inputs["input_ids"].shape[-1])
                        text = prefilled_text
                        completion_tokens = None
                    else:
                        inputs = self._prepare_inputs(messages, flat_text)
                        input_len = int(inputs["input_ids"].shape[-1])
                        generated = self.model.generate(
                            **inputs,
                            **self._generation_kwargs(request),
                        )
                        sequences = output_ids_from_generation(generated)
                        output_ids = sequences[:, input_len:] if sequences.shape[-1] > input_len else sequences
                        text = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
                        completion_tokens = int(output_ids.shape[-1])

                    attn_inputs = self._prepare_inputs(messages, flat_text, assistant_text=text)
                    outputs = self.model(
                        **attn_inputs,
                        output_attentions=True,
                        return_dict=True,
                        use_cache=False,
                    )
                    attention = summarize_attentions(
                        getattr(outputs, "attentions", None),
                        request,
                        tokens=token_strings_from_inputs(self.processor, None, attn_inputs),
                        input_tokens=input_len,
                    )
                    if completion_tokens is None:
                        target_len = int(attn_inputs["input_ids"].shape[-1])
                        completion_tokens = max(0, target_len - input_len)

                    return {
                        "text": text,
                        "prompt_tokens": input_len,
                        "completion_tokens": completion_tokens,
                        "attention": attention,
                    }
        finally:
            for path in temp_audio_paths:
                try:
                    os.remove(path)
                except Exception:
                    pass

    def _generation_kwargs(self, request: ChatCompletionRequest):
        max_new_tokens = request.max_completion_tokens or request.max_tokens or 64
        temperature = 0.0 if request.temperature is None else request.temperature
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
            if request.top_p is not None:
                kwargs["top_p"] = request.top_p
        return kwargs


class DestaAttentionEngine:
    def __init__(self):
        from LALM.desta.models.modeling_desta25 import DeSTA25AudioModel

        dtype = torch_dtype_from_name(TORCH_DTYPE)
        if dtype == "auto":
            dtype = torch.float32
        self.model = DeSTA25AudioModel.from_pretrained(MODEL_PATH, dtype=dtype)
        llm_model = getattr(self.model, "llm_model", None)
        if hasattr(llm_model, "set_attn_implementation"):
            llm_model.set_attn_implementation("eager")
        elif hasattr(getattr(llm_model, "config", None), "_attn_implementation"):
            llm_model.config._attn_implementation = "eager"
        self.model.to(DEVICE)
        self.model.eval()
        self.lock = threading.Lock()

    def _convert_messages(self, messages: list[dict[str, Any]], flat_text: str):
        desta_messages = [
            {
                "role": "system",
                "content": "Focus on the audio clips and instructions.",
            }
        ]
        audio_paths = []
        for message in messages:
            if message.get("role") == "system":
                continue
            text_parts = []
            current_audios = []
            for item in message.get("content", []):
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif item.get("type") == "audio":
                    path = item.get("audio") or item.get("path")
                    audio_paths.append(path)
                    current_audios.append(path)
            prompt = "\n".join(x for x in text_parts if x).strip() or flat_text
            if current_audios:
                desta_messages.append({
                    "role": "user",
                    "content": ("\n".join(["<|AUDIO|>"] * len(current_audios)) + "\n" + prompt).strip(),
                    "audios": [{"audio": p, "text": None} for p in current_audios],
                })
            else:
                desta_messages.append({"role": "user", "content": prompt})
        return desta_messages

    def run(self, request: ChatCompletionRequest) -> Dict[str, Any]:
        messages, temp_audio_paths, flat_text = split_openai_messages(request.messages)
        desta_messages = self._convert_messages(messages, flat_text)

        try:
            with self.lock:
                with torch.no_grad(), inference_autocast_context(self.model):
                    kwargs = {
                        "messages": desta_messages,
                        "do_sample": bool(request.temperature and request.temperature > 0),
                        "top_p": 1.0 if request.top_p is None else request.top_p,
                        "temperature": 0.0 if request.temperature is None else request.temperature,
                        "max_new_tokens": request.max_completion_tokens or request.max_tokens or 64,
                    }
                    kwargs["return_attention_weights"] = True

                    try:
                        outputs = self.model.generate(**kwargs)
                    except TypeError:
                        kwargs.pop("return_attention_weights", None)
                        outputs = self.model.generate(**kwargs)

                    if hasattr(outputs, "text"):
                        text = outputs.text[0] if isinstance(outputs.text, list) else str(outputs.text)
                    else:
                        text = str(outputs)
                    text = text.strip()

                    generated_ids = getattr(outputs, "generated_ids", [])
                    completion_tokens = len(generated_ids[0]) if generated_ids and isinstance(generated_ids[0], list) else 0
                    attention = summarize_attentions(
                        getattr(outputs, "attentions", None),
                        request,
                    )

                    return {
                        "text": text,
                        "prompt_tokens": 0,
                        "completion_tokens": completion_tokens,
                        "attention": attention,
                    }
        finally:
            for path in temp_audio_paths:
                try:
                    os.remove(path)
                except Exception:
                    pass


def build_engine():
    if LOADER == "unsupported":
        return UnsupportedEngine()
    if LOADER == "moss":
        return MossAttentionEngine()
    if LOADER == "fun_audio_chat":
        return FunAudioChatAttentionEngine()
    if LOADER == "desta":
        return DestaAttentionEngine()
    return GenericHFEngine()


@app.on_event("startup")
def startup_event():
    global engine
    print(f"[attention-backend] loading model={MODEL_NAME}, loader={LOADER}, path={MODEL_PATH}")
    engine = build_engine()
    print(f"[attention-backend] ready model={MODEL_NAME}")


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "loader": LOADER}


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
                "owned_by": "local-attention",
            }
        ],
    }


@app.get("/v1/attention_tensors/{payload_id}")
def get_attention_tensors(payload_id: str, request: Request):
    check_api_key(request)
    path = pop_tensor_payload_file(payload_id)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Attention tensor payload not found or expired")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store",
        },
        background=BackgroundTask(remove_tensor_payload_file, path),
    )


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest, request: Request):
    check_api_key(request)
    if req.stream:
        raise HTTPException(status_code=400, detail="stream=True is not supported by attention backend")
    if req.model != MODEL_NAME:
        raise HTTPException(status_code=404, detail=f"Model {req.model} not found. Available model: {MODEL_NAME}")
    if engine is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    release_cuda_cache_for_large_model()
    try:
        result = engine.run(req)
    finally:
        release_cuda_cache_for_large_model()
    prompt_tokens = int(result.get("prompt_tokens", 0))
    completion_tokens = int(result.get("completion_tokens", 0))
    attention = result.get("attention", {"reason": "missing"})
    return json_response({
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.get("text", ""),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "attention": attention,
    })


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    return JSONResponse(status_code=500, content={"detail": repr(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--loader", default="auto_causal_lm")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8201)
    parser.add_argument("--api-key", default=os.getenv("ATTENTION_API_KEY", "xuejiang"))
    parser.add_argument("--device-map", default=os.getenv("ATTENTION_DEVICE_MAP", "auto"))
    parser.add_argument("--device", default=os.getenv("ATTENTION_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--torch-dtype", default=os.getenv("ATTENTION_TORCH_DTYPE", "bfloat16"))
    parser.add_argument("--attn-implementation", default=os.getenv("ATTENTION_ATTN_IMPLEMENTATION", "eager"))
    parser.add_argument("--max-memory", default=os.getenv("ATTENTION_MAX_MEMORY", ""))
    parser.add_argument("--offload-folder", default=os.getenv("ATTENTION_OFFLOAD_FOLDER", ""))
    parser.add_argument("--offload-state-dict", action="store_true")
    parser.add_argument("--low-cpu-mem-usage", action="store_true")
    parser.add_argument("--unsupported-reason", default="")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    os.environ["ATTENTION_MODEL_NAME"] = args.model_name
    os.environ["ATTENTION_MODEL_PATH"] = args.model_path
    os.environ["ATTENTION_LOADER"] = args.loader
    os.environ["ATTENTION_API_KEY"] = args.api_key
    os.environ["ATTENTION_DEVICE_MAP"] = args.device_map
    os.environ["ATTENTION_DEVICE"] = args.device
    os.environ["ATTENTION_TORCH_DTYPE"] = args.torch_dtype
    os.environ["ATTENTION_ATTN_IMPLEMENTATION"] = args.attn_implementation
    os.environ["ATTENTION_MAX_MEMORY"] = args.max_memory
    os.environ["ATTENTION_OFFLOAD_FOLDER"] = args.offload_folder
    if args.offload_state_dict:
        os.environ["ATTENTION_OFFLOAD_STATE_DICT"] = "1"
    if args.low_cpu_mem_usage:
        os.environ["ATTENTION_LOW_CPU_MEM_USAGE"] = "1"
    os.environ["ATTENTION_UNSUPPORTED_REASON"] = args.unsupported_reason
    if args.local_files_only:
        os.environ["ATTENTION_LOCAL_FILES_ONLY"] = "1"
    else:
        os.environ.setdefault("ATTENTION_LOCAL_FILES_ONLY", "0")

    import uvicorn

    uvicorn.run(
        "LALM.attention_hf_server:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
