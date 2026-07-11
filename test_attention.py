import io
import os
import torch
import base64
import requests
import matplotlib.pyplot as plt
from typing import Any
from urllib.parse import urljoin


ATTENTION_API_BASE_URL = "http://localhost:8002"
ATTENTION_API_HEADERS = {"Authorization": "Bearer xuejiang"}
ATTENTION_BACKEND_PORT = os.environ.get("LALM_ATTENTION_BACKEND_PORT", "8201")
ATTENTION_TENSOR_BASE_URL = os.environ.get(
    "ATTENTION_TENSOR_BASE_URL",
    f"http://localhost:{ATTENTION_BACKEND_PORT}"
    if ATTENTION_API_BASE_URL.rstrip("/").endswith(":8002")
    else ATTENTION_API_BASE_URL,
)


def decode_attention_tensors(
    attention: dict[str, Any],
) -> dict[int, torch.Tensor]:
    tensor_data = attention.pop("tensor_data")
    path = tensor_data.get("path")
    path_exists = bool(path and os.path.exists(path))

    if path_exists:
        try:
            payload = torch.load(path, map_location="cpu", mmap=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        finally:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    else:
        response = requests.get(
            urljoin(ATTENTION_TENSOR_BASE_URL, tensor_data["url"]),
            headers=ATTENTION_API_HEADERS,
            timeout=None,
        )
        response.raise_for_status()
        raw = response.content
        payload = torch.load(io.BytesIO(raw), map_location="cpu")
    return {
        int(layer_idx): tensor
        for layer_idx, tensor in payload["attentions"].items()
    }


def attention_inference(
    model_name: str,
    message: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    layer_indices: list[int] = [-1],
    attention_output_to_audio: bool = False,
    attention_head_mean: bool = False,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": message,
        "max_completion_tokens": max_tokens,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "attention_layer_indices": layer_indices,
        "attention_output_to_audio": attention_output_to_audio,
        "attention_head_mean": attention_head_mean,
    }

    response = requests.post(
        f"{ATTENTION_API_BASE_URL}/v1/chat/completions",
        headers=ATTENTION_API_HEADERS,
        json=payload,
        timeout=None,
    )

    response.raise_for_status()
    body = response.json()

    choice = body["choices"][0]
    usage = body["usage"]
    attention = body["attention"]
    attention_tensors = decode_attention_tensors(attention)

    return {
        "model": model_name,
        "ok": True,
        "output": choice["message"]["content"],
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "attention": attention,
        "attention_tensors": attention_tensors,
    }


def encode_audio(path: str) -> str:
    with open(path, "rb") as audio_file:
        return base64.b64encode(audio_file.read()).decode("utf-8")
    

def printable_result(result: dict[str, Any]) -> dict[str, Any]:
    output = dict(result)
    tensors = output.pop("attention_tensors")
    output["attention_tensor_shapes"] = {
        str(layer_idx): list(tensor.shape)
        for layer_idx, tensor in tensors.items()
    }
    return output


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

MODEL_AUDIO_BOUNDARY_TOKENS = {
    "audio-flamingo-3": {"<|sound_bos|>", "<|sound_eos|>"},
    "audio-flamingo-next": {"<|sound_bos|>", "<|sound_eos|>"},
    "fun-audio-chat": {"<|audio_bos|>", "<|audio_eos|>"},
    "midashenglm": {"<|audio_bos|>", "<|audio_eos|>"},
    "qwen3-omni": {"<|audio_start|>", "<|audio_end|>"},
    "voxtral-mini": {"[BEGIN_AUDIO]", "[END_AUDIO]"},
    "voxtral-small": {"[BEGIN_AUDIO]", "[END_AUDIO]"},
}

OUTPUT_TRAILING_TOKENS = {
    "<|im_end|>",
    "<|end|>",
    "<|eot_id|>",
    "</s>",
    "Ċ",
    "\n",
}


def audio_token_indices(
    tokens: list[str],
    model_name: str,
    include_boundaries: bool = False,
) -> list[int]:
    audio_tokens = set(MODEL_AUDIO_TOKENS[model_name])
    if include_boundaries:
        audio_tokens.update(MODEL_AUDIO_BOUNDARY_TOKENS[model_name])

    return [idx for idx, token in enumerate(tokens) if token in audio_tokens]


def output_token_indices(
    tokens: list[str],
    input_tokens: int,
    trim_special: bool = True,
) -> list[int]:
    indices = list(range(input_tokens, len(tokens)))

    if trim_special:
        while tokens[indices[-1]] in OUTPUT_TRAILING_TOKENS:
            indices.pop()
    return indices


def output_to_audio_attention(
    result: dict[str, Any],
    layer_idx: int,
    include_audio_boundaries: bool = False,
    trim_output_special: bool = True,
) -> dict[str, Any]:
    tensor = result["attention_tensors"][layer_idx]
    tokens = result["attention"]["tokens"]
    reduction = result["attention"].get("reduction", {})
    if reduction.get("output_to_audio"):
        output_indices = reduction["output_indices"]
        audio_indices = reduction["audio_indices"]
        weights = tensor.float()
        if weights.ndim == 2:
            weights = weights.unsqueeze(0)
    else:
        output_indices = output_token_indices(
            tokens,
            input_tokens=result["input_tokens"],
            trim_special=trim_output_special,
        )
        audio_indices = audio_token_indices(
            tokens,
            model_name=result["model"],
            include_boundaries=include_audio_boundaries,
        )
        weights = tensor[:, output_indices, :][:, :, audio_indices].float()
    return {
        "layer_idx": layer_idx,
        "weights": weights,
        "output_indices": output_indices,
        "audio_indices": audio_indices,
        "output_tokens": [tokens[idx] for idx in output_indices],
        "audio_tokens": [tokens[idx] for idx in audio_indices],
        "audio_attention_mass": weights.sum(dim=-1),
        "mean_audio_attention_mass": weights.sum(dim=-1).mean(dim=0),
    }


def tick_positions(size: int, max_ticks: int) -> list[int]:
    return torch.linspace(0, size - 1, min(max_ticks, size)).long().unique().tolist()


def plot_attention_heatmaps(
    result: dict[str, Any],
    title: str,
    layer_indices: list[int] | None = None,
    cmap: str = "viridis",
    subplot_size: float = 2.2,
) -> None:
    attention_tensors = result["attention_tensors"]
    layer_indices = layer_indices or sorted(attention_tensors)
    first_tensor = attention_tensors[layer_indices[0]]
    num_heads = 1 if first_tensor.ndim == 2 else int(first_tensor.shape[0])

    num_rows = len(layer_indices)
    fig, axes = plt.subplots(
        num_rows,
        num_heads,
        figsize=(num_heads * subplot_size, num_rows * subplot_size),
        squeeze=False,
        constrained_layout=True,
    )

    first_block = output_to_audio_attention(result, layer_indices[0])
    for row, layer_idx in enumerate(layer_indices):
        block = output_to_audio_attention(result, layer_idx)
        weights = block["weights"]
        output_tokens = block["output_tokens"]
        audio_indices = block["audio_indices"]
        x_ticks = tick_positions(len(audio_indices), 6)
        y_ticks = list(range(len(output_tokens)))

        for head_idx in range(num_heads):
            col = head_idx
            ax = axes[row][col]
            image = weights[head_idx].numpy()
            ax.imshow(image, cmap=cmap, aspect="auto")
            if row == num_rows - 1:
                ax.set_xticks(x_ticks)
                ax.set_xticklabels([str(idx) for idx in x_ticks], fontsize=6)
            else:
                ax.set_xticks([])

            if col == num_heads - 1:
                ax.set_yticks(y_ticks)
                ax.set_yticklabels(output_tokens, fontsize=6)
                ax.yaxis.tick_right()
            else:
                ax.set_yticks([])

            if row == 0:
                title = "head mean" if first_tensor.ndim == 2 else f"head {head_idx}"
                ax.set_title(title, fontsize=8)
            if col == 0:
                ax.set_ylabel(f"layer {layer_idx}", fontsize=8)

    fig.suptitle(
        f"{title} "
        f"({len(first_block['output_indices'])} output tokens x "
        f"{len(first_block['audio_indices'])} audio tokens)"
    )
    fig.supxlabel("audio token position in audio span")
    plt.show()
    # plt.savefig(f"logs/{result['model']}.png")


if __name__ == "__main__":
    LAYER_COUNTS = {
        "audio-flamingo-3": 28,
        # "audio-flamingo-next": 28,
        # "fun-audio-chat": 36,
        # "phi-4": 32,
        # "qwen3-omni": 48,
        # "voxtral-mini": 30,
        # "voxtral-small": 40,
        # "midashenglm": 28,
        # # "desta2p5": 32,
        # "moss-audio-4b-instruct": 36,
        # "moss-audio-8b-instruct": 36,
    }
    PROMPT = "Transcripe the speech."
    AUDIO_PATH = "/home/user/work/attention/data/audio_examples/sample.mp3"

    message = [{
        "role": "user",
        "content": [
            {"type": "text", "text": PROMPT},
            {"type": "audio", "path": AUDIO_PATH}
        ]
    }]

    for model_name, layer_cnt in LAYER_COUNTS.items():
        requested_layer_indices = [0, layer_cnt-1]
        result = attention_inference(
            model_name, 
            message, 
            layer_indices=requested_layer_indices,
        )
        # print(printable_result(result))  # for quick debug output.
        print(result)
        # plot_attention_heatmaps(
        #     result,
        #     title=f"{model_name} output-to-audio attention",
        # )
