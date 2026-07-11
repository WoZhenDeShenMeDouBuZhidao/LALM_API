# LALM API

OpenAI-compatible API wrappers for several local audio-language models (LALMs).
The project provides two JIT managers:

- `lalm_jit_manager.py`: fast normal inference. It launches one backend at a
  time from `serve_cmd.md`, usually through vLLM.
- `attention_jit_manager.py`: attention extraction. It launches one Hugging
  Face/eager backend at a time from `attention_serve_cmd.md` and returns
  selected attention tensors.

MIMO is not included. DeSTA is supported for normal inference through the
custom `LALM.desta2p5` FastAPI backend; DeSTA attention extraction is still
kept out of the verified attention workflow.

## Supported Models

| model | normal inference | attention | text decoder layers |
|---|---|---|---:|
| `audio-flamingo-3` | vLLM | HF eager | 28 |
| `audio-flamingo-next` | vLLM | HF eager | 28 |
| `fun-audio-chat` | vLLM | HF eager | 36 |
| `phi-4` | vLLM | HF eager | 32 |
| `qwen3-omni` | vLLM | HF eager | 48 |
| `voxtral-mini` | vLLM | HF eager | 30 |
| `voxtral-small` | vLLM | HF eager | 40 |
| `midashenglm` | custom FastAPI | HF eager | 28 |
| `desta2p5` | custom FastAPI | not verified | N/A |
| `moss-audio-4b-instruct` | custom FastAPI | HF eager | 36 |
| `moss-audio-8b-instruct` | custom FastAPI | HF eager | 36 |

Layer counts are decoder attention layers returned by
`attention.total_layers`, not audio encoder layers.

## Repository Layout

```text
LALM/
  attention_hf_server.py       # HF/eager attention backend
  desta2p5.py                  # custom DeSTA normal-inference backend
  midashenglm.py               # custom normal-inference backend
  moss.py                      # custom MOSS normal-inference backend
  moss_src/                    # vendored MOSS-Audio code used by moss.py
.external/Fun-Audio-Chat/      # vendored FunAudioChat remote-code shim
attention_jit_manager.py       # JIT manager for attention API, port 8002
lalm_jit_manager.py            # JIT manager for normal API, port 8000
serve_cmd.md                   # backend commands for normal inference
attention_serve_cmd.md         # backend commands for attention inference
test_lalm.py                   # normal inference smoke test
test_attention.py              # attention extraction helpers and smoke test
envs/                          # conda environment templates
```

The model weights are not part of this repository. Download them separately and
edit `serve_cmd.md` / `attention_serve_cmd.md` if your local paths differ.
`LALM/moss_src` is vendored from OpenMOSS/MOSS-Audio around commit `2c9984b`
with local compatibility edits.

## Hardware Assumptions

This repo was developed on Linux with CUDA GPUs. The default commands assume:

- two CUDA GPUs for large vLLM models;
- local model weights under `/home/user/model/...`;
- API key `xuejiang` for local testing;
- normal manager on port `8000`, normal backend on `8101`;
- attention manager on port `8002`, attention backend on `8201`.

Change these values before running in another environment.

## Environment Setup

Create the environments you need:

```bash
conda env create -f envs/manager.yml
conda env create -f envs/vllm.yml
conda env create -f envs/attn.yml
conda env create -f envs/attn-funaudio.yml
conda env create -f envs/attn-moss.yml
```

The command files currently use these environment names:

- `vllm`: vLLM models and Qwen/Voxtral/Audio-Flamingo attention backends.
- `attn`: Phi-4, MiDashengLM, DeSTA, and client-side utilities.
- `attn-funaudio`: FunAudioChat attention backend. This keeps its older
  `transformers` version isolated.
- `attn-moss`: MOSS-Audio backends.
- `lalm-manager`: optional lightweight manager/client environment.

The exact `vllm` environment used during testing was a development build:
`0.23.1rc1.dev224+g183a430c1`. If that commit does not build on your machine,
install a compatible vLLM release and update `serve_cmd.md`.

## Model Paths

Default paths in the command files:

```text
/home/user/model/nvidia/audio-flamingo-3-hf
/home/user/model/nvidia/audio-flamingo-next-hf
/home/user/model/FunAudioLLM/Fun-Audio-Chat-8B
/home/user/model/microsoft/Phi-4-multimodal-instruct
/home/user/model/Qwen/Qwen3-Omni-30B-A3B-Instruct
/home/user/model/mistralai/Voxtral-Mini-3B-2507
/home/user/model/mistralai/Voxtral-Small-24B-2507
/home/user/model/mispeech/midashenglm-7b-1021-bf16
DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B
/home/user/model/OpenMOSS-Team/MOSS-Audio-4B-Instruct
/home/user/model/OpenMOSS-Team/MOSS-Audio-8B-Instruct
```

For offline/local use, keep `--local-files-only` in the command files. For a
fresh machine, download the model snapshots first or remove that flag.

## Normal Inference API

Start the normal JIT manager:

```bash
conda activate lalm-manager
export LALM_API_KEY=xuejiang
uvicorn lalm_jit_manager:app --host 0.0.0.0 --port 8000
```

If another local process already uses backend port `8101`, set
`LALM_BACKEND_PORT` before starting the manager. The manager rewrites the
backend command `--port` value from `serve_cmd.md` at launch time:

```bash
export LALM_BACKEND_PORT=8102
```

The manager reads `serve_cmd.md`. On each request it loads the requested model,
proxies the OpenAI-compatible request to the backend, and unloads/switches as
needed.

Smoke test:

```bash
conda activate lalm-manager
python test_lalm.py
```

Edit `AUDIO_PATH` in `test_lalm.py` before running on another machine.
The normal smoke test includes `desta2p5`; DeSTA may download from Hugging Face
unless you have cached the model locally.

## Attention API

Start the attention JIT manager:

```bash
conda activate lalm-manager
export LALM_API_KEY=xuejiang
export LALM_ATTENTION_IDLE_UNLOAD_SEC=600
uvicorn attention_jit_manager:app --host 0.0.0.0 --port 8002
```

The manager reads `attention_serve_cmd.md`. The backend computes attention over
input plus generated output tokens. Attention tensors are written to a local
temporary file, usually under `/dev/shm/lalm_attention_tensors`, and the client
loads that file directly when client and server are on the same machine.

Basic usage:

```python
from test_attention import attention_inference

message = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Transcribe the speech briefly."},
        {"type": "audio", "path": "/absolute/path/to/audio.wav"},
    ],
}]

result = attention_inference(
    "qwen3-omni",
    message,
    max_tokens=16,
    layer_indices=list(range(48)),
    attention_output_to_audio=True,
    attention_head_mean=True,
)

attention_tensors = result["attention_tensors"]
tokens = result["attention"]["tokens"]
```

Run attention client scripts from an environment with PyTorch installed, for
example `attn`, because tensor payloads are loaded with `torch.load`.

Useful attention options:

- `layer_indices`: selected decoder layers. Use `list(range(layer_count))` for
  all layers.
- `attention_output_to_audio=False`: return full attention matrices by default.
  Set `True` to return only output-token to audio-token attention.
- `attention_head_mean=False`: keep all heads by default. Set `True` to average
  over the head dimension.

Tensor shapes:

- default: `(heads, seq_len, seq_len)`
- `attention_output_to_audio=True`: `(heads, output_tokens, audio_tokens)`
- `attention_head_mean=True`: `(seq_len, seq_len)`
- both options enabled: `(output_tokens, audio_tokens)`

## Manager Endpoints

Both managers expose:

```bash
curl -H "Authorization: Bearer xuejiang" http://localhost:8000/manager/status
curl -X POST -H "Authorization: Bearer xuejiang" http://localhost:8000/manager/unload
curl -X POST -H "Authorization: Bearer xuejiang" http://localhost:8000/manager/load/qwen3-omni
curl -H "Authorization: Bearer xuejiang" http://localhost:8000/manager/logs/qwen3-omni
```

Use port `8002` for the attention manager.

## Notes

- Use absolute audio paths for `{"type": "audio", "path": ...}` when the client
  and server run on the same machine.
- Use OpenAI-style base64 `input_audio` when the client and server are on
  different machines.
- Qwen3-Omni attention uses conservative CPU offload settings in
  `attention_serve_cmd.md` to avoid OOM during eager attention forward.
- Attention output can be very large. Prefer `attention_output_to_audio=True`
  and/or `attention_head_mean=True` when full matrices are not required.
