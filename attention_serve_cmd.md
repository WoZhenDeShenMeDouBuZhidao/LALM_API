### `audio-flamingo-3`
```bash
conda run --no-capture-output -n vllm python -m LALM.attention_hf_server \
  --model-name audio-flamingo-3 \
  --model-path /home/user/model/nvidia/audio-flamingo-3-hf \
  --loader audio_flamingo_3 \
  --device-map auto \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `audio-flamingo-next`
```bash
conda run --no-capture-output -n vllm python -m LALM.attention_hf_server \
  --model-name audio-flamingo-next \
  --model-path /home/user/model/nvidia/audio-flamingo-next-hf \
  --loader music_flamingo \
  --device-map auto \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `fun-audio-chat`
```bash
conda run --no-capture-output -n attn-funaudio python -m LALM.attention_hf_server \
  --model-name fun-audio-chat \
  --model-path /home/user/model/FunAudioLLM/Fun-Audio-Chat-8B \
  --loader fun_audio_chat \
  --device-map cuda:1 \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `phi-4`
```bash
conda run --no-capture-output -n attn python -m LALM.attention_hf_server \
  --model-name phi-4 \
  --model-path /home/user/model/microsoft/Phi-4-multimodal-instruct \
  --loader phi4mm \
  --device-map cuda \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `qwen3-omni`
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True conda run --no-capture-output -n vllm python -m LALM.attention_hf_server \
  --model-name qwen3-omni \
  --model-path /home/user/model/Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --loader qwen3_omni \
  --device-map auto \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --max-memory 0=20GiB,1=20GiB,cpu=200GiB \
  --offload-folder /tmp/lalm_attention_offload/qwen3-omni \
  --offload-state-dict \
  --low-cpu-mem-usage \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `voxtral-mini`
```bash
conda run --no-capture-output -n vllm python -m LALM.attention_hf_server \
  --model-name voxtral-mini \
  --model-path /home/user/model/mistralai/Voxtral-Mini-3B-2507 \
  --loader voxtral \
  --device-map auto \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `voxtral-small`
```bash
conda run --no-capture-output -n vllm python -m LALM.attention_hf_server \
  --model-name voxtral-small \
  --model-path /home/user/model/mistralai/Voxtral-Small-24B-2507 \
  --loader voxtral \
  --device-map auto \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `midashenglm`
```bash
conda run --no-capture-output -n attn python -m LALM.attention_hf_server \
  --model-name midashenglm \
  --model-path /home/user/model/mispeech/midashenglm-7b-1021-bf16 \
  --loader auto_causal_lm \
  --device-map balanced \
  --torch-dtype bfloat16 \
  --attn-implementation eager \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `desta2p5`
```bash
conda run --no-capture-output -n attn python -m LALM.attention_hf_server \
  --model-name desta2p5 \
  --model-path DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B \
  --loader desta \
  --device cuda:1 \
  --torch-dtype float32 \
  --api-key xuejiang \
  --port 8201
```

### `moss-audio-4b-instruct`
```bash
conda run --no-capture-output -n attn-moss python -m LALM.attention_hf_server \
  --model-name moss-audio-4b-instruct \
  --model-path /home/user/model/OpenMOSS-Team/MOSS-Audio-4B-Instruct \
  --loader moss \
  --device-map cuda:1 \
  --torch-dtype bfloat16 \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

### `moss-audio-8b-instruct`
```bash
conda run --no-capture-output -n attn-moss python -m LALM.attention_hf_server \
  --model-name moss-audio-8b-instruct \
  --model-path /home/user/model/OpenMOSS-Team/MOSS-Audio-8B-Instruct \
  --loader moss \
  --device-map cuda:1 \
  --torch-dtype bfloat16 \
  --api-key xuejiang \
  --port 8201 \
  --local-files-only
```

"""
export LALM_API_KEY="xuejiang"
export LALM_ATTENTION_IDLE_UNLOAD_SEC=5
uvicorn attention_jit_manager:app \
  --host 0.0.0.0 \
  --port 8002
"""
