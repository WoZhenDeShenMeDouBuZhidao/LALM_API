### `audio-flamingo-3`
```bash
conda run --no-capture-output -n vllm vllm serve ~/model/nvidia/audio-flamingo-3-hf \
    --host 127.0.0.1 --port 8101 --served-model-name audio-flamingo-3 --tensor-parallel-size 2 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --cpu-offload-gb 0 \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang
```

### `audio-flamingo-next`
```bash
conda run --no-capture-output -n vllm vllm serve ~/model/nvidia/audio-flamingo-next-hf \
    --host 127.0.0.1 --port 8101 --served-model-name audio-flamingo-next --tensor-parallel-size 2 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --cpu-offload-gb 0 \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang
```

### `fun-audio-chat`
```bash
conda run --no-capture-output -n vllm vllm serve ~/model/FunAudioLLM/Fun-Audio-Chat-8B \
    --host 127.0.0.1 --port 8101 --served-model-name fun-audio-chat --tensor-parallel-size 2 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --cpu-offload-gb 0 \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang
```

### `phi-4`
```bash
conda run --no-capture-output -n attn vllm serve ~/model/microsoft/Phi-4-multimodal-instruct \
    --host 127.0.0.1 --port 8101 --served-model-name phi-4 --tensor-parallel-size 2 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --cpu-offload-gb 0 \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang --trust_remote_code
```

### `qwen3-omni`
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True conda run --no-capture-output -n vllm \
    vllm serve ~/model/Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --host 127.0.0.1 --port 8101 --served-model-name qwen3-omni --tensor-parallel-size 2 --max-num-seqs 1 \
    --dtype bfloat16 --gpu-memory-utilization 0.9 --cpu-offload-gb 2 --kv-offloading-size 64 --disable-hybrid-kv-cache-manager \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang
```

### `voxtral-mini`
```bash
conda run --no-capture-output -n vllm vllm serve ~/model/mistralai/Voxtral-Mini-3B-2507 \
    --host 127.0.0.1 --port 8101 --served-model-name voxtral-mini --tensor-parallel-size 2 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --cpu-offload-gb 0 \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang --trust_remote_code
```

### `voxtral-small`
```bash
conda run --no-capture-output -n vllm vllm serve ~/model/mistralai/Voxtral-Small-24B-2507 \
    --host 127.0.0.1 --port 8101 --served-model-name voxtral-small --tensor-parallel-size 2 --max-num-seqs 1 \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --cpu-offload-gb 0 \
    --max-model-len 4096 --override-generation-config '{"temperature": 0.0}' --limit-mm-per-prompt '{"audio": 1}' \
    --api-key xuejiang --trust_remote_code
```

### `midashenglm`
```bash
conda run --no-capture-output -n attn uvicorn LALM.midashenglm:app --host 0.0.0.0 --port 8101
```

### `desta2p5`
```bash
conda run --no-capture-output -n attn uvicorn LALM.desta2p5:app --host 0.0.0.0 --port 8101
```

### `moss-audio-4b-instruct`
```bash
conda run --no-capture-output -n attn-moss python -m LALM.moss \
  --model-size 4b \
  --device-map cuda:1 \
  --api-key xuejiang \
  --port 8101 \
  --local-files-only
```

### `moss-audio-8b-instruct`
```bash
conda run --no-capture-output -n attn-moss python -m LALM.moss \
  --model-size 8b \
  --device-map cuda:1 \
  --api-key xuejiang \
  --port 8101 \
  --local-files-only
```

"""
export LALM_API_KEY="xuejiang"

uvicorn lalm_jit_manager:app \
  --host 0.0.0.0 \
  --port 8000

# 看目前 loaded 哪個 model
curl http://localhost:8000/manager/status

# 手動 preload
curl -X POST http://localhost:8000/manager/load/qwen3-omni

# 手動 unload
curl -X POST http://localhost:8000/manager/unload

# 看某個 model 的 log tail
curl http://localhost:8000/manager/logs/qwen3-omni
"""
