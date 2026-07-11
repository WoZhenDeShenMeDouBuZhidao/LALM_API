import time
import json
import base64
from openai import OpenAI


def encode_audio(path):
    with open(path, "rb") as audio_file:
        return base64.b64encode(audio_file.read()).decode("utf-8")
    

def inference(model_name, message, max_tokens=1024, temperature=0.0):
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="xuejiang" 
    )

    start_time = time.time()
    completion = client.chat.completions.create(
        model=model_name,
        messages=message,
        max_completion_tokens=max_tokens,
        max_tokens=max_tokens,
        temperature=temperature
    )
    end_time = time.time() - start_time

    return {
        "model": model_name,
        "time": end_time,
        "output": completion.choices[0].message.content,
        "input_tokens": completion.usage.prompt_tokens,
        "output_tokens": completion.usage.completion_tokens
    }

if __name__ == "__main__":
    MODEL_NAMES = [
        "audio-flamingo-3",
        "audio-flamingo-next",
        "fun-audio-chat",
        "phi-4",
        "qwen3-omni",
        "voxtral-mini",
        "voxtral-small",
        "midashenglm",
        "desta2p5", # > 1 min audio may truncate, input_tokens not accurate
        "moss-audio-4b-instruct",
        "moss-audio-8b-instruct",
    ]
    PROMPT = "Briefly summarize the input speech."
    AUDIO_PATH = "/home/user/work/attention/data/audio_examples/150.wav"

    message = [{
        "role": "user",
        "content": [
            {"type": "text", "text": PROMPT},
            {
                "type": "input_audio",
                "input_audio": {"data": encode_audio(AUDIO_PATH), "format": "wav"}
            }
        ]
    }]

    for model_name in MODEL_NAMES:
        result = inference(model_name, message)
        print(json.dumps(result, ensure_ascii=False, indent=4))
