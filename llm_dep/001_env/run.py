# run.py：Qwen3-1.7B 最小推理脚本，8GB 显存可跑
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "llm_dep/models/Qwen3-0.6B"

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype="auto",        # 新版 transformers 用 dtype，旧版写 torch_dtype
        device_map="auto",   # 需要安装 accelerate
        use_kernels=False,
    )
    model.eval()
    return tokenizer, model

def chat(tokenizer, model, prompt, max_new_tokens=64):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,   # Qwen3 关闭思考模式，避免 64 个 token 全花在思考段
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # 贪心解码，输出确定
            pad_token_id=tokenizer.eos_token_id,
        )

    # 只取新生成的部分，不把 prompt 原样吐回来
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

if __name__ == "__main__":
    tok, mdl = load_model()
    print(chat(tok, mdl, "用一句话解释什么是 KV Cache。"))
    print("显存峰值: %.2f GiB" % (torch.cuda.max_memory_allocated() / 1024**3))
