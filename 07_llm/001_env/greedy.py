# greedy.py：不调用 generate，手写带 KV Cache 的贪心解码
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

def greedy_decode(tokenizer, model, prompt, max_new_tokens=32):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    past = None
    generated = []

    for step in range(max_new_tokens):
        with torch.inference_mode():
            if past is None:
                # 第一步：整段 prompt 送入，顺便建立 KV Cache
                outputs = model(input_ids=input_ids, use_cache=True)
            else:
                # 后续步骤：只送 1 个新 token，历史 K/V 直接复用
                outputs = model(
                    input_ids=next_token,
                    past_key_values=past,
                    use_cache=True,
                )

        past = outputs.past_key_values
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        if next_token.item() == tokenizer.eos_token_id:
            break
        generated.append(next_token.item())

    return tokenizer.decode(generated, skip_special_tokens=True)


if __name__ == "__main__":
    tok, mdl = load_model()
    print(greedy_decode(tok, mdl, "什么是注意力机制？"))
