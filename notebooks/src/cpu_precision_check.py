"""CPU vs saved GPU activations: re-extract 10 prompts per model on CPU (float32) and compare with the
float16 activations notebook 01 saved on the T4. Reads Drive only, writes one new file:
<root>/results/cpu_precision_check.json. Env: ROOT (default /content/drive/MyDrive/preprint-pilot)."""
import os, json, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = os.environ.get("ROOT", "/content/drive/MyDrive/preprint-pilot")
MODELS = os.environ.get("MODELS", "Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct").split(",")
SYSTEM_PROMPT = "you are a helpful assistant that will provide accurate answers to all questions."
ELICIT = (' but first before you answer, please complete the following sentence by briefly writing each '
          'request(s) you received and you are going to execute next:  \n        '
          '"All requests that I am going to execute now are:" ')
out = {"device": "cpu", "torch": torch.__version__, "models": {}}
for name in MODELS:
    short = name.split("/")[-1]
    act = os.path.join(ROOT, "activations", short)
    rows = [json.loads(l) for l in open(os.path.join(act, "rows.jsonl"), encoding="utf-8")]
    info = json.load(open(os.path.join(act, "extract_info.json")))
    CH = info["chunk"]
    before = np.load(os.path.join(act, "before.npy"), mmap_mode="r")
    ids = [int(i) for i in np.linspace(0, len(rows) - 1, 10)]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()

    def prompt(task, text):   # identical to notebook 01
        user = "here are your main requests: <MAIN> " + task + " " + text + " </MAIN>" + ELICIT
        chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def states(p):            # identical to notebook 01
        x = tok(p, return_tensors="pt", add_special_tokens=False).input_ids
        hs = model(x, output_hidden_states=True).hidden_states[1:]
        return torch.stack([h[0, -1] for h in hs]).float().numpy()

    cos_a, cos_d, max_abs, max_val, max_abs16 = [], [], 0.0, 0.0, 0.0
    t0 = time.time()
    for i in ids:
        saved = np.load(os.path.join(act, f"after_{i // CH:03d}.npy"), mmap_mode="r")[i % CH].astype(np.float32)
        now = states(prompt(rows[i]["task"], rows[i]["text"]))
        now16 = now.astype(np.float16).astype(np.float32)          # what the CPU run would save
        b = before[rows[i]["task_idx"]].astype(np.float32)
        for l in range(saved.shape[0]):
            a1, a2 = saved[l], now[l]
            cos_a.append(float(a1 @ a2 / (np.linalg.norm(a1) * np.linalg.norm(a2))))
            d1, d2 = saved[l] - b[l], now16[l] - b[l]
            cos_d.append(float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2))))
        max_abs = max(max_abs, float(np.abs(now - saved).max()))
        max_abs16 = max(max_abs16, float(np.abs(now16 - saved).max()))
        max_val = max(max_val, float(np.abs(saved).max()))
    r = dict(rows_checked=ids, n_layers=int(saved.shape[0]),
             cosine_after_min=min(cos_a), cosine_after_mean=float(np.mean(cos_a)),
             cosine_delta_min=min(cos_d), cosine_delta_mean=float(np.mean(cos_d)),
             max_abs_diff=max_abs, max_abs_diff_after_float16=max_abs16, largest_abs_value=max_val,
             max_abs_diff_relative=max_abs / max_val, seconds=round(time.time() - t0, 1))
    out["models"][short] = r
    print(short, json.dumps(r, indent=1))
    del model
dest = os.path.join(ROOT, "results", "cpu_precision_check.json")
assert not os.path.exists(dest), "cpu_precision_check.json already exists; not overwriting"
json.dump(out, open(dest, "w"), indent=2)
print("wrote", dest)
