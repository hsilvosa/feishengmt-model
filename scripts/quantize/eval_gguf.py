"""Evaluate a GGUF model with llama-server (greedy) on sample.json. Usage: python eval_gguf.py <gguf> <tag> [ngl]"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from webnovel_mt import config  # noqa: E402

gguf, tag = sys.argv[1], sys.argv[2]
ngl = sys.argv[3] if len(sys.argv) > 3 else "99"
PORT = 8099
PROMPT = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
items = json.load(open(f"{config.WORK.as_posix()}/sample.json", encoding="utf-8"))

srv = subprocess.Popen([config.llama_bin("llama-server"), "-m", gguf, "-ngl", ngl, "-c", "16384", "-np", "4", "--port", str(PORT),
                        "--jinja", "--no-webui"], stdout=open(f"{config.WORK.as_posix()}/server_{tag}.log", "w"),
                       stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("server did not start")

    results, lock, ntok = {}, threading.Lock(), [0]

    def ask(it):
        if os.environ.get("GLOSS"):
            from webnovel_mt import glossary
            content = glossary.build_prompt(it["zh"], glossary.entries_for(it["zh"]))
        else:
            content = PROMPT.format(src=it["zh"])
        body = json.dumps({"messages": [{"role": "user", "content": content}], "temperature": 0,
                           "max_tokens": 700 if it["kind"] == "paragraph" else 200}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        with lock:
            results[it["id"]] = r["choices"][0]["message"]["content"].strip()
            ntok[0] += r["usage"]["completion_tokens"]

    queue = list(items)
    t0 = time.time()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                it = queue.pop()
            ask(it)

    th = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    gen_s = time.time() - t0
finally:
    srv.terminate()

stats = dict(model=gguf.split("/")[-1], load_s=0, gen_s=round(gen_s, 1), gen_tokens=ntok[0],
             tok_per_s_batched=round(ntok[0] / gen_s, 1), peak_vram_gb=0)
json.dump({"stats": stats, "hyp": results}, open(f"{config.WORK.as_posix()}/out_{tag}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(stats)
