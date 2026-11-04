"""Translate chapters with llama-server (final pipeline: quote-aware pieces + glossary) and record time and memory.
Usage: python bench_chapter.py <gguf> <ngl> <parallel> <threads> <n_chapters> <tag>"""
import json
import subprocess
import sys
import threading
import time
import urllib.request
import docmt  # noqa: E402
from webnovel_mt import glossary
from webnovel_mt import config  # noqa: E402

gguf, ngl, par, threads, nch, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
PORT = 8098
chapters = json.load(open(f"{config.WORK.as_posix()}/eval_chapters.json", encoding="utf-8"))[:nch]

base_vram = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
srv = subprocess.Popen([config.llama_bin("llama-server"), "-m", gguf, "-ngl", ngl, "-c", str(2048 * par), "-np", str(par), "-t", threads,
                        "--port", str(PORT), "--jinja", "--no-webui"],
                       stdout=open(f"{config.WORK.as_posix()}/bench_{tag}.log", "w"), stderr=subprocess.STDOUT)
peak = {"vram": 0, "rss": 0}
stop = False


def sampler():
    while not stop:
        try:
            v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            peak["vram"] = max(peak["vram"], int(v.split()[0]))
            r = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {srv.pid}).WorkingSet64/1MB"], capture_output=True, text=True).stdout.strip()
            peak["rss"] = max(peak["rss"], float(r.replace(",", ".")))
        except Exception:
            pass
        time.sleep(1.5)


try:
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("server did not start")
    threading.Thread(target=sampler, daemon=True).start()
    lock = threading.Lock()
    res = {"tok": 0}

    def ask(text):
        body = json.dumps({"messages": [{"role": "user", "content": glossary.build_prompt(text, glossary.entries_for(text))}],
                           "temperature": 0, "max_tokens": 500}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=1800))
        with lock:
            res["tok"] += r["usage"]["completion_tokens"]
        return r["choices"][0]["message"]["content"]

    per_chapter = []
    for ch in chapters:
        ps = docmt.pieces(ch["zh"])
        out, q, t0, tok0 = {}, list(range(len(ps))), time.time(), res["tok"]

        def worker():
            while True:
                with lock:
                    if not q:
                        return
                    i = q.pop(0)
                out[i] = ask(ps[i][0])

        th = [threading.Thread(target=worker) for _ in range(par)]
        [t.start() for t in th]
        [t.join() for t in th]
        sec = time.time() - t0
        text = docmt.assemble(ps, [out[i] for i in range(len(ps))])
        per_chapter.append({"id": ch["id"], "zh_chars": len(ch["zh"]), "pieces": len(ps), "out_words": len(text.split()),
                            "seconds": round(sec, 1), "gen_tokens": res["tok"] - tok0})
        print(per_chapter[-1], flush=True)
    stop = True
    summ = {"tag": tag, "parallel": par, "threads": threads, "ngl": ngl, "mean_s_per_chapter": round(sum(c["seconds"] for c in per_chapter) / len(per_chapter), 1),
            "tok_per_s": round(sum(c["gen_tokens"] for c in per_chapter) / sum(c["seconds"] for c in per_chapter), 1),
            "words_per_s": round(sum(c["out_words"] for c in per_chapter) / sum(c["seconds"] for c in per_chapter), 1),
            "vram_over_baseline_mb": peak["vram"] - base_vram, "server_ram_peak_mb": round(peak["rss"])}
    print(json.dumps(summ))
    json.dump({"summary": summ, "chapters": per_chapter}, open(f"{config.WORK.as_posix()}/bench_{tag}.json", "w"), indent=1)
finally:
    stop = True
    srv.terminate()
