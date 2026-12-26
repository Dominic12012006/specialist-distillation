"""Merge an A1 adapter, quantize it with a pinned llama.cpp and evaluate the GGUF through the unchanged tool loop."""

import concurrent.futures
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from a1 import experiments as X

TAG = "b13718"
RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/"
ARCHIVES = {f"llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz": "6b957dfd604038f21d3173ef71cf99f723b7f87168b056dab8a62518e65ee7f7",
            f"cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz": "b6ed884abfb3e0633dfce4ee9fe3c7ec37faa0664b7b5277a007f95b971b7c95"}
SOURCE = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{TAG}.tar.gz"


def _download(url, target, digest=None):
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as sink:
        shutil.copyfileobj(response, sink)
    if digest and X.sha256_file(target) != digest:
        target.unlink()
        raise RuntimeError(f"{target.name} does not match the pinned hash")


def prepare_llama_cpp(folder):
    """Download binaries and converter once (locked: two workers may ask at the same time)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / "READY").exists():
            for name, digest in ARCHIVES.items():
                _download(RELEASE + name, folder / name, digest)
                with tarfile.open(folder / name) as archive:
                    archive.extractall(folder / "bin", filter="data")
                (folder / name).unlink()
            _download(SOURCE, folder / "source.tar.gz")
            with tarfile.open(folder / "source.tar.gz") as archive:
                archive.extractall(folder / "source", filter="data")
            (folder / "READY").write_text(TAG)
    find = lambda root, name: next((folder / root).rglob(name))        # noqa: E731
    libraries = sorted({str(p.parent) for p in (folder / "bin").rglob("*.so*")})
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join(libraries + [os.environ.get("LD_LIBRARY_PATH", "")])}
    tools = {"server": find("bin", "llama-server"), "quantize": find("bin", "llama-quantize"), "convert": find("source", "convert_hf_to_gguf.py"), "env": env}
    check = subprocess.run([str(tools["server"]), "--version"], env=env, capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(f"the llama.cpp binary does not run on this machine: {check.stderr[-500:]}")
    return tools


def http_generate(port, max_new_tokens, parallel, timings=None, timeout=600):
    def one(prompt):
        body = {"prompt": prompt, "n_predict": max_new_tokens, "temperature": 0, "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": False}
        request = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
        if timings is not None:
            timings.append(reply.get("timings", {}))
        return reply["content"]

    def generate(prompts):
        with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
            return list(pool.map(one, prompts))
    return generate


class Server:
    def __init__(self, tools, model, port, parallel, context, log_path, gpu_layers=99):
        self.log = open(log_path, "a")
        self.process = subprocess.Popen([str(tools["server"]), "-m", str(model), "--port", str(port), "-np", str(parallel), "-c", str(parallel * context),
                                         "-ngl", str(gpu_layers)], env=tools["env"], stdout=self.log, stderr=subprocess.STDOUT)
        self.port = port

    def __enter__(self):
        for _ in range(180):
            if self.process.poll() is not None:
                raise RuntimeError("llama-server stopped while loading; see its log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as response:
                    if response.status == 200:
                        return self
            except OSError:
                time.sleep(1)
        self.__exit__()
        raise RuntimeError("llama-server did not become ready")

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait(timeout=60)
        self.log.close()


def run_quant(ctx, job, log=print, hf_token=None):
    from followup.engine import evaluate
    seed, settings = job["seed"], ctx.cfg["followup"]["quantization"]
    if settings["llama_cpp_tag"] != TAG:
        raise RuntimeError("configs/followup.yaml and followup/quant.py pin different llama.cpp versions")
    tools = prepare_llama_cpp(Path(ctx.cache) / "llama_cpp")
    adapter, work = ctx.adapter("A1", seed, "1.5b"), Path(ctx.cache) / f"quant_seed_{seed}"
    work.mkdir(parents=True, exist_ok=True)
    from a1.train import load_for_eval
    model, tokenizer = load_for_eval(ctx.cfg["student"]["name"], str(adapter), hf_token)
    from a1.eval_harness import render_prompt_factory
    render = render_prompt_factory(tokenizer)
    f16 = work / "model-f16.gguf"
    if not f16.exists():
        log("merging the adapter")
        model.merge_and_unload().save_pretrained(work / "merged", safe_serialization=True)
        tokenizer.save_pretrained(work / "merged")
        subprocess.run([sys.executable, str(tools["convert"]), str(work / "merged"), "--outtype", "f16", "--outfile", str(f16) + ".part"], check=True,
                       env={**os.environ, "PYTHONPATH": str(Path(tools["convert"]).parent / "gguf-py")})
        os.replace(str(f16) + ".part", f16)
        shutil.rmtree(work / "merged")
    del model
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    results, port = {}, 8100 + int(seed) % 97
    for kind in settings["types"]:
        arm, target = f"A1_{kind}", work / f"a1-seed{seed}-{kind}.gguf"
        if not target.exists():
            subprocess.run([str(tools["quantize"]), str(f16), str(target) + ".part", kind], check=True, env=tools["env"])
            os.replace(str(target) + ".part", target)
        timings = []
        with Server(tools, target, port, settings["parallel"], settings["context_per_slot"], Path(ctx.out) / "logs" / f"server-{job['id']}.log"):
            metrics = evaluate(ctx, arm, seed, "1.5b", job["preset"], http_generate(port, ctx.cfg["evaluation"]["max_new_tokens"], settings["parallel"], timings),
                               render, {"adapter": X.sha256_file(adapter / "adapter_model.safetensors"), "quantization": kind, "llama_cpp": TAG}, log)
        X._write_json(ctx.run_dir(arm, seed, "1.5b") / "quantization.json", {
            "type": kind, "llama_cpp": TAG, "file_bytes": target.stat().st_size, "f16_bytes": f16.stat().st_size, "sha256": X.sha256_file(target),
            "requests_timed": len(timings), "note": "speed on the Kaggle GPU with parallel requests; NOT the laptop latency",
            "generated_tokens_per_second_per_slot": round(sum(t.get("predicted_n", 0) for t in timings) / max(1e-9, sum(t.get("predicted_ms", 0) for t in timings) / 1000), 2)})
        if seed == ctx.cfg["experiment"]["training_seeds"][0]:       # one seed's files are kept for the laptop measurements
            (Path(ctx.out) / "gguf").mkdir(exist_ok=True)
            shutil.copy2(target, Path(ctx.out) / "gguf" / target.name)
        results[kind] = metrics
    return results
