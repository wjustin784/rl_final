"""從 experiments/ 執行 python3.10 setup_runtime.py 建立 S2 的 Linux CPU 環境。
需 git、uv、Python 3.10；加 --verify-only 可離線驗證已安裝的程式與權重。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT / "external"
UPSTREAM = EXTERNAL / "ZSC-Eval"
VENV = EXTERNAL / "venv"
PYTHON = VENV / "bin/python"
ZSC_COMMIT = "f940869afc42b688332a385892d8dbb57a190f95"
POOL_REV = "5ebb1c63d4159fd98fe87f131a776291114df494"
POOL_URL = f"https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/resolve/{POOL_REV}/"
PACKAGES = [
    "numpy==1.23.5", "pandas==2.0.3", "scipy==1.11.4", "gym==0.22.0", "pygame==2.6.1",
    "imageio==2.38.0", "matplotlib==3.10.9", "Pillow==10.4.0", "ipywidgets==8.1.9",
    "loguru==0.8.0", "tqdm==4.70.1", "absl-py==2.5.1", "pyastar2d==1.1.4", "einops==0.8.2",
    "setuptools==70.3.0", "dppy==0.3.3",
]


def check_upstream():
    head = subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if head != ZSC_COMMIT:
        raise RuntimeError(f"{UPSTREAM} at {head}, expected {ZSC_COMMIT}")


def install():
    if not UPSTREAM.exists():
        subprocess.run(["git", "clone", "--no-checkout", "--filter=blob:none",
                        "https://github.com/sjtu-marl/ZSC-Eval", UPSTREAM], check=True)
        subprocess.run(["git", "-C", UPSTREAM, "checkout", "--detach", ZSC_COMMIT], check=True)
    check_upstream()
    if not PYTHON.exists():
        subprocess.run(["uv", "venv", "--python", "3.10", VENV], check=True)
    pip = ["uv", "pip", "install", "--python", PYTHON]
    subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu",
                          "torch==2.8.0+cpu", "torchvision==0.23.0+cpu"], check=True)
    subprocess.run(pip + ["--index-url", "https://pypi.org/simple", *PACKAGES], check=True)
    purelib = subprocess.check_output(
        [PYTHON, "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"], text=True).strip()
    (Path(purelib) / "zsceval_local.pth").write_text(str(UPSTREAM) + "\n")


def fetch_asset(entry, verify_only):
    expected, relative = entry.split(maxsplit=1)
    path = EXTERNAL / "policy_pool" / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.suffix not in {".pt", ".yml"}:
        raise ValueError(relative)
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    if verify_only:
        raise RuntimeError(f"Missing file or checksum mismatch: {relative}")
    with urllib.request.urlopen(POOL_URL + relative, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"Checksum mismatch: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def check_actors():
    import numpy as np
    import harness
    from pools import ego_spec, reference_pool
    count = 0
    for layout in ("random1", "random3", "unident_s"):
        obs, _, avail = harness.make_env(layout).reset()
        specs = list(reference_pool(layout).values())
        for seed in range(1, 6):
            for method in ("sp", "e3t", "fcp", "mep", "hsp", "cole"):
                specs.append(ego_spec(layout, method, seed))
            specs.append(dict(config=f"{layout}/policy_config/rnn_policy_config.pkl",
                              actor=f"{layout}/traj/s2/traj-S2-s36/{seed}.pt"))
        for spec in specs:
            policy = harness.load_policy(spec["config"], spec["actor"])
            policy.reset(1, 2)
            policy.register_control_agent(0, 0)
            a = policy.step(np.asarray(obs[:1]), [(0, 0)], available_actions=avail[:1])
            if a.shape != (1, 1) or not 0 <= a.item() < 6 or not np.isfinite(policy._rnn_states[(0, 0)]).all():
                raise RuntimeError(f"Invalid inference output: {spec['actor']}")
            count += 1
    print(f"Validated {count} frozen actors across 3 layouts.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--check-actors", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.check_actors:
        check_actors()
        return
    EXTERNAL.mkdir(exist_ok=True)
    os.environ.update(UV_CACHE_DIR=str(EXTERNAL / ".uv-cache"), UV_PYTHON_DOWNLOADS="never",
                      MPLCONFIGDIR=str(EXTERNAL / ".mpl"), PYTHONDONTWRITEBYTECODE="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with (EXTERNAL / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.verify_only:
            install()
        check_upstream()
        entries = (ROOT / "runtime_assets.sha256").read_text().splitlines()
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda entry: fetch_asset(entry, args.verify_only), entries))
        subprocess.run([PYTHON, Path(__file__).resolve(), "--check-actors"], check=True)
    print(f"Verified {len(entries)} asset hashes. Interpreter: {PYTHON}")


if __name__ == "__main__":
    main()
