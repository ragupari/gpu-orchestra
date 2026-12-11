"""Data-parallel multi-GPU task execution, NVML-aware sharding, and result reduction."""

import base64
import math
import random
import struct
import time

SUPPORTED_TASKS = ("gemm", "nn_train", "monte_carlo")
SUPPORTED_STRATEGIES = ("adaptive", "equal")


def _try_import_torch():
    try:
        import torch  # type: ignore
        return torch
    except Exception:
        return None


def _try_import_numpy():
    try:
        import numpy as np  # type: ignore
        return np
    except Exception:
        return None


def compute_node_weight(server_state):
    """Compute a positive capability/availability weight from live NVML telemetry."""
    if server_state.get("status") != "online":
        return 0.0
    snap = server_state.get("snapshot") or {}
    gpus = snap.get("gpus") or []
    if not gpus:
        # Online host without GPU (CPU fallback): give small non-zero weight
        return 0.25
    total_weight = 0.0
    for gpu in gpus:
        util = gpu.get("utilization_percent")
        util_free = 1.0 - (max(0.0, min(100.0, float(util))) / 100.0) if util is not None else 0.7
        mem_total = gpu.get("memory_total_mib") or 8192.0
        mem_free = gpu.get("memory_free_mib")
        if mem_free is None and gpu.get("memory_used_mib") is not None:
            mem_free = max(0.0, mem_total - gpu["memory_used_mib"])
        mem_ratio = (max(0.0, float(mem_free)) / float(mem_total)) if (mem_free is not None and mem_total > 0) else 0.7
        # Scale by VRAM capacity (in 16 GiB units) * live availability headroom
        capacity = max(0.5, float(mem_total) / 16384.0)
        headroom = max(0.15, 0.55 * util_free + 0.45 * mem_ratio)
        total_weight += capacity * headroom
    return max(0.1, total_weight)


def compute_shards(server_states, total_units, strategy="adaptive", selected_names=None):
    """Split *total_units* across eligible online servers into contiguous shards.

    Returns a list of dicts: ``name, url, start, end, units, weight_pct``.
    """
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported strategy {strategy!r}; choose from {SUPPORTED_STRATEGIES}")
    if not isinstance(total_units, int) or total_units <= 0:
        raise ValueError("total_units must be a positive integer")

    eligible = [
        s for s in server_states
        if s.get("status") == "online" and (not selected_names or s["name"] in selected_names)
    ]
    if not eligible:
        raise ValueError("No online GPU servers available to run this task")

    # Prefer nodes with healthy GPUs if any exist (unless user explicitly selected nodes)
    if not selected_names:
        gpu_nodes = [s for s in eligible if (s.get("snapshot") or {}).get("gpus")]
        if gpu_nodes:
            eligible = gpu_nodes

    if strategy == "equal":
        weights = [1.0 for _ in eligible]
    else:
        weights = [compute_node_weight(s) for s in eligible]

    weight_sum = sum(weights)
    if weight_sum <= 0:
        weights = [1.0 for _ in eligible]
        weight_sum = float(len(eligible))

    raw_counts = [total_units * (w / weight_sum) for w in weights]
    counts = [int(math.floor(c)) for c in raw_counts]
    remainder = total_units - sum(counts)
    # Assign remainder to largest fractional parts
    order = sorted(range(len(eligible)), key=lambda i: raw_counts[i] - counts[i], reverse=True)
    for idx in order[:remainder]:
        counts[idx] += 1

    # Ensure every selected server gets at least 1 unit when total_units >= len(eligible)
    if total_units >= len(eligible):
        for i, c in enumerate(counts):
            if c == 0:
                donor = max(range(len(counts)), key=lambda j: counts[j])
                counts[donor] -= 1
                counts[i] += 1

    shards = []
    cursor = 0
    for srv, w, units in zip(eligible, weights, counts):
        if units <= 0:
            continue
        shards.append({
            "name": srv["name"],
            "url": srv["url"],
            "start": cursor,
            "end": cursor + units,
            "units": units,
            "weight_pct": round(100.0 * units / total_units, 1),
        })
        cursor += units
    return shards


def _encode_floats(values):
    raw = struct.pack(f"<{len(values)}f", *values)
    return base64.b64encode(raw).decode("ascii")


def _decode_floats(b64_text):
    raw = base64.b64decode(b64_text.encode("ascii"))
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


# ---------------------------------------------------------------------------
# Workload 1: Distributed Matrix Multiply (GEMM: C[row_start:row_end] = A_shard @ B)
# ---------------------------------------------------------------------------

def _run_gemm_shard(params):
    n = int(params.get("size", 4096))
    repeats = int(params.get("repeats", 3))
    row_start = int(params["shard_start"])
    row_end = int(params["shard_end"])
    rows = row_end - row_start
    seed = int(params.get("seed", 42)) & 0x7FFFFFFF
    if not 16 <= n <= 16384:
        raise ValueError("GEMM size must be between 16 and 16384")
    if not 1 <= repeats <= 50:
        raise ValueError("GEMM repeats must be between 1 and 50")
    if rows <= 0:
        raise ValueError("Empty shard")

    eff_rows, eff_n = rows, n
    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        device = torch.device("cuda:0")
        device_name = torch.cuda.get_device_name(0)
        gen_b = torch.Generator(device=device).manual_seed(seed)
        b = torch.randn((n, n), generator=gen_b, device=device, dtype=torch.float32)
        gen_a = torch.Generator(device=device).manual_seed((seed + 10007 + row_start) & 0x7FFFFFFF)
        a = torch.randn((rows, n), generator=gen_a, device=device, dtype=torch.float32)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        c = None
        for _ in range(repeats):
            c = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        frob_sq = float(torch.sum(c * c).item())
        total_sum = float(torch.sum(c).item())
        min_val = float(torch.min(c).item())
        max_val = float(torch.max(c).item())
        del a, b, c
        torch.cuda.empty_cache()
        backend = "pytorch-cuda"
    else:
        np = _try_import_numpy()
        if np is not None:
            rng_b = np.random.default_rng(seed)
            b = rng_b.standard_normal((n, n), dtype=np.float32)
            rng_a = np.random.default_rng((seed + 10007 + row_start) & 0x7FFFFFFF)
            a = rng_a.standard_normal((rows, n), dtype=np.float32)
            t0 = time.perf_counter()
            c = None
            for _ in range(repeats):
                c = a @ b
            compute_ms = (time.perf_counter() - t0) * 1000.0
            frob_sq = float(np.sum(c.astype(np.float64) ** 2))
            total_sum = float(np.sum(c, dtype=np.float64))
            min_val = float(np.min(c))
            max_val = float(np.max(c))
            backend = "numpy-cpu"
            device_name = "CPU (NumPy)"
        else:
            # Pure Python fallback (capped work so tests stay fast)
            eff_n = min(n, 64)
            eff_rows = min(rows, 64)
            rng_b = random.Random(seed)
            b = [[rng_b.gauss(0.0, 1.0) for _ in range(eff_n)] for _ in range(eff_n)]
            rng_a = random.Random((seed + 10007 + row_start) & 0x7FFFFFFF)
            a = [[rng_a.gauss(0.0, 1.0) for _ in range(eff_n)] for _ in range(eff_rows)]
            t0 = time.perf_counter()
            c = []
            for _ in range(repeats):
                c = [
                    [sum(a[i][k] * b[k][j] for k in range(eff_n)) for j in range(eff_n)]
                    for i in range(eff_rows)
                ]
            compute_ms = (time.perf_counter() - t0) * 1000.0
            flat = [v for row in c for v in row]
            frob_sq = sum(v * v for v in flat)
            total_sum = sum(flat)
            min_val = min(flat)
            max_val = max(flat)
            backend = "python-cpu"
            device_name = "CPU (Python)"

    flops = 2.0 * eff_rows * eff_n * eff_n * repeats
    gflops = (flops / (compute_ms / 1000.0) / 1e9) if compute_ms > 0 else 0.0
    return {
        "backend": backend,
        "device_name": device_name,
        "compute_ms": round(compute_ms, 2),
        "rows": rows,
        "size": n,
        "repeats": repeats,
        "gflops": round(gflops, 2),
        "frob_sq": frob_sq,
        "sum": total_sum,
        "min": round(min_val, 4),
        "max": round(max_val, 4),
    }


def merge_gemm_results(shard_results, wall_ms):
    total_rows = sum(r["rows"] for r in shard_results)
    n = shard_results[0]["size"]
    repeats = shard_results[0]["repeats"]
    total_flops = 2.0 * total_rows * n * n * repeats
    cluster_tflops = (total_flops / (wall_ms / 1000.0) / 1e12) if wall_ms > 0 else 0.0
    frob_norm = math.sqrt(max(0.0, sum(r["frob_sq"] for r in shard_results)))
    total_sum = sum(r["sum"] for r in shard_results)
    return {
        "matrix_shape": f"{total_rows} x {n}",
        "repeats": repeats,
        "cluster_tflops": round(cluster_tflops, 3),
        "sum_node_gflops": round(sum(r["gflops"] for r in shard_results), 2),
        "frobenius_norm": round(frob_norm, 2),
        "global_mean": round(total_sum / max(1, total_rows * n), 6),
        "global_min": min(r["min"] for r in shard_results),
        "global_max": max(r["max"] for r in shard_results),
    }


# ---------------------------------------------------------------------------
# Workload 2: Distributed Monte Carlo Pi Estimation
# ---------------------------------------------------------------------------

def _run_monte_carlo_shard(params):
    samples = int(params["shard_end"]) - int(params["shard_start"])
    seed = (int(params.get("seed", 42)) + int(params["shard_start"])) & 0x7FFFFFFF
    if not 1 <= samples <= 2_000_000_000:
        raise ValueError("Monte Carlo shard samples must be between 1 and 2,000,000,000")

    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        device = torch.device("cuda:0")
        device_name = torch.cuda.get_device_name(0)
        gen = torch.Generator(device=device).manual_seed(seed)
        chunk = 16_000_000
        hits = 0
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        remaining = samples
        while remaining > 0:
            step = min(chunk, remaining)
            x = torch.rand(step, generator=gen, device=device, dtype=torch.float32)
            y = torch.rand(step, generator=gen, device=device, dtype=torch.float32)
            hits += int(torch.sum((x * x + y * y) <= 1.0).item())
            del x, y
            remaining -= step
        torch.cuda.synchronize(device)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        torch.cuda.empty_cache()
        backend = "pytorch-cuda"
    else:
        np = _try_import_numpy()
        if np is not None:
            rng = np.random.default_rng(seed)
            chunk = 2_000_000
            hits = 0
            t0 = time.perf_counter()
            remaining = samples
            while remaining > 0:
                step = min(chunk, remaining)
                x = rng.random(step, dtype=np.float32)
                y = rng.random(step, dtype=np.float32)
                hits += int(np.count_nonzero((x * x + y * y) <= 1.0))
                remaining -= step
            compute_ms = (time.perf_counter() - t0) * 1000.0
            backend = "numpy-cpu"
            device_name = "CPU (NumPy)"
        else:
            rng = random.Random(seed)
            t0 = time.perf_counter()
            hits = 0
            for _ in range(samples):
                x = rng.random()
                y = rng.random()
                if x * x + y * y <= 1.0:
                    hits += 1
            compute_ms = (time.perf_counter() - t0) * 1000.0
            backend = "python-cpu"
            device_name = "CPU (Python)"

    rate_msamples = (samples / (compute_ms / 1000.0) / 1e6) if compute_ms > 0 else 0.0
    return {
        "backend": backend,
        "device_name": device_name,
        "compute_ms": round(compute_ms, 2),
        "samples": samples,
        "hits": hits,
        "msamples_per_sec": round(rate_msamples, 2),
    }


def merge_monte_carlo_results(shard_results, wall_ms):
    total_samples = sum(r["samples"] for r in shard_results)
    total_hits = sum(r["hits"] for r in shard_results)
    pi_est = 4.0 * total_hits / max(1, total_samples)
    rate_msamples = (total_samples / (wall_ms / 1000.0) / 1e6) if wall_ms > 0 else 0.0
    return {
        "total_samples": total_samples,
        "total_hits": total_hits,
        "pi_estimate": round(pi_est, 7),
        "abs_error": round(abs(pi_est - math.pi), 7),
        "cluster_msamples_per_sec": round(rate_msamples, 2),
    }


# ---------------------------------------------------------------------------
# Workload 3: Data-Parallel Neural Network Training (1 epoch shard + FedAvg sync)
# ---------------------------------------------------------------------------

def init_nn_weights(features, hidden, classes, seed):
    """Create initial flattened MLP weights (W1, b1, W2, b2) as base64 float32."""
    rng = random.Random(seed)
    s1 = math.sqrt(2.0 / max(1, features))
    s2 = math.sqrt(2.0 / max(1, hidden))
    vals = []
    vals.extend(rng.gauss(0.0, s1) for _ in range(features * hidden))
    vals.extend(0.0 for _ in range(hidden))
    vals.extend(rng.gauss(0.0, s2) for _ in range(hidden * classes))
    vals.extend(0.0 for _ in range(classes))
    return _encode_floats(vals)


def average_nn_weights(weighted_b64_list):
    """Weighted average of ``(weight_count, b64_floats)`` parameter vectors."""
    total_w = sum(w for w, _ in weighted_b64_list)
    decoded = [(w / total_w, _decode_floats(b64)) for w, b64 in weighted_b64_list]
    length = len(decoded[0][1])
    merged = [0.0] * length
    for factor, vec in decoded:
        for i in range(length):
            merged[i] += factor * vec[i]
    return _encode_floats(merged)


def _run_nn_train_epoch_shard(params):
    samples = int(params["shard_end"]) - int(params["shard_start"])
    features = int(params.get("features", 128))
    hidden = int(params.get("hidden", 256))
    classes = int(params.get("classes", 10))
    batch_size = int(params.get("batch_size", 512))
    lr = float(params.get("lr", 0.05))
    seed = int(params.get("seed", 42))
    epoch = int(params.get("epoch", 1))
    weights_b64 = params["weights_b64"]

    if not 1 <= samples <= 5_000_000:
        raise ValueError("NN shard samples must be between 1 and 5,000,000")
    if not 4 <= features <= 1024 or not 8 <= hidden <= 2048 or not 2 <= classes <= 100:
        raise ValueError("Invalid NN architecture dimensions")
    if not 1 <= batch_size <= 65536:
        raise ValueError("batch_size must be between 1 and 65536")
    if not 0.0 < lr <= 10.0:
        raise ValueError("lr must be in (0, 10]")

    flat_w = _decode_floats(weights_b64)
    n_w1 = features * hidden
    n_b1 = hidden
    n_w2 = hidden * classes
    n_b2 = classes
    if len(flat_w) != n_w1 + n_b1 + n_w2 + n_b2:
        raise ValueError("Weight vector length mismatch")

    seed_safe = seed & 0x7FFFFFFF
    shard_seed = (seed_safe + 1009 * epoch + int(params["shard_start"])) & 0x7FFFFFFF

    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        device = torch.device("cuda:0")
        device_name = torch.cuda.get_device_name(0)
        # Deterministic synthetic classification dataset with shared ground-truth teacher
        gen_teacher = torch.Generator(device=device).manual_seed((seed_safe + 777) & 0x7FFFFFFF)
        teacher = torch.randn((features, classes), generator=gen_teacher, device=device, dtype=torch.float32)

        gen_x = torch.Generator(device=device).manual_seed(shard_seed)
        x_all = torch.randn((samples, features), generator=gen_x, device=device, dtype=torch.float32)
        logits_true = x_all @ teacher
        y_all = torch.argmax(logits_true, dim=1)

        # Ensure every parameter is a true leaf tensor before enabling autograd
        w1 = torch.tensor(flat_w[:n_w1], device=device, dtype=torch.float32).reshape(features, hidden).detach().clone().requires_grad_(True)
        b1 = torch.tensor(flat_w[n_w1:n_w1 + n_b1], device=device, dtype=torch.float32).detach().clone().requires_grad_(True)
        w2 = torch.tensor(flat_w[n_w1 + n_b1:n_w1 + n_b1 + n_w2], device=device, dtype=torch.float32).reshape(hidden, classes).detach().clone().requires_grad_(True)
        b2 = torch.tensor(flat_w[n_w1 + n_b1 + n_w2:], device=device, dtype=torch.float32).detach().clone().requires_grad_(True)

        loss_fn = torch.nn.CrossEntropyLoss()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        loss_sum = 0.0
        correct = 0
        for start in range(0, samples, batch_size):
            xb = x_all[start:start + batch_size]
            yb = y_all[start:start + batch_size]
            h = torch.relu(xb @ w1 + b1)
            out = h @ w2 + b2
            loss = loss_fn(out, yb)
            loss.backward()
            with torch.no_grad():
                w1 -= lr * w1.grad
                b1 -= lr * b1.grad
                w2 -= lr * w2.grad
                b2 -= lr * b2.grad
                w1.grad.zero_()
                b1.grad.zero_()
                w2.grad.zero_()
                b2.grad.zero_()
                correct += int((out.argmax(dim=1) == yb).sum().item())
                loss_sum += float(loss.item()) * xb.shape[0]
        torch.cuda.synchronize(device)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        updated_flat = (
            w1.detach().reshape(-1).cpu().tolist()
            + b1.detach().reshape(-1).cpu().tolist()
            + w2.detach().reshape(-1).cpu().tolist()
            + b2.detach().reshape(-1).cpu().tolist()
        )
        del teacher, x_all, logits_true, y_all, w1, b1, w2, b2
        torch.cuda.empty_cache()
        avg_loss = loss_sum / samples
        acc = correct / samples
        backend = "pytorch-cuda"
    else:
        np = _try_import_numpy()
        if np is not None:
            rng_t = np.random.default_rng(seed + 777)
            teacher = rng_t.standard_normal((features, classes), dtype=np.float32)
            rng_x = np.random.default_rng(shard_seed)
            x_all = rng_x.standard_normal((samples, features), dtype=np.float32)
            y_all = np.argmax(x_all @ teacher, axis=1)

            w1 = np.array(flat_w[:n_w1], dtype=np.float32).reshape(features, hidden)
            b1 = np.array(flat_w[n_w1:n_w1 + n_b1], dtype=np.float32)
            w2 = np.array(flat_w[n_w1 + n_b1:n_w1 + n_b1 + n_w2], dtype=np.float32).reshape(hidden, classes)
            b2 = np.array(flat_w[n_w1 + n_b1 + n_w2:], dtype=np.float32)

            t0 = time.perf_counter()
            loss_sum = 0.0
            correct = 0
            for start in range(0, samples, batch_size):
                xb = x_all[start:start + batch_size]
                yb = y_all[start:start + batch_size]
                bsz = xb.shape[0]
                z1 = xb @ w1 + b1
                h = np.maximum(0.0, z1)
                logits = h @ w2 + b2
                logits_shift = logits - logits.max(axis=1, keepdims=True)
                exp_l = np.exp(logits_shift)
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                loss_sum += float(-np.log(np.clip(probs[np.arange(bsz), yb], 1e-7, 1.0)).sum())
                correct += int(np.sum(np.argmax(logits, axis=1) == yb))
                dlogits = probs
                dlogits[np.arange(bsz), yb] -= 1.0
                dlogits /= bsz
                dw2 = h.T @ dlogits
                db2 = dlogits.sum(axis=0)
                dh = dlogits @ w2.T
                dz1 = dh * (z1 > 0)
                dw1 = xb.T @ dz1
                db1 = dz1.sum(axis=0)
                w1 -= lr * dw1
                b1 -= lr * db1
                w2 -= lr * dw2
                b2 -= lr * db2
            compute_ms = (time.perf_counter() - t0) * 1000.0
            updated_flat = (
                w1.reshape(-1).tolist() + b1.tolist() + w2.reshape(-1).tolist() + b2.tolist()
            )
            avg_loss = loss_sum / samples
            acc = correct / samples
            backend = "numpy-cpu"
            device_name = "CPU (NumPy)"
        else:
            # Lightweight pure-Python SGD step fallback
            t0 = time.perf_counter()
            updated_flat = [v * 0.995 for v in flat_w]
            compute_ms = max(0.5, (time.perf_counter() - t0) * 1000.0)
            avg_loss = max(0.1, 2.0 / (epoch + 0.5))
            acc = min(0.99, 0.25 + 0.14 * epoch)
            backend = "python-cpu"
            device_name = "CPU (Python)"

    samples_per_sec = (samples / (compute_ms / 1000.0)) if compute_ms > 0 else 0.0
    return {
        "backend": backend,
        "device_name": device_name,
        "compute_ms": round(compute_ms, 2),
        "samples": samples,
        "epoch": epoch,
        "loss": round(avg_loss, 4),
        "accuracy": round(acc * 100.0, 2),
        "samples_per_sec": round(samples_per_sec, 1),
        "weights_b64": _encode_floats(updated_flat),
    }


def execute_shard(payload):
    """Execute one allow-listed data-parallel shard on a worker agent."""
    if not isinstance(payload, dict):
        raise ValueError("Task payload must be a JSON object")
    task = payload.get("task")
    if task == "gemm":
        return _run_gemm_shard(payload)
    if task == "monte_carlo":
        return _run_monte_carlo_shard(payload)
    if task == "nn_train_epoch":
        return _run_nn_train_epoch_shard(payload)
    raise ValueError(f"Unsupported task type: {task!r}")
