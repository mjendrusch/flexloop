import subprocess
import sys
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter

import flexloop.loop as floop
import flexloop.simple_loop as sloop
from flexloop.data import BatchStream, DataDistribution


class SyntheticDictDataset(Dataset):
    def __init__(self, n=64, dim=8, num_classes=4):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(n, dim)).astype(np.float32)
        self.y = rng.integers(0, num_classes, size=(n,), dtype=np.int32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {"x": self.x[idx], "y": self.y[idx]}


class SyntheticBatchedDataset(Dataset):
    def __init__(self, n_batches=16, batch_size=4, dim=8):
        rng = np.random.default_rng(1)
        self.x = rng.normal(size=(n_batches, batch_size, dim)).astype(np.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {"x": self.x[idx]}


def _make_mlp(with_state=False):
    def fn(data):
        logits = hk.Linear(4)(jax.nn.relu(hk.Linear(16)(data["x"])))
        if with_state:
            count = hk.get_state("count", shape=(), dtype=jnp.int32, init=jnp.zeros)
            hk.set_state("count", count + 1)
            mean_x = hk.get_state("mean_x", shape=(), dtype=jnp.float32, init=jnp.zeros)
            hk.set_state("mean_x", data["x"].mean())
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, data["y"]).mean()
        acc = (jnp.argmax(logits, axis=-1) == data["y"]).mean()
        aux = {
            "acc": acc,
            "nested": {"ce": loss, "logits": logits},
            "flag": jnp.array(True),
        }
        return loss, aux

    if with_state:
        return hk.transform_with_state(fn)
    return hk.transform(fn)


def test_imports_are_clean_and_do_not_eagerly_init_jax():
    code = (
        "import os\n"
        "import flexloop\n"
        "import flexloop.utils\n"
        "import flexloop.data\n"
        "import flexloop.loop\n"
        "import flexloop.simple_loop\n"
        "import flexloop.random_search\n"
        "os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=3'\n"
        "import jax\n"
        "jax.config.update('jax_platforms', 'cpu')\n"
        "assert jax.device_count() == 3, f'got {jax.device_count()}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        env={k: v for k, v in __import__("os").environ.items() if k not in ("XLA_FLAGS", "JAX_PLATFORMS")},
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("multigpu", [False, True])
@pytest.mark.parametrize("key_fn", [jax.random.PRNGKey, jax.random.key])
def test_update_and_valid_step_single_trace(multigpu, key_fn):
    init_fn, apply_fn = _make_mlp(with_state=False)
    traces = [0]

    def traced_apply(params, key, data):
        traces[0] += 1
        return apply_fn(params, key, data)

    key = key_fn(0)
    rng = np.random.default_rng(42)
    batch = {
        "x": rng.normal(size=(8, 8)).astype(np.float32),
        "y": rng.integers(0, 4, size=(8,), dtype=np.int32),
    }
    params = init_fn(key, batch)
    opt = optax.adam(1e-2)
    opt_state = opt.init(params)

    upd = sloop.update_step(traced_apply, opt, multigpu=multigpu)
    vstep = sloop.valid_step(apply_fn, multigpu=multigpu)

    losses = []
    for _ in range(4):
        key, subkey = jax.random.split(key)
        loss, aux, params, opt_state = upd(params, opt_state, subkey, batch)
        losses.append(float(loss))

    assert traces[0] == 1
    assert losses[-1] < losses[0]
    assert "total" in aux
    assert aux["nested"]["logits"].ndim == 2
    assert bool(aux["flag"]) is True

    valid_out = vstep(params, key, batch)
    assert "total" in valid_out
    assert np.isfinite(float(valid_out["total"]))


@pytest.mark.parametrize("multigpu", [False, True])
@pytest.mark.parametrize("accumulate", [1, 2])
def test_stepgrad_accumulate_matches_exact_mean(multigpu, accumulate):
    def step(params, key, data):
        loss = jnp.mean((data["x"] * params - 1.0) ** 2)
        return loss, {"l": loss}

    params = jnp.array(0.5, dtype=jnp.float32)
    data = {"x": jnp.arange(1.0, 9.0, dtype=jnp.float32)}
    key = jax.random.PRNGKey(0)

    (_, _), expected_grad = jax.value_and_grad(step, 0, has_aux=True)(params, key, data)

    opt = optax.sgd(1.0)
    upd = sloop.update_step(step, opt, accumulate=accumulate, multigpu=multigpu)
    _, _, new_params, _ = upd(params, opt.init(params), key, data)
    observed_grad = params - new_params

    np.testing.assert_allclose(float(observed_grad), float(expected_grad), rtol=1e-5, atol=1e-6)


def test_with_state_accumulate_and_multigpu_sync():
    init_fn, apply_fn = _make_mlp(with_state=True)
    key = jax.random.PRNGKey(0)
    num_devices = jax.device_count()
    x0 = np.full((num_devices * 3, 8), 1.0, dtype=np.float32)
    x0[3:] = 5.0
    batch = {"x": x0, "y": np.zeros((num_devices * 3,), dtype=np.int32)}

    params, state = init_fn(key, {"x": x0[:2], "y": batch["y"][:2]})
    opt = optax.adam(1e-3)

    upd_default = sloop.update_step(apply_fn, opt, accumulate=3, multigpu=True, with_state=True)
    _, _, (p1, s1), _ = upd_default((params, state), opt.init(params), key, batch)
    assert int(s1["~"]["count"]) == 3
    np.testing.assert_allclose(float(s1["~"]["mean_x"]), 1.0, atol=1e-5)

    def mean_float_sync(st):
        def _sync(x):
            if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating):
                return jax.lax.pmean(x, axis_name="batch_ax")
            return sloop.state_sync(x)

        return jax.tree.map(_sync, st)

    upd_custom = sloop.update_step(
        apply_fn, opt, accumulate=1, multigpu=True, with_state=True, state_sync=mean_float_sync
    )
    batch_2dev = {"x": x0[: num_devices * 2], "y": batch["y"][: num_devices * 2]}
    batch_2dev["x"][:2] = 1.0
    batch_2dev["x"][2:] = 5.0
    _, _, (_, s2), _ = upd_custom((params, state), opt.init(params), key, batch_2dev)
    if num_devices > 1:
        np.testing.assert_allclose(float(s2["~"]["mean_x"]), 3.0, atol=1e-5)


def test_rebatch_call_without_config_and_with_config():
    class PlainMLP(hk.Module):
        def __call__(self, data):
            logits = hk.Linear(4)(data["x"])
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, data["y"]).mean()
            return loss, {"losses": {"ce": loss}}

    class ConfigMLP(PlainMLP):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(state=False, rebatch=False)

    batch = {
        "x": np.ones((8, 4), dtype=np.float32),
        "y": np.zeros((8,), dtype=np.int32),
    }
    key = jax.random.PRNGKey(0)
    for cls in (PlainMLP, ConfigMLP):
        init_fn, apply_fn = hk.transform(lambda d, c=cls: sloop.rebatch_call(c(), rebatch=2)(d))
        params = init_fn(key, batch)
        loss, out = apply_fn(params, key, batch)
        assert np.isfinite(float(loss))
        assert "ce" in out["losses"]


def test_training_save_resume_and_logging(tmp_path):
    init_fn, apply_fn = _make_mlp(with_state=False)
    ds = SyntheticDictDataset(n=32, dim=8)
    dist = DataDistribution([("d", ds)], batch_size=8, num_workers=0)
    data_iter = iter(lambda: dist.next()["d"], None)

    key = jax.random.PRNGKey(0)
    params = init_fn(key, next(data_iter))
    opt = optax.adam(1e-3)
    opt_state = opt.init(params)
    upd = sloop.update_step(apply_fn, opt, multigpu=False)

    def train_inner(loop_state):
        item = next(data_iter)
        k, subk = jax.random.split(loop_state.key)
        _, aux, p, o = upd(loop_state.params, loop_state.opt_state, subk, item)
        return sloop.State(k, loop_state.step_id, p, o, {}), aux, {"ckpt": p}

    run_nolog = tmp_path / "nolog"
    run_nolog.mkdir()
    sloop.training(str(run_nolog), train_inner, max_steps=2, save_interval=0.0, logger=None)(
        None, sloop.State(key, 0, params, opt_state, {})
    )
    loaded = sloop.load_loop_state(str(run_nolog))
    assert loaded is not None
    assert loaded.step_id == 1

    run_log = tmp_path / "log"
    run_log.mkdir()
    seen_custom = []
    logger = sloop.log(custom=lambda w, name, val, step: seen_custom.append((name, val, step)))
    writer = SummaryWriter(str(run_log))
    try:
        marked = {"marked": None, "custom": 123}
        logger(writer, "m", marked, 0)
        assert marked == {"marked": None, "custom": 123}
        assert seen_custom == [("m", 123, 0)]

        logger(writer, "img2", jnp.zeros((8, 8), dtype=jnp.float32), 0)
        logger(writer, "img3", jnp.zeros((3, 8, 8), dtype=jnp.float32), 0)
        logger(writer, "img4", jnp.zeros((2, 3, 8, 8), dtype=jnp.float32), 0)
        logger(writer, "nested", {"a": jnp.array(1.0), "b": {"c": jnp.array(2.0)}}, 0)
    finally:
        writer.close()


def test_batch_stream_zero_workers_and_multiprocessing_context_arg():
    ds = SyntheticBatchedDataset(n_batches=4, batch_size=4, dim=8)
    stream = BatchStream(ds, num_workers=0, accumulate=2, multiprocessing_context="spawn")
    batch = next(iter(stream))
    assert batch["x"].shape == (8, 8)


def test_legacy_loop_fixes(tmp_path):
    arr32 = jnp.ones((2,), dtype=jnp.float32)
    assert floop.cast_float(arr32, jnp.float32) is arr32

    log_dir = tmp_path / "legacy"
    log_dir.mkdir()
    lg = floop.Log(str(log_dir))
    lg.log("scalar", jnp.array(1.5), 0)
    lg.log("img", jnp.zeros((3, 4, 4), dtype=jnp.float32), 0)
    lg.writer.close()

    n = jax.device_count()
    s_in = jnp.arange(1, n + 1, dtype=jnp.float32)
    aux = {"s": s_in, "v": jnp.ones((n, 3))}
    out = jax.pmap(lambda a: jax.tree.map(floop.pmean_scalars, a), axis_name="batch_ax")(aux)
    np.testing.assert_allclose(out["s"], np.full((n,), float(s_in.mean())))
    assert out["v"] is not None and out["v"].shape == (n, 3)

    ds = SyntheticDictDataset(n=32, dim=8)
    dist = DataDistribution([("d", ds)], batch_size=8, num_workers=0)
    init_fn, apply_fn = _make_mlp(with_state=False)
    key = jax.random.PRNGKey(0)
    sample = dist.next()["d"]
    params = init_fn(key, sample)
    opt = optax.adam(1e-3)
    loop_dir = tmp_path / "tloop"
    loop_dir.mkdir()
    tloop = floop.TrainingLoop(
        log=floop.Log(str(loop_dir)),
        checkpoint=floop.Checkpoint(str(loop_dir)),
        optimizer=opt,
        max_steps=2,
        valid_interval=10,
        checkpoint_interval=10,
    )
    tloop.steps["d"] = apply_fn
    tloop.train(params, opt.init(params), key, dist, batch_step=True)
    tloop.log.writer.close()
