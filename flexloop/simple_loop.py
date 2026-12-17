import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp

from jax.experimental import mesh_utils
from jax.sharding import NamedSharding, Mesh, PartitionSpec as PSpec

import haiku as hk
import optax

from collections import namedtuple
from flexloop.loop import cast_float

jax.config.update('jax_threefry_partitionable', True)

State = namedtuple("State", ["key", "step_id", "params", "opt_state", "aux_state"])


def _get_shard_map():
    if hasattr(jax, "shard_map"):
        return jax.shard_map
    from jax.experimental.shard_map import shard_map
    return shard_map


def _broadcast_device0_leaf(x, axis_name="batch_ax"):
    if not isinstance(x, jax.Array):
        return x
    if x.dtype == jnp.bool_:
        return jax.lax.psum(
            jnp.where(jax.lax.axis_index(axis_name) == 0, x.astype(jnp.int32), 0),
            axis_name=axis_name,
        ).astype(jnp.bool_)
    if jnp.issubdtype(x.dtype, jnp.number):
        return jax.lax.psum(
            jnp.where(jax.lax.axis_index(axis_name) == 0, x, jnp.zeros_like(x)),
            axis_name=axis_name,
        )
    return x


def _to_varying(tree, axis_name="batch_ax"):
    if hasattr(jax.lax, "pcast"):
        return jax.tree.map(
            lambda x: jax.lax.pcast(x, axis_name, to="varying") if isinstance(x, jax.Array) else x,
            tree,
        )
    return jax.tree.map(
        lambda x: jax.lax.pvary(x, axis_name) if isinstance(x, jax.Array) else x,
        tree,
    )


def _sync_aux_tree(aux, axis_name="batch_ax"):
    def _sync(x):
        if isinstance(x, jax.Array):
            if x.ndim == 0 and jnp.issubdtype(x.dtype, jnp.floating):
                return jax.lax.pmean(x.astype(jnp.float32), axis_name=axis_name)
            return _broadcast_device0_leaf(x, axis_name=axis_name)
        return x
    return jax.tree.map(_sync, aux)

def rebatch_call(module, rebatch=1, split_rng=True):
    def inner(data):
        if rebatch > 1:
            if hasattr(module, "config"):
                module.config.rebatch = True
            batched_module = hk.vmap(module, in_axes=0, out_axes=0,
                                     split_rng=split_rng and (not hk.running_init()),
                                     axis_name="rebatch_ax")
            rebatched = rebatch_data(data, rebatch)
            loss, out = batched_module(rebatched)
            loss, out = debatch_output(loss, out)
            # FIXME: this is a band-aid fix for state issues
            if hasattr(module, "config") and getattr(module.config, "state", False) and ("_state_update" in out):
                for key, value in out["_state_update"].items():
                    hk.set_state(key, value)
        else:
            loss, out = module(data)
            loss = loss.mean()
        return loss, out
    return inner

def rebatch_call_bysize(module, data_size=1024):
    def inner(data):
        if hk.running_init():
            loss, out = module(data)
            return loss, out
        batched_module = hk.vmap(module, split_rng=(not hk.running_init()))
        data = rebatch_data_bysize(data, data_size)
        loss, out = batched_module(data)
        loss, out = debatch_output(loss, out)
        return loss, out
    return inner

def rebatch_data(data, count):
    return jax.tree.map(lambda x: x.reshape(count, -1, *x.shape[1:]), data)

def rebatch_data_bysize(data, data_size):
    return jax.tree.map(lambda x: x.reshape(-1, data_size, *x.shape[1:]), data)

def debatch_output(loss, out):
    def debatch_inner(x):
        if x.ndim <= 1:
            return x.mean()
        if x.ndim > 1:
            return x[0]
    loss = loss.mean()
    out = jax.tree.map(debatch_inner, out)
    if "losses" in out:
        out["losses"] = jax.tree.map(lambda x: x.mean(), out["losses"])
    return loss, out

def checkpoint(path, name, item, step_id):
    with open(f"{path}/{name}-{step_id}.jax", "wb") as f:
        pickle.dump(cast_float(item, jnp.float32), f)

def save_loop_state(path, loop_state, last_time, save_interval=600):
    if last_time is None:
        last_time = time.time()
    if (time.time() - last_time) > save_interval:
        last_time = time.time()
        with open(f"{path}/save.jax", "wb") as f:
            pickle.dump(dict(
                params=cast_float(loop_state.params, jnp.float32),
                opt_state=cast_float(loop_state.opt_state, jnp.float32),
                aux_state=cast_float(loop_state.aux_state, jnp.float32),
                key=loop_state.key,
                step_id=loop_state.step_id
            ), f)
    return last_time

def load_loop_state(path):
    try:
        with open(f"{path}/save.jax", "rb") as f:
            res = pickle.load(f)
            return State(res["key"], res["step_id"], res["params"], res["opt_state"], res["aux_state"])
    except:
        print("Could not find save file, starting from random initialization...")
        return None

def state_sync(state, axis_name="batch_ax"):
    return jax.tree.map(lambda x: _broadcast_device0_leaf(x, axis_name=axis_name), state)

def update_step(step, optimizer, accumulate=1, multigpu=True, with_state=False, nanhunt=False, state_sync=state_sync):
    if nanhunt:
        multigpu = False
    stepgrad = make_stepgrad(step, with_state=with_state)
    if accumulate > 1:
        stepgrad = stepgrad_accumulate(stepgrad, batch=accumulate, with_state=with_state, multigpu=multigpu)
    if multigpu:
        stepgrad = stepgrad_pmap(stepgrad)
    def inner(params, opt_state, key, item):
        if with_state:
            params, state = params
            (loss, (aux, state)), grad = stepgrad(params, state, key, item)
            if multigpu and state_sync is not None:
                state = state_sync(state)
        else:
            (loss, aux), grad = stepgrad(params, key, item)
        updates, opt_state = optimizer.update(grad, opt_state, params=params)
        params = optax.apply_updates(params, updates)
        aux["total"] = loss.mean()
        if with_state:
            params = (params, state)
        return loss, aux, params, opt_state
    if multigpu:
        return _sharded_update_jit(inner)
    elif nanhunt:
        return inner
    return jax.jit(inner)

def valid_step(step, multigpu=True, nanhunt=False, with_state=False):
    if nanhunt:
        multigpu = False
    def inner(params, key, item):
        if with_state:
            (loss, out), _ = step(*params, key, item)
        else:
            loss, out = step(params, key, item)
        out["total"] = loss
        if multigpu:
            out = _sync_aux_tree(out, axis_name="batch_ax")
        return out
    if multigpu:
        return _sharded_valid_jit(inner)
    elif nanhunt:
        return inner
    return jax.jit(inner)

def make_stepgrad(step, with_state=False):
    if with_state:
        return jax.value_and_grad(_repack_state(step), 0, has_aux=True)
    return jax.value_and_grad(step, 0, has_aux=True)

def _repack_state(step):
    def inner(params, state, key, *args):
        (loss, out), state = step(params, state, key, *args)
        return loss, (out, state)
    return inner

def stepgrad_accumulate(stepgrad, batch=8, with_state=False, multigpu=False):
    def _reduce(x):
        if x.ndim == 1 and jnp.issubdtype(x.dtype, jnp.floating):
            return x.mean()
        return x[0]
    def inner(*args):
        if with_state:
            params, state, key, data = args
            if multigpu:
                state = _to_varying(state, axis_name="batch_ax")
            def body(carry, xs):
                grad_accum, cur_state = carry
                item, item_key = xs
                (loss, (aux, next_state)), grad = stepgrad(params, cur_state, item_key, item)
                grad_accum = jax.tree.map(lambda x, y: x + y / batch, grad_accum, grad)
                return (grad_accum, next_state), (loss, aux)
            init_grad = jax.tree.map(lambda x: jnp.zeros_like(x), params)
            data = rebatch_data(data, batch)
            (grad, state), (loss, aux) = jax.lax.scan(
                body, (init_grad, state), (data, jax.random.split(key, batch)), unroll=True)
            loss = loss.mean()
            out_aux = jax.tree.map(_reduce, aux)
            out_aux["total"] = loss
            return (loss, (out_aux, state)), grad
        params, key, data = args
        def body(carry, xs):
            item, item_key = xs
            (loss, aux), grad = stepgrad(params, item_key, item)
            carry = jax.tree.map(lambda x, y: x + y / batch, carry, grad)
            return carry, (loss, aux)
        init = jax.tree.map(lambda x: jnp.zeros_like(x), params)
        data = rebatch_data(data, batch)
        grad, (loss, aux) = jax.lax.scan(body, init, (data, jax.random.split(key, batch)), unroll=True)
        loss = loss.mean()
        out_aux = jax.tree.map(_reduce, aux)
        out_aux["total"] = loss
        return (loss, out_aux), grad
    return inner

def stepgrad_end_mean(stepgrad, batch=8):
    def _reduce(x):
        if x.ndim == 1:
            return x.mean()
        return x[0]
    def inner(*args):
        params, key, data = args
        def body(carry, xs):
            item, item_key = xs
            (loss, aux), grad = stepgrad(params, item_key, item)
            return grad, (loss, aux, grad)
        init = jax.tree.map(lambda x: jnp.zeros_like(x), params)
        data = rebatch_data(data, batch)
        _, (loss, aux, grad) = jax.lax.scan(body, init, (data, jax.random.split(key, batch)))
        grad = jax.tree.map(lambda x: x.mean(axis=0), grad)
        loss = loss.mean()
        out_aux = jax.tree.map(lambda x: _reduce(x), aux)
        out_aux["total"] = loss
        return (loss, out_aux), grad
    return inner

def stepgrad_map(stepgrad, batch=8):
    def _unbatch(x):
        if x.ndim <= 1:
            return x.mean()
        return x[0]
    def inner(*args):
        params, key, data = args
        data = rebatch_data(data, batch)
        (loss, aux), grad = jax.lax.map(
            lambda x: stepgrad(params, *x),
            (jax.random.split(key, batch), data))
        grad = jax.tree.map(lambda x: x.mean(axis=0), grad)
        loss = loss.mean(axis=0)
        aux = jax.tree.map(_unbatch, aux)
        return (loss, aux), grad
    return inner

def stepgrad_vmap(stepgrad, batch=8):
    def _unbatch(x):
        if x.ndim <= 1:
            return x.mean()
        return x[0]
    def inner(*args):
        params, key, data = args
        data = rebatch_data(data, batch)
        batchgrad = jax.vmap(stepgrad, in_axes=(None, 0, 0), out_axes=(0, 0))
        (loss, aux), grad = batchgrad(params, jax.random.split(key, batch), data)
        grad = jax.tree.map(lambda x: x.mean(axis=0), grad)
        loss = loss.mean(axis=0)
        aux = jax.tree.map(_unbatch, aux)
        return (loss, aux), grad
    return inner

def stepgrad_pmap(stepgrad):
    def inner(*args):
        (loss, aux), grad = stepgrad(*args)
        with_state = False
        if isinstance(aux, tuple):
            aux, state = aux
            with_state = True
        loss = jax.lax.pmean(loss.mean().astype(jnp.float32), axis_name="batch_ax")
        aux = _sync_aux_tree(aux, axis_name="batch_ax")
        axis_size = jax.lax.axis_size("batch_ax")
        grad = jax.tree.map(lambda g: g / axis_size, grad)
        if with_state:
            aux = (aux, state)
        return (loss, aux), grad
    return inner

def _make_batch_mesh():
    num_devices = jax.device_count()
    mesh = Mesh(mesh_utils.create_device_mesh((num_devices,)), ("batch_ax",))
    return num_devices, mesh, NamedSharding(mesh, PSpec())

def _sharded_update_jit(func):
    num_devices, mesh, replicated = _make_batch_mesh()
    shard_map = _get_shard_map()
    def sharded_body(params, opt_state, key, data):
        return func(params, opt_state, key[0], data)
    sharded = shard_map(
        sharded_body,
        mesh=mesh,
        in_specs=(PSpec(), PSpec(), PSpec("batch_ax"), PSpec("batch_ax")),
        out_specs=PSpec(),
    )
    jitted = jax.jit(sharded)
    def inner(params, opt_state, key, data):
        params = jax.device_put(params, replicated)
        opt_state = jax.device_put(opt_state, replicated)
        keys = jax.random.split(key, num_devices)
        return jitted(params, opt_state, keys, data)
    return inner

def _sharded_valid_jit(func):
    num_devices, mesh, replicated = _make_batch_mesh()
    shard_map = _get_shard_map()
    def sharded_body(params, key, data):
        return func(params, key[0], data)
    sharded = shard_map(
        sharded_body,
        mesh=mesh,
        in_specs=(PSpec(), PSpec("batch_ax"), PSpec("batch_ax")),
        out_specs=PSpec(),
    )
    jitted = jax.jit(sharded)
    def inner(params, key, data):
        params = jax.device_put(params, replicated)
        keys = jax.random.split(key, num_devices)
        return jitted(params, keys, data)
    return inner

def log(**loggers):
    def inner(writer, name, item, step, path=None):
        if path is None:
            path = []
        full_name = ".".join(path + [name])
        if isinstance(item, (float, int)):
            writer.add_scalar(full_name, float(item), step)
        elif isinstance(item, (np.ndarray, jnp.ndarray)):
            if item.ndim == 0:
                writer.add_scalar(full_name, float(item), step)
            elif item.ndim == 1:
                item = item.mean()
                writer.add_scalar(full_name, float(item), step)
            elif item.ndim == 2:
                writer.add_image(full_name, np.asarray(item), step, dataformats="HW")
            elif item.ndim == 3:
                writer.add_image(full_name, np.asarray(item), step)
            elif item.ndim == 4:
                writer.add_images(full_name, np.asarray(item), step)
        elif isinstance(item, dict):
            if len(item) == 2 and "marked" in item:
                kind, value = next((k, v) for k, v in item.items() if k != "marked")
                if kind in loggers:
                    loggers[kind](writer, full_name, value, step)
            else:
                for subname, subitem in item.items():
                    inner(writer, subname, subitem, step, path=path + [name])
    return inner

def training(path, train_inner, valid_inner=None,
             max_steps=1_000_000, save_interval=600,
             checkpoint_interval=1000, valid_interval=1000,
             logger=None):
    def inner(writer, loop_state: State):
        step_id = loop_state.step_id
        last_time = None
        for idx in range(step_id, max_steps):
            start_time = time.time()
            key, subkey = jax.random.split(loop_state.key)
            loop_state = loop_state._replace(step_id=idx, key=subkey)
            loop_state, loggables, checkpointables = train_inner(loop_state)
            loop_state = loop_state._replace(key=key)
            if logger is not None:
                for name, loggable in loggables.items():
                    logger(writer, name, loggable, idx, path=[])
            if idx % checkpoint_interval == 0:
                for name, item in checkpointables.items():
                    checkpoint(path, name, item, idx)
            last_time = save_loop_state(path, loop_state, last_time, save_interval=save_interval)
            if valid_inner is not None and idx % valid_interval == 0:
                loggables = valid_inner(loop_state)
                if logger is not None:
                    for name, loggable in loggables.items():
                        logger(writer, name, loggable, idx, path=["valid"])
            print(f"Step {idx} full iteration: {time.time() - start_time:.3f} s")
    return inner
