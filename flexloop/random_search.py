import jax
import jax.numpy as jnp

import haiku as hk

def transform_sigma(function, sigma=1e-2):
    transformed = hk.transform(function)
    def apply(params, key, *args, **kwargs):
        return transformed.apply(params["mu"], key, *args, **kwargs)
    def init(key, *args, **kwargs):
        mus = transformed.init(key, *args, **kwargs)
        sigmas = get_sigma(mus, sigma=sigma)
        return {
            "mu": mus,
            "sigma": sigmas
        }
    return hk.Transformed(init, apply)

def pgpe_grad(func, has_aux=False, samples=10):
    def inner(params, key, *args, **kwargs):
        def grad_func(x):
            return func(x, key, *args, **kwargs)
        mus = params["mu"]
        sigmas = params["sigma"]
        leaves, treedef = jax.tree.flatten(mus)
        noise_keys = jax.random.split(key, len(leaves))
        directions = jax.tree.unflatten(
            treedef,
            [
                jax.random.normal(k, [samples] + list(x.shape), x.dtype)
                for k, x in zip(noise_keys, leaves)
            ],
        )
        r_plus, aux = jax.vmap(grad_func, in_axes=0)(
            jax.tree.map(lambda m, d, s: m + d * s, mus, directions, sigmas))
        r_minus, _ = jax.vmap(grad_func, in_axes=0)(
            jax.tree.map(lambda m, d, s: m - d * s, mus, directions, sigmas))
        baseline = ((r_plus + r_minus) / 2).mean()
        aux = jax.tree.map(lambda x: x[0], aux)
        s = jax.tree.map(lambda x, y: (x ** 2 - y ** 2) / y, directions, sigmas)
        mu_weight = r_plus - r_minus
        sigma_weight = ((r_plus + r_minus) / 2 - baseline)
        mu_grad = jax.tree.map(lambda x: jnp.einsum("s,s...->...", mu_weight, x) / samples, directions)
        sigma_grad = jax.tree.map(lambda x: jnp.einsum("s,s...->...", sigma_weight, x) / samples, s)
        grad = {
            "mu": mu_grad,
            "sigma": sigma_grad
        }
        return (baseline, aux), grad
    return inner

def get_sigma(x, sigma=1e-2, path=[]):
    if isinstance(x, dict):
        result = {}
        for name in x:
            result[name] = get_sigma(
                x[name], sigma=sigma, path=path + [name])
    else:
        result = jnp.full(x.shape, sigma, x.dtype)
    return result
