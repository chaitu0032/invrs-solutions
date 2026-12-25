"""Settings of JAX for the tests: 64-bit, as the ceviche problems need it."""

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_cpu_enable_async_dispatch", False)
