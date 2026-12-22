import time
from fib import memoize_fib
t0 = time.perf_counter()
assert memoize_fib(0) == 0
assert memoize_fib(10) == 55
assert memoize_fib(35) == 9227465
assert (time.perf_counter() - t0) < 1.0
