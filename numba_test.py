import time
import math
from numba import jit

# Constants from your problem
OMEGA = 2 * math.pi / 86400
a = [1.5, 0.5, 0.2, 0.1] # Fake coefficients
b = [0.0, 0.4, 0.1, 0.05]

# --- 1. SLOW PYTHON VERSION ---
def python_math(t, a, b):
    val = a[0] * t
    for k in range(1, 4):
        kw = k * OMEGA
        term = (a[k] * math.sin(kw * t) - b[k] * math.cos(kw * t)) / kw
        val += term
    return val

# --- 2. FAST NUMBA VERSION ---
@jit(nopython=True)
def numba_math(t, a0, a1, a2, a3, b1, b2, b3):
    # Unrolled and compiled
    val = a0 * t
    
    kw1 = OMEGA
    val += (a1 * math.sin(kw1 * t) - b1 * math.cos(kw1 * t)) / kw1
    
    kw2 = 2 * OMEGA
    val += (a2 * math.sin(kw2 * t) - b2 * math.cos(kw2 * t)) / kw2
    
    kw3 = 3 * OMEGA
    val += (a3 * math.sin(kw3 * t) - b3 * math.cos(kw3 * t)) / kw3
    return val

# --- BENCHMARK ---
def run_test():
    iterations = 5_000_000  # 5 Million calls
    print(f"Running {iterations:,} calculations...")

    # Test Python
    start = time.time()
    for i in range(iterations):
        python_math(i, a, b)
    py_time = time.time() - start
    print(f"Python Time: {py_time:.4f} seconds")

    # Warmup Numba (it compiles on the first run)
    numba_math(1.0, *a, *b[1:]) 

    # Test Numba
    start = time.time()
    for i in range(iterations):
        numba_math(i, *a, *b[1:])
    numba_time = time.time() - start
    print(f"Numba Time:  {numba_time:.4f} seconds")

    print("-" * 30)
    print(f"SPEEDUP: {py_time / numba_time:.1f}x FASTER")

if __name__ == "__main__":
    run_test()