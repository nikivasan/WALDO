import numpy as np
import time
import faiss

def bench_faiss_cpu(index, xq, k=5):
    start = time.time()
    D, I = index.search(xq, k)
    return time.time() - start

def bench_faiss_gpu(index_gpu, xq, k=5):
    start = time.time()
    D, I = index_gpu.search(xq, k)
    return time.time() - start

def run_bench(n_db=1_000_000, n_q=100_000, d=128, k=10):
    xb = np.random.random((n_db, d)).astype('float32')
    xq = np.random.random((n_q, d)).astype('float32')
    print("db:", n_db, "q:", n_q, "d:", d)

    # CPU index
    index_cpu = faiss.IndexFlatL2(d)
    index_cpu.add(xb)

    # GPU index (move CPU index to GPU)
    res = faiss.StandardGpuResources()
    index_gpu = faiss.index_cpu_to_gpu(res, 0, index_cpu)

    t_cpu = bench_faiss_cpu(index_cpu, xq, k)
    t_gpu = bench_faiss_gpu(index_gpu, xq, k)

    print("CPU query time: %.4f s" % t_cpu)
    print("GPU query time: %.4f s" % t_gpu)
    print("Speedup: %.2fx" % (t_cpu / t_gpu))

if __name__ == "__main__":
    run_bench()
