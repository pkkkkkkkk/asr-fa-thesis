// Fair layout comparison v3.
// All three layouts use the SAME naive ikj inner kernel (compiler auto-vectorizes j loop).
// Layouts only differ in how elements are fetched:
//   row-major: C[i*n+j] += A[i*k+p] * B[p*n+j]
//   packed   : A/B stored as contiguous BS-blocks in block-row order
//   morton   : blocks stored by Z-order index (precomputed), block ptrs cached
// To keep the inner loop vectorizable for packed/morton, we make the j-access
// contiguous WITHIN a block and restrict block boundaries to full rows/cols of
// the outer tile loops. For fairness we benchmark a true blocked ikj for all
// three, where j runs within a column-block (contiguous in all layouts).
//
// Build: g++ -O3 -march=native -o lb3 lb3.cpp   Run: ./lb3 [iters] [block]

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstring>
#include <algorithm>

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

static inline uint32_t interleave(uint32_t x, uint32_t y) {
    static const uint32_t B[] = {0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF};
    static const uint32_t S[] = {1, 2, 4, 8, 16};
    x = (x | (x << S[4])) & B[4];
    x = (x | (x << S[3])) & B[3];
    x = (x | (x << S[2])) & B[2];
    x = (x | (x << S[1])) & B[1];
    x = (x | (x << S[0])) & B[0];
    y = (y | (y << S[4])) & B[4];
    y = (y | (y << S[3])) & B[3];
    y = (y | (y << S[2])) & B[2];
    y = (y | (y << S[1])) & B[1];
    y = (y | (y << S[0])) & B[0];
    return x | (y << 1);
}

// ---------- layouts (all provide: row_ptr(i) for contiguous row starting at col 0 of a block) ----------

struct RowMajor {
    const float* data;
    int M, N, BS;
    RowMajor(std::vector<float>& d, int m, int n, int bs) : data(d.data()), M(m), N(n), BS(bs) {}
    // row pointer: global row (bi*BS+oi), starting at block col pb*BS (contiguous to k)
    const float* rptr(int bi, int pb, int oi) const {
        return data + ((size_t)bi * BS + oi) * N + (size_t)pb * BS;
    }
    // B row pointer: row (pb*BS+cp), starting at block col jb*BS
    const float* bptr(int pb, int jb, int cp) const {
        return data + ((size_t)pb * BS + cp) * N + (size_t)jb * BS;
    }
};

// Packed: grid of BSxBS blocks in block-row-major order, block internal row-major.
struct Packed {
    std::vector<float> data;
    int M, N, BS, mb, nb;
    Packed(const float* src, int m, int n, int bs) : M(m), N(n), BS(bs) {
        mb = (M + BS - 1) / BS;
        nb = (N + BS - 1) / BS;
        data.assign((size_t)mb * nb * BS * BS, 0.f);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                int bi = i / BS, bj = j / BS, oi = i % BS, oj = j % BS;
                data[((size_t)bi * nb + bj) * BS * BS + (size_t)oi * BS + oj] = src[(size_t)i * n + j];
            }
    }
    // pointer to row i, starting within its block at column 0 (scaled by caller's col offset)
    const float* row(int i) const {
        int bi = i / BS, oi = i % BS;
        return data.data() + (size_t)bi * nb * BS * BS + (size_t)oi * BS;
    }
    // pointer to first element of block (bi, bj)
    const float* block(int bi, int bj) const {
        return data.data() + ((size_t)bi * nb + bj) * BS * BS;
    }
    const float* rptr(int bi, int pb, int oi) const { return block(bi, pb) + (size_t)oi * BS; }
    const float* bptr(int pb, int jb, int cp) const { return block(pb, jb) + (size_t)cp * BS; }
};

// Morton: same blocks but block (bi,bj) placed at morton index; block ptrs precomputed.
struct Morton {
    std::vector<float> data;
    std::vector<size_t> bidx;  // [bi*nb+bj] -> offset
    int M, N, BS, mb, nb, gb;
    Morton(const float* src, int m, int n, int bs) : M(m), N(n), BS(bs) {
        mb = (M + BS - 1) / BS;
        nb = (N + BS - 1) / BS;
        gb = 1; while (gb < std::max(mb, nb)) gb <<= 1;
        data.assign((size_t)gb * gb * BS * BS, 0.f);
        bidx.assign((size_t)mb * nb, 0);
        for (int bi = 0; bi < mb; ++bi)
            for (int bj = 0; bj < nb; ++bj)
                bidx[(size_t)bi * nb + bj] = interleave((uint32_t)bi, (uint32_t)bj) * (size_t)BS * BS;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                int bi = i / BS, bj = j / BS, oi = i % BS, oj = j % BS;
                data[bidx[(size_t)bi * nb + bj] + (size_t)oi * BS + oj] = src[(size_t)i * n + j];
            }
    }
    const float* row(int i) const {
        int bi = i / BS, oi = i % BS;
        return data.data() + bidx[(size_t)bi * nb] + (size_t)oi * BS;
    }
    const float* block(int bi, int bj) const {
        return data.data() + bidx[(size_t)bi * nb + bj];
    }
    const float* rptr(int bi, int pb, int oi) const { return block(bi, pb) + (size_t)oi * BS; }
    const float* bptr(int pb, int jb, int cp) const { return block(pb, jb) + (size_t)cp * BS; }
};

// ---------- blocked ikj kernel (same for all, via block ptrs) ----------
// C is row-major. Tiles: i-blocks (BS rows), j-blocks (BS cols), k-blocks.
// Inner: for each i-block, k-block, j-block: scalar ikj over the tile.
// Layouts must provide: rptr(bi, pb, oi) -> pointer to row i (global row i0+oi)
//   such that element at global col (pb*BS + cp) is rptr[cp]  (contiguous in cp)
//   and bptr(pb, jb, r) -> pointer to B row r of block (pb,jb) at block col 0.
template <typename MatA, typename MatB>
static void blocked_gemm(const MatA& A, const MatB& B, float* C, int m, int n, int k, int BS) {
    memset(C, 0, (size_t)m * n * sizeof(float));
    for (int i0 = 0; i0 < m; i0 += BS) {
        const int imax = std::min(i0 + BS, m);
        const int bi = i0 / BS;
        for (int p0 = 0; p0 < k; p0 += BS) {
            const int pmax = std::min(p0 + BS, k);
            const int pb = p0 / BS;
            for (int j0 = 0; j0 < n; j0 += BS) {
                const int jmax = std::min(j0 + BS, n);
                const int jb = j0 / BS;
                for (int i = i0; i < imax; ++i) {
                    const float* arow = A.rptr(bi, pb, i - i0);
                    float* crow = C + (size_t)i * n;
                    for (int cp = 0; cp < pmax - p0; ++cp) {
                        const float a = arow[cp];
                        const float* brow = B.bptr(pb, jb, cp);
                        for (int j = 0; j < jmax - j0; ++j)
                            crow[j0 + j] += a * brow[j];
                    }
                }
            }
        }
    }
}

// ---------- bench ----------
template <typename F>
static void bench(const char* name, int m, int n, int k, int iters, F fn) {
    for (int i = 0; i < 2; ++i) fn();
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) fn();
    double t1 = now_ms();
    double gflops = 2.0 * m * n * k * iters / ((t1 - t0) * 1e6);
    printf("%-20s %9.3f ms/iter  %8.2f GFLOPS\n", name, (t1 - t0) / iters, gflops);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int iters = argc > 1 ? atoi(argv[1]) : 20;
    int bs = argc > 2 ? atoi(argv[2]) : 32;

    const int shapes[][3] = {
        {1024, 1024, 1024},
        {1024, 50, 1024},
        {4096, 50, 1024},
        {1024, 50, 4096},
        {5000, 50, 1024},
        {1024, 256, 1024},
        {4096, 256, 1024},
    };

    printf("Fair blocked-GEMM layout bench (F32), block=%d, iters=%d\n", bs, iters);
    printf("Same blocked ikj kernel; only data layout differs.\n\n");

    for (auto& sh : shapes) {
        int m = sh[0], n = sh[1], k = sh[2];
        std::vector<float> A((size_t)m * k), B((size_t)k * n), C((size_t)m * n), Cref((size_t)m * n);
        for (size_t i = 0; i < A.size(); ++i) A[i] = (float)(i % 7) * 0.001f;
        for (size_t i = 0; i < B.size(); ++i) B[i] = (float)(i % 5) * 0.001f;

        // reference: naive row-major ikj
        for (int i = 0; i < m; ++i)
            for (int p = 0; p < k; ++p) {
                const float a = A[(size_t)i * k + p];
                for (int j = 0; j < n; ++j)
                    Cref[(size_t)i * n + j] += a * B[(size_t)p * n + j];
            }

        printf("=== M=%d N=%d K=%d (%.2f MB) ===\n", m, n, k, (m*k+k*n+m*n)*4/1e6);

        // row-major (blocked over the same BS, no packing)
        RowMajor rm(A, m, k, bs), rmb(B, k, n, bs);
        auto run_rm = [&]() { blocked_gemm(rm, rmb, C.data(), m, n, k, bs); };
        bench("row-major", m, n, k, iters, run_rm);
        for (size_t i = 0; i < C.size(); ++i) C[i] -= Cref[i];
        double d_rm = 0; for (auto v : C) d_rm += fabs(v);

        // packed
        Packed pa(A.data(), m, k, bs), pb(B.data(), k, n, bs);
        auto run_pk = [&]() { blocked_gemm(pa, pb, C.data(), m, n, k, bs); };
        bench("packed", m, n, k, iters, run_pk);
        for (size_t i = 0; i < C.size(); ++i) C[i] -= Cref[i];
        double d_pk = 0; for (auto v : C) d_pk += fabs(v);

        // morton
        Morton ma(A.data(), m, k, bs), mb2(B.data(), k, n, bs);
        auto run_mo = [&]() { blocked_gemm(ma, mb2, C.data(), m, n, k, bs); };
        bench("morton", m, n, k, iters, run_mo);
        for (size_t i = 0; i < C.size(); ++i) C[i] -= Cref[i];
        double d_mo = 0; for (auto v : C) d_mo += fabs(v);

        double refsum = 0; for (auto v : Cref) refsum += fabs(v);
        printf("  [err] row=%.3e packed=%.3e morton=%.3e (ref=%.3e)\n\n", d_rm, d_pk, d_mo, refsum);
    }
    return 0;
}