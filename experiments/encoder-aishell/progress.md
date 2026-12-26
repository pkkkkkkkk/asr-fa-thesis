# AISHELL-1 编码器重测进展

## 1. Mel 导出工具

2026-12-26，代码基点 bc76be7。使用 GNU C++ 13.3、CMake Release、两路构建，生成 results/encoder-aishell-build/encoder-real-mel。动态依赖解析通过，链接原生 GPU 基线目录的 libmtmd 和 ggml。构建日志只有旧引擎头文件的未使用函数警告。二进制 SHA-256 为 9be4ef045e571a9bbbd797308deb6a5f437605bef5c10a41d17ecdfc12d751df。
