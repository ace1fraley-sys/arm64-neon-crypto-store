# Imperator ARM64 NEON 6-in-1 Engine & Crypto Arbitrage Toolkit

Zero-dependency **C11 + ARMv8.2-A NEON / DotProd / FP16 / Crypto** systems engines and sanitized Python market scanners built and verified on Android Termux / Linux ARM64.

## Get the Full Commercial Packs
* **[Crypto Triangular Arbitrage & Paper Trading Toolkit ($29)](https://gumroad.com)** — 7 modular Python scanners, spread rankers & risk-free paper trader (`STORE_13`).
* **[ARM64 NEON 6-in-1 Algorithmic & Web HUD Suite ($19)](https://gumroad.com)** — 11 standalone C11/NEON source files + zero-dependency embedded C11 web server (`STORE_12`).

## Verified Head-to-Head Benchmarks (MediaTek MT6835 ARM64)

| Domain | Baseline | Optimized Engine | Speedup |
| :--- | :--- | :--- | :--- |
| **Graph Shortest-Path** (`2M` nodes / `16M` edges) | `28,720.36 ms` | **`42.43 ms`** (`8C Bitset MITM`) | **`676.83x FASTER`** |
| **3D Spatial Geometry** (`2M` FP32 points) | `5,410.66 ms` | **`84.99 ms`** (`Circle-in-Square NEON`) | **`63.66x FASTER`** |
| **INT8 Matrix Multiply** (`1024×1024×1024`) | `700.62 ms` | **`20.08 ms`** (`8C 4x4 SDOT GEMM`) | **`34.89x FASTER`** |
| **1024-Bit Vector Search** (`1M` vectors) | `18,532.01 ms` | **`2,154.07 ms`** (`SoA 256-Bit Sieve`) | **`8.60x FASTER`** |
