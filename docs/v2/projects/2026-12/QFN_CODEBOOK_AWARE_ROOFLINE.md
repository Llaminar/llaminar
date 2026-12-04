# QFN Codebook-Aware Hardware Roofline Reference (`2026-12`)

Reproducible generator: [`qfn_roofline_model.py`](file:///home/vscode/.gemini/antigravity-cli/brain/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/scratch/qfn_roofline_model.py).

## 1. Empirical Hardware Ceilings (`4xMI50`, `gfx906`, TP=4)

Anchored directly to measurements on our 4xMI50 rig ([QFN_MI50_EMPIRICAL_COMPUTE_MEMORY_REFERENCE.md](file:///workspaces/llaminar/docs/v2/projects/2026-11/QFN_MI50_EMPIRICAL_COMPUTE_MEMORY_REFERENCE.md#L39-L47) + GPU-1 HBM2 R/W microbenchmarks):

- **HBM2 streaming read-only (4-card median)**: `876.8 GB/s` (sustained GEMM read-heavy `η = 0.92 -> 806.7 GB/s`).
- **HBM2 simultaneous 2-stream R+W copy (21+21 MB NT)**: `661.5 GB/s`.
- **HBM2 4-stream `P1_Norm`-like R+W+Q8 (zero compute)**: `543.2 GB/s` (`96.52 µs` C1 bare-metal floor).
- **Sustained 60-CTA VALU issue rate (4-card median)**: `91.85 G-wave64/s` (`5,878.4 G-lane/s`, `1.531 GHz` sustained all-CU clock -> `47.03 TOPS` raw `v_dot4`, `23.51 TFLOP/s` raw FP16 `v_dot2_f32_f16`, `11.76 TFLOP/s` raw FP32 `v_fma_f32`).
- **Sustainable VALU efficiencies**: Dense quant GEMM `0.83` (`Q8_0 = 28.3 TOPS`, `Q6_K = 20.6 TOPS` vs `19.94` meas.); Pure FP32 GEMM `0.90`; Prefill MoE `0.80`; Decode `M=1` GEMV `0.28` (empirically measured `25–28%` Dot4 ref across G01–G15); MTP `M=8` verify `0.55`.
- **Fixed topology floors**: PCIe3 x16 4-GPU `PeerPush` wire (`20.30 ms` PF, `1.05 ms` M1, `1.50 ms` f7), `1,632` cooperative grid barriers (`4.08 ms` PF), PLE/Final/LMHead (`3.50 ms`), QSA FA2/Indexer/RoPE (`3.00 ms`), TP skew (`1.20 ms`).
- **Exact GGUF unquantized projections (all 14 mixes)**: `ffn_gate_inp.weight` (Router, `48L × 2560 × 512`) is **`F32`** (`7.23 ms` MI50 FP32 roof); `indexer.{q,k}_proj` (`12L × 2560 × 640`) is **`BF16`** (`1.30 ms` `fdot2` roof).

## 2. Optimal `gfx906` Per-Codebook Instruction Costs (per 32 weights)

| Codebook | Bytes/32 | Unpack VALU + LDS | Compute VALU/row | Limiter on MI50 |
|---|---:|---:|---:|---|
| `Q8_0` | `34.00` | `1` | `11` (`8 dot4 + 3 sym32`) | HBM2 |
| `Q6_K` | `26.25` | `28` + `8` LDS (`sQhLut`) | `14` (`8 dot4 + 6 dual16`) | VALU (2× scales) |
| `Q5_K` / `Q5_1` / `Q5_0` | `22` / `24` / `22` | `46` / `34` / `46` | `12` / `12` / `11` | VALU (C1), HBM (C2) |
| `Q4_K` | `18.00` | `24` | `12` (`8 dot4 + 4 asym32`) | Balanced (cheapest 4b) |
| `IQ4_NL` / `IQ4_XS` | `18.0` / `17.0` | `57` / `64` | `11` | VALU (PF & M1) |
| `IQ3_XXS` | `12.25` | `72` + `8` LDS | `11` | Heavy VALU |
| `Q2_0` | `10.00` | `44` (`v_perm_b32`) | `11` | VALU |
| `IQ2_S` / `IQ2_XS` / `IQ2_XXS` | `10.25`–`8.25` | `66`–`74` + `4` `ds_b64` | `14` (`8 dot4 + 6 dual16`) | Heavy VALU + 2× scales |
| `F32` / `BF16` | `128` / `64` | `0` / `32` (+`32` act) | `32` (`v_fma_f32`) | FP32 FMA (+HBM) |

## 3. Calibrated `4xMI50 (4xROCm)` 85% Roofline Gates — All 14 QFN Quant Mixes

| Quant Mix | PF Roof (`595t`) | **PF 85% Gate** | PF Lim | M1 Roof | **M1 85% Gate** | M1 Lim | f7 Roof | **f7 85% Gate** |
|---|---:|---:|---|---:|---:|---|---:|---:|
| `BF16` | `410.9 ms` | **`483.4 ms`** | BF16-F | `8.97 ms` | **`10.55 ms`** | BF16-F | `22.37 ms` | **`26.31 ms`** |
| `Q8_0` | `209.5 ms` | **`246.5 ms`** | HBM | `6.22 ms` | **`7.31 ms`** | HBM | `15.01 ms` | **`17.65 ms`** |
| `UD-Q6_K_XL` | `203.7 ms` | **`239.6 ms`** | MIX | `6.09 ms` | **`7.16 ms`** | HBM | `14.24 ms` | **`16.75 ms`** |
| `UD-Q5_K_XL` | `202.3 ms` | **`238.0 ms`** | MIX | `6.17 ms` | **`7.26 ms`** | MIX | `13.80 ms` | **`16.24 ms`** |
| `UD-Q4_K_XL` | `192.4 ms` | **`226.3 ms`** | MIX | `5.94 ms` | **`6.99 ms`** | VALU | `12.94 ms` | **`15.23 ms`** |
| `IQ4_NL` (local) | `196.8 ms` | **`231.5 ms`** | VALU | `6.31 ms` | **`7.42 ms`** | VALU | `12.67 ms` | **`14.90 ms`** |
| `UD-IQ4_XS` | `205.8 ms` | **`242.2 ms`** | VALU | `6.07 ms` | **`7.14 ms`** | VALU | `12.96 ms` | **`15.25 ms`** |
| `UD-Q3_K_XL` | `206.3 ms` | **`242.8 ms`** | VALU | `6.10 ms` | **`7.17 ms`** | VALU | `12.95 ms` | **`15.23 ms`** |
| `UD-IQ3_XXS` | `210.1 ms` | **`247.1 ms`** | VALU | `6.06 ms` | **`7.13 ms`** | VALU | `12.85 ms` | **`15.12 ms`** |
| `UD-Q2_K_XL` | `207.4 ms` | **`244.0 ms`** | VALU | `6.11 ms` | **`7.19 ms`** | VALU | `12.82 ms` | **`15.08 ms`** |
| `UD-Q2_0` | `205.9 ms` | **`242.3 ms`** | VALU | `6.15 ms` | **`7.24 ms`** | VALU | `12.73 ms` | **`14.97 ms`** |
| `UD-IQ2_XS` | `208.3 ms` | **`245.1 ms`** | VALU | `6.10 ms` | **`7.17 ms`** | VALU | `12.78 ms` | **`15.03 ms`** |
| `UD-IQ1_M` | `206.0 ms` | **`242.4 ms`** | VALU | `6.16 ms` | **`7.25 ms`** | VALU | `12.74 ms` | **`14.98 ms`** |
| `UD-IQ1_S` | `206.7 ms` | **`243.1 ms`** | VALU | `6.15 ms` | **`7.24 ms`** | VALU | `12.72 ms` | **`14.97 ms`** |

## 4. `UD-IQ4_XS` `s_memrealtime` Subphase Validation (`ab81e1460`)

Zero subphases exceed 100%; remaining shared prefill headroom (`~18 ms` recoverable across ALL mixes) sits in `MoE_DN C1` (`+3.80 ms`), `MoE_GU C2` (`+3.71 ms`), `GDN_WY` (`+4.16 ms`), `P1_Norm` (`+3.07 ms`), and `P2a_HCDown+P2b` (`+4.11 ms`).

| Subphase | Roof | X-Ray Meas | Eff % | Headroom |
|---|---:|---:|---:|---:|
| `GDN_Dense` (36L) | `28.65 ms` | `29.59 ms` | `96.8%` | `+0.94 ms` |
| `MoE_GU C1` (48L) | `26.80 ms` | `27.79 ms` | `96.4%` | `+0.99 ms` |
| `HCFFN_Router F32` (48L) | `7.23 ms` | `7.77 ms` | `93.1%` | `+0.54 ms` |
| `MoE_DN C2` (48L) | `3.96 ms` | `4.39 ms` | `90.1%` | `+0.43 ms` |
| `P3_HCUp+Epil` (96L) | `32.13 ms` | `35.86 ms` | `89.6%` | `+3.73 ms` |
| `QSA_Dense+KeyQry` (12L) | `9.93 ms` | `11.37 ms` | `87.3%` | `+1.44 ms` |
| `P2a_HCDown` (96L) | `15.06 ms` | `18.13 ms` | `83.1%` | `+3.07 ms` |
| `HCFFN_TopK+Fold` (48L) | `5.35 ms` | `6.65 ms` | `80.5%` | `+1.30 ms` |
| `P1_Norm` (96L) | `10.76 ms` | `13.83 ms` | `77.8%` | `+3.07 ms` |
| `MoE_DN C1` (48L) | `11.06 ms` | `14.86 ms` | `74.5%` | `+3.80 ms` |
| `HCFFN_Shared` (48L) | `3.54 ms` | `4.86 ms` | `72.8%` | `+1.32 ms` |
| `GDN_WY+Conv+AB` (36L) | `10.95 ms` | `15.11 ms` | `72.5%` | `+4.16 ms` |
| `MoE_GU C2` (48L) | `7.21 ms` | `10.92 ms` | `66.1%` | `+3.71 ms` |
| `P2b_DownRed` (96L) | `1.15 ms` | `2.19 ms` | `52.5%` | `+1.04 ms` |
