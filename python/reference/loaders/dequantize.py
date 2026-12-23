"""
GGUF Dequantization Utilities

Converts quantized GGUF tensor data to FP32 for PyTorch model load    # Interleave to get correct order (low, high, low, high, ...)
    unpacked = np.empty((full_blocks, 32), dtype=np.uint8)
    unpacked[:, 0::2] = low_nibbles
    unpacked[:, 1::2] = high_nibbles
    
    # Convert unsigned 4-bit to signed: subtract 8 to get range (-8 to 7)
    # This matches llama.cpp's dequantize_row_q4_0: (nibble - 8)
    # Previous code used (nibble > 7 ? nibble - 16 : nibble) which was WRONG
    unpacked_signed = unpacked.astype(np.int16) - 8  # Use int16 to avoid overflow
    
    # Apply scales (broadcast over block elements)
    dequantized = unpacked_signed.astype(np.float32) * scales[:, np.newaxis]ts Q4_0, Q8_0, Q6_K, and F16 quantization formats.

Port of dequantization logic from:
- src/repacker.cpp (Q4_0, Q8_0, F16)
- src/model_loader.cpp (Q6_K via llama.cpp)
- llama.cpp/ggml (K-quantization formats)

Author: David Sanftenberg
"""

import struct
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from typing import Tuple
from .gguf_parser import GGUFTensorType


_IQ_SIGN_MASKS = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint8)


def fp16_to_fp32(fp16_bytes: bytes) -> float:
    """
    Convert IEEE 754 half-precision (FP16) to single-precision (FP32).
    
    Args:
        fp16_bytes: 2-byte FP16 representation
        
    Returns:
        FP32 float value
    """
    # Unpack as uint16
    bits = struct.unpack('<H', fp16_bytes)[0]
    
    # Extract sign, exponent, mantissa
    sign = (bits >> 15) & 0x1
    exponent = (bits >> 10) & 0x1F
    mantissa = bits & 0x3FF
    
    # Handle special cases
    if exponent == 0:
        if mantissa == 0:
            # Zero
            return -0.0 if sign else 0.0
        else:
            # Denormalized number
            value = mantissa / 1024.0 * (2.0 ** -14)
            return -value if sign else value
    elif exponent == 31:
        if mantissa == 0:
            # Infinity
            return float('-inf') if sign else float('inf')
        else:
            # NaN
            return float('nan')
    else:
        # Normalized number
        value = (1.0 + mantissa / 1024.0) * (2.0 ** (exponent - 15))
        return -value if sign else value


def dequantize_q4_0(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q4_0 format to FP32 (VECTORIZED).
    
    Q4_0 Format:
    - Block size: 32 elements
    - Block layout: 2 bytes (FP16 scale) + 16 bytes (32 x 4-bit values)
    - Total block size: 18 bytes
    - 4-bit values are signed (-8 to 7)
    
    Args:
        data: Raw quantized data
        n_elements: Total number of elements to dequantize
        
    Returns:
        NumPy array of FP32 values
    """
    BLOCK_BYTES = 18  # 2 (scale) + 16 (data)
    
    # Convert entire data to numpy array for vectorized operations
    data_array = np.frombuffer(data, dtype=np.uint8)
    
    # Reshape to blocks (may truncate partial block)
    full_blocks = len(data) // BLOCK_BYTES
    data_blocks = data_array[:full_blocks * BLOCK_BYTES].reshape(full_blocks, BLOCK_BYTES)
    
    # Extract scales (first 2 bytes of each block) - vectorized FP16 conversion
    scale_bytes = data_blocks[:, :2].copy()
    scales = np.frombuffer(scale_bytes.tobytes(), dtype=np.float16).astype(np.float32)
    
    # Extract quantized data (remaining 16 bytes per block)
    quant_data = data_blocks[:, 2:].reshape(full_blocks, 16)
    
    # Unpack 4-bit values vectorized
    # Each byte contains 2 4-bit values (lower 4 bits, upper 4 bits)
    low_nibbles = quant_data & 0x0F  # Lower 4 bits
    high_nibbles = (quant_data >> 4) & 0x0F  # Upper 4 bits
    
    # Layout matches llama.cpp: low nibbles in first half, high nibbles in second half
    # For a block of 32 values from 16 bytes:
    # byte[0] -> values[0] (low) and values[16] (high)
    # byte[1] -> values[1] (low) and values[17] (high)
    # ...
    # byte[15] -> values[15] (low) and values[31] (high)
    unpacked = np.empty((full_blocks, 32), dtype=np.uint8)
    unpacked[:, :16] = low_nibbles   # First half: low nibbles
    unpacked[:, 16:] = high_nibbles  # Second half: high nibbles
    
    # Convert unsigned 4-bit to signed: subtract 8 to get range (-8 to 7)
    # This matches llama.cpp's dequantize_row_q4_0: (nibble - 8)
    unpacked_signed = unpacked.astype(np.int16) - 8  # Use int16 to avoid overflow
    
    # Apply scales (broadcast over block elements)
    dequantized = unpacked_signed.astype(np.float32) * scales[:, np.newaxis]
    
    # Flatten and truncate to actual element count
    result = dequantized.flatten()[:n_elements]
    
    # Handle partial last block if exists
    if len(result) < n_elements:
        # Slow path for remaining elements
        remaining = n_elements - len(result)
        last_block_offset = full_blocks * BLOCK_BYTES
        
        if last_block_offset < len(data):
            scale_bytes = data[last_block_offset:last_block_offset + 2]
            scale = fp16_to_fp32(scale_bytes)
            
            partial_result = np.zeros(remaining, dtype=np.float32)
            for i in range(remaining):
                byte_idx = i // 2
                packed_byte = data[last_block_offset + 2 + byte_idx]
                
                if i % 2 == 0:
                    quantized_val = packed_byte & 0x0F
                else:
                    quantized_val = (packed_byte >> 4) & 0x0F
                
                # Match llama.cpp: subtract 8 from nibble value (not conditional subtraction)
                quantized_val_signed = quantized_val - 8
                
                partial_result[i] = scale * quantized_val_signed
            
            result = np.concatenate([result, partial_result])
    
    return result


def dequantize_bf16(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize BF16 tensor data to FP32.

    GGUF stores BF16 as little-endian uint16 bfloat payloads. To widen to
    FP32, place the 16 BF16 bits in the high half of each IEEE-754 float.
    """
    raw = np.frombuffer(data[:n_elements * 2], dtype='<u2').astype(np.uint32)
    return (raw << 16).view(np.float32)


def dequantize_q8_0(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q8_0 format to FP32 (VECTORIZED).
    
    Q8_0 Format:
    - Block size: 32 elements
    - Block layout: 2 bytes (FP16 scale) + 32 bytes (32 x int8 values)
    - Total block size: 34 bytes
    
    Args:
        data: Raw quantized data
        n_elements: Total number of elements to dequantize
        
    Returns:
        NumPy array of FP32 values
    """
    BLOCK_BYTES = 34  # 2 (scale) + 32 (data)
    
    # Convert to numpy array
    data_array = np.frombuffer(data, dtype=np.uint8)

    # Reshape to blocks
    full_blocks = len(data) // BLOCK_BYTES
    data_blocks = data_array[:full_blocks * BLOCK_BYTES].reshape(full_blocks, BLOCK_BYTES)

    # Extract scales (first 2 bytes of each block) — view as FP16 directly.
    # The original code did `data_blocks[:, :2].copy().tobytes()` which forced
    # two extra copies before the FP16 cast. We can skip that by reinterpreting
    # the underlying bytes as FP16 since data_array is contiguous and we know
    # each block's first 2 bytes are the scale.
    scales_view = data_array[:full_blocks * BLOCK_BYTES].view(np.uint8).reshape(full_blocks, BLOCK_BYTES)
    scales = np.ascontiguousarray(scales_view[:, :2]).view(np.float16).reshape(full_blocks).astype(np.float32)

    # Extract quantized data (remaining 32 bytes per block) and reinterpret as
    # signed int8 directly — no intermediate `.copy()` is needed because we
    # immediately astype to FP32 (which already produces a fresh array).
    quant_signed = data_blocks[:, 2:].view(np.int8)

    # Apply scales in place. Expert tensors can contain ~800M values on the
    # 122B MoE model; an out-of-place multiply retained both a 3 GiB float
    # conversion and a second 3 GiB result per worker during reference loading.
    dequantized = quant_signed.astype(np.float32)
    dequantized *= scales[:, np.newaxis]

    # Reshape (no copy) instead of flatten (always copies). Since `dequantized`
    # is C-contiguous from the multiplication above, reshape returns a view.
    result = dequantized.reshape(-1)[:n_elements]
    
    # Handle partial last block if exists
    if len(result) < n_elements:
        remaining = n_elements - len(result)
        last_block_offset = full_blocks * BLOCK_BYTES
        
        if last_block_offset < len(data):
            scale_bytes = data[last_block_offset:last_block_offset + 2]
            scale = fp16_to_fp32(scale_bytes)
            
            partial_data = data[last_block_offset + 2:last_block_offset + 2 + remaining]
            partial_signed = np.frombuffer(partial_data, dtype=np.int8)
            partial_result = partial_signed.astype(np.float32) * scale
            
            result = np.concatenate([result, partial_result])
    
    return result


def dequantize_q6_k(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q6_K (6-bit K-quant) to FP32 (VECTORIZED).

    block_q6_K layout (210 bytes per 256 elements):
      - ql[128] (128 bytes, offset 0): lower 4 bits of each quant
      - qh[64] (64 bytes, offset 128): upper 2 bits of each quant (4 per byte)
      - scales[16] (16 bytes, offset 192, int8): per-sub-block scales
      - d (FP16, 2 bytes, offset 208): super-block scale

    Dequant formula: value = d * scales[sub_block] * (6bit_quant - 32)
    """
    QK_K = 256
    BLOCK_BYTES = 210

    full_blocks = n_elements // QK_K
    result = np.zeros(n_elements, dtype=np.float32)

    if full_blocks == 0:
        return result

    data_array = np.frombuffer(data[:full_blocks * BLOCK_BYTES], dtype=np.uint8)
    data_blocks = data_array.reshape(full_blocks, BLOCK_BYTES)

    # Extract fields per block_q6_K struct layout
    ql = data_blocks[:, 0:128]       # (num_blocks, 128) lower 4 bits
    qh = data_blocks[:, 128:192]     # (num_blocks, 64) upper 2 bits
    sc = data_blocks[:, 192:208].copy().view(np.int8)  # (num_blocks, 16) signed
    d = np.frombuffer(data_blocks[:, 208:210].copy().tobytes(), dtype=np.float16).astype(np.float32)

    # Build 6-bit quants as uint8 (N, 256) in the llama.cpp Q6_K element order:
    #   Each half (128 elems) uses ql[64] for low 4 bits, qh[32] for upper 2 bits.
    #   Output element order per half: (ql_lo & 0xF), (ql_hi & 0xF), (ql_lo >> 4), (ql_hi >> 4)
    quants = np.empty((full_blocks, QK_K), dtype=np.uint8)
    for half in range(2):
        ql_lo = ql[:, half * 64:half * 64 + 32]
        ql_hi = ql[:, half * 64 + 32:(half + 1) * 64]
        qh_h  = qh[:, half * 32:(half + 1) * 32]
        off = half * 128
        quants[:, off:off+32]       = (ql_lo & 0xF) | (((qh_h >> 0) & 3) << 4)
        quants[:, off+32:off+64]    = (ql_hi & 0xF) | (((qh_h >> 2) & 3) << 4)
        quants[:, off+64:off+96]    = (ql_lo >> 4)  | (((qh_h >> 4) & 3) << 4)
        quants[:, off+96:off+128]   = (ql_hi >> 4)  | (((qh_h >> 6) & 3) << 4)

    # 3D reshape: 16 groups of 16 elements, each group has one scale value.
    # Broadcasting (N,16,1) scale × (N,16,16) quants avoids materializing (N,256) scale array.
    q_3d = quants.reshape((full_blocks, 16, 16)).astype(np.float32)
    q_3d -= 32
    sc_3d = sc.astype(np.float32).reshape((full_blocks, 16, 1))
    q_3d *= d[:, np.newaxis, np.newaxis] * sc_3d

    result[:full_blocks * QK_K] = q_3d.reshape(-1)
    return result


def dequantize_q4_1(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q4_1 (4-bit with per-block scale and minimum) to FP32 (VECTORIZED).
    
    Q4_1 format:
    - Scale (FP16, 2 bytes)
    - Minimum (FP16, 2 bytes)  
    - Quantized values (32 x 4-bit, packed in 16 bytes)
    - Block size: 32 elements
    - Total block size: 20 bytes
    
    Formula: value = scale * quant + minimum
    
    Args:
        data: Raw Q4_1 data
        n_elements: Total number of elements
        
    Returns:
        NumPy array of FP32 values
    """
    QK = 32
    BLOCK_BYTES = 20  # 2 + 2 + 16
    
    full_blocks = n_elements // QK
    remainder = n_elements % QK
    
    # Pre-allocate
    result = np.zeros(n_elements, dtype=np.float32)
    
    if full_blocks == 0:
        if remainder > 0:
            # Handle partial block - low nibbles for first 16, high nibbles for next 16
            scale = fp16_to_fp32(data[0:2])
            minimum = fp16_to_fp32(data[2:4])
            for i in range(remainder):
                if i < 16:
                    q = data[4 + i] & 0x0F
                else:
                    q = (data[4 + i - 16] >> 4) & 0x0F
                result[i] = scale * q + minimum
        return result
    
    # Vectorized processing for full blocks
    data_array = np.frombuffer(data[:full_blocks * BLOCK_BYTES], dtype=np.uint8)
    data_blocks = data_array.reshape(full_blocks, BLOCK_BYTES)
    
    # Extract scales and minimums - VECTORIZED
    scales_bytes = data_blocks[:, :2].tobytes()
    mins_bytes = data_blocks[:, 2:4].tobytes()
    scales = np.frombuffer(scales_bytes, dtype=np.float16).astype(np.float32)
    mins = np.frombuffer(mins_bytes, dtype=np.float16).astype(np.float32)
    
    # Extract quantized data
    quants_packed = data_blocks[:, 4:]  # Shape: (num_blocks, 16)
    
    # Unpack 4-bit values - VECTORIZED
    # Layout matches llama.cpp: low nibbles in first half, high nibbles in second half
    # byte[j] -> element j (low nibble) and element j+16 (high nibble)
    quants = np.empty((full_blocks, QK), dtype=np.uint8)
    quants[:, :16] = quants_packed & 0x0F
    quants[:, 16:] = (quants_packed >> 4) & 0x0F
    
    # Dequantize: scale * quant + minimum - FULLY VECTORIZED
    scales_expanded = scales[:, np.newaxis]
    mins_expanded = mins[:, np.newaxis]
    result_blocks = scales_expanded * quants.astype(np.float32) + mins_expanded
    
    # Flatten
    result[:full_blocks * QK] = result_blocks.reshape(-1)
    
    # Handle remainder
    if remainder > 0:
        offset = full_blocks * BLOCK_BYTES
        scale = fp16_to_fp32(data[offset:offset+2])
        minimum = fp16_to_fp32(data[offset+2:offset+4])
        for i in range(remainder):
            if i < 16:
                q = data[offset + 4 + i] & 0x0F
            else:
                q = (data[offset + 4 + i - 16] >> 4) & 0x0F
            result[full_blocks * QK + i] = scale * q + minimum
    
    return result


def dequantize_q5_0(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q5_0 (5-bit) to FP32 (VECTORIZED).
    
    Q5_0 format:
    - Scale (FP16, 2 bytes)
    - High bits (32 bits packed in 4 bytes)
    - Low bits (32 x 4-bit, packed in 16 bytes)
    - Block size: 32 elements
    - Total block size: 22 bytes
    
    Each 5-bit value is split: 1 high bit + 4 low bits
    
    Args:
        data: Raw Q5_0 data
        n_elements: Total number of elements
        
    Returns:
        NumPy array of FP32 values
    """
    QK = 32
    BLOCK_BYTES = 22  # 2 + 4 + 16
    
    full_blocks = n_elements // QK
    remainder = n_elements % QK
    
    result = np.zeros(n_elements, dtype=np.float32)
    
    if full_blocks == 0 and remainder > 0:
        # Single partial block fallback
        scale = fp16_to_fp32(data[0:2])
        high_bits = int.from_bytes(data[2:6], byteorder='little')
        quants = []
        for i in range(remainder):
            byte_idx = i // 2
            if i % 2 == 0:
                low = data[6 + byte_idx] & 0x0F
            else:
                low = (data[6 + byte_idx] >> 4) & 0x0F
            high = (high_bits >> i) & 1
            q = (high << 4) | low
            if q >= 16:
                q -= 32
            result[i] = scale * q
        return result
    
    if full_blocks == 0:
        return result
    
    # Vectorized processing
    data_array = np.frombuffer(data[:full_blocks * BLOCK_BYTES], dtype=np.uint8)
    data_blocks = data_array.reshape(full_blocks, BLOCK_BYTES)
    
    # Extract scales - VECTORIZED
    scales_bytes = data_blocks[:, :2].tobytes()
    scales = np.frombuffer(scales_bytes, dtype=np.float16).astype(np.float32)
    
    # Extract high bits (4 bytes = 32 bits per block)
    high_bits_packed = data_blocks[:, 2:6]
    high_bits = np.unpackbits(high_bits_packed, axis=1, bitorder='little')[:, :QK]
    
    # Extract low bits (16 bytes = 32 x 4-bit per block)
    low_bits_packed = data_blocks[:, 6:]
    low_bits = np.empty((full_blocks, QK), dtype=np.uint8)
    low_bits[:, 0::2] = low_bits_packed & 0x0F
    low_bits[:, 1::2] = (low_bits_packed >> 4) & 0x0F
    
    # Combine high + low bits - VECTORIZED
    quants = ((high_bits.astype(np.uint8) << 4) | low_bits).astype(np.int8)
    
    # Convert to signed - VECTORIZED
    quants = np.where(quants >= 16, quants - 32, quants)
    
    # Dequantize - VECTORIZED
    scales_expanded = scales[:, np.newaxis]
    result_blocks = scales_expanded * quants.astype(np.float32)
    
    # Flatten
    result[:full_blocks * QK] = result_blocks.reshape(-1)
    
    # Handle remainder
    if remainder > 0:
        offset = full_blocks * BLOCK_BYTES
        scale = fp16_to_fp32(data[offset:offset+2])
        high_bits = int.from_bytes(data[offset+2:offset+6], byteorder='little')
        for i in range(remainder):
            byte_idx = i // 2
            if i % 2 == 0:
                low = data[offset + 6 + byte_idx] & 0x0F
            else:
                low = (data[offset + 6 + byte_idx] >> 4) & 0x0F
            high = (high_bits >> i) & 1
            q = (high << 4) | low
            if q >= 16:
                q -= 32
            result[full_blocks * QK + i] = scale * q
    
    return result


def _dequantize_q6_k_fallback(data: bytes, n_elements: int) -> np.ndarray:
    """Scalar fallback for Q6_K (matches llama.cpp dequantize_row_q6_K exactly)."""
    QK_K = 256
    BLOCK_BYTES = 210

    result = np.zeros(n_elements, dtype=np.float32)
    num_blocks = (n_elements + QK_K - 1) // QK_K

    for block_idx in range(num_blocks):
        block_offset = block_idx * BLOCK_BYTES
        if block_offset + BLOCK_BYTES > len(data):
            break

        d = fp16_to_fp32(data[block_offset + 208:block_offset + 210])
        ql = data[block_offset + 0:block_offset + 128]
        qh = data[block_offset + 128:block_offset + 192]
        sc_raw = data[block_offset + 192:block_offset + 208]
        sc = np.frombuffer(sc_raw, dtype=np.int8)

        ql_off = 0
        qh_off = 0
        sc_off = 0
        y_off = block_idx * QK_K

        for _half in range(2):
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql[ql_off + l] & 0xF) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32

                idx = y_off + l
                if idx < n_elements:
                    result[idx] = d * sc[sc_off + is_idx + 0] * q1
                if idx + 32 < n_elements:
                    result[idx + 32] = d * sc[sc_off + is_idx + 2] * q2
                if idx + 64 < n_elements:
                    result[idx + 64] = d * sc[sc_off + is_idx + 4] * q3
                if idx + 96 < n_elements:
                    result[idx + 96] = d * sc[sc_off + is_idx + 6] * q4

            ql_off += 64
            qh_off += 32
            sc_off += 8
            y_off += 128

    return result


def dequantize_q4_k(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q4_K (4-bit K-quantization) to FP32 (VECTORIZED).

    Q4_K format (super-block of 256 elements, 144 bytes):
      - d (FP16, 2 bytes): super-block scale
      - dmin (FP16, 2 bytes): super-block min offset
      - scales (12 bytes): packed 6-bit scale/min for 8 sub-blocks
      - qs (128 bytes): 4-bit quants (two per byte, 256 total)

    Dequant formula per sub-block pair (64 elements):
      first 32:  d * sc[2j]   * (qs[l] & 0xF) - dmin * m[2j]
      next 32:   d * sc[2j+1] * (qs[l] >> 4)   - dmin * m[2j+1]

    Scale extraction (get_scale_min_k4):
      j < 4: sc = scales[j] & 63,     m = scales[j+4] & 63
      j >= 4: sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4),
              m  = (scales[j+4] >> 4)  | ((scales[j]   >> 6) << 4)

    Args:
        data: Raw Q4_K data
        n_elements: Total elements

    Returns:
        FP32 numpy array
    """
    QK_K = 256
    BLOCK_BYTES = 144  # 2+2+12+128
    n_blocks = (n_elements + QK_K - 1) // QK_K

    data_arr = np.frombuffer(data, dtype=np.uint8)
    full_blocks = min(n_blocks, len(data) // BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    blocks = data_arr[:full_blocks * BLOCK_BYTES].reshape(full_blocks, BLOCK_BYTES)

    # --- Extract d and dmin (FP16) ---
    d = np.frombuffer(blocks[:, 0:2].copy().tobytes(), dtype=np.float16).astype(np.float32)
    dmin = np.frombuffer(blocks[:, 2:4].copy().tobytes(), dtype=np.float16).astype(np.float32)

    # --- Unpack 6-bit scales and mins from 12 bytes → 8 pairs each ---
    # Same layout as Q5_K (get_scale_min_k4)
    sr = blocks[:, 4:16]  # (n_blocks, 12)

    sc = np.empty((full_blocks, 8), dtype=np.float32)
    m_arr = np.empty((full_blocks, 8), dtype=np.float32)

    # j < 4: sc = scales[j] & 63, m = scales[j+4] & 63
    sc[:, 0:4] = (sr[:, 0:4] & 0x3F).astype(np.float32)
    m_arr[:, 0:4] = (sr[:, 4:8] & 0x3F).astype(np.float32)

    # j >= 4: sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
    #          m = (scales[j+4] >> 4)  | ((scales[j] >> 6) << 4)
    sc[:, 4:8] = ((sr[:, 8:12] & 0x0F) | ((sr[:, 0:4] >> 6) << 4)).astype(np.float32)
    m_arr[:, 4:8] = ((sr[:, 8:12] >> 4) | ((sr[:, 4:8] >> 6) << 4)).astype(np.float32)

    # --- Extract qs (128 bytes of 4-bit quants) ---
    qs = blocks[:, 16:144]  # (n_blocks, 128)

    # --- Dequantize 256 elements per block in 4 iterations of 64 ---
    result_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for j in range(4):
        qs_chunk = qs[:, j*32:(j+1)*32]  # (n_blocks, 32)

        low_nibs = (qs_chunk & 0x0F).astype(np.float32)       # first 32 elements
        high_nibs = ((qs_chunk >> 4) & 0x0F).astype(np.float32)  # next 32 elements

        d1 = (d * sc[:, 2*j])[:, np.newaxis]
        m1 = (dmin * m_arr[:, 2*j])[:, np.newaxis]
        d2 = (d * sc[:, 2*j+1])[:, np.newaxis]
        m2 = (dmin * m_arr[:, 2*j+1])[:, np.newaxis]

        result_blocks[:, j*64:j*64+32] = d1 * low_nibs - m1
        result_blocks[:, j*64+32:j*64+64] = d2 * high_nibs - m2

    result = result_blocks.reshape(-1)[:n_elements]
    return result


def dequantize_q5_k(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize Q5_K (5-bit K-quantization) to FP32 (VECTORIZED).

    Q5_K format (super-block of 256 elements, 176 bytes):
      - d (FP16, 2 bytes): super-block scale
      - dmin (FP16, 2 bytes): super-block min offset
      - scales (12 bytes): packed 6-bit scale/min for 8 sub-blocks
      - qh (32 bytes): high bits
      - qs (128 bytes): low 4-bit quants

    Args:
        data: Raw Q5_K data
        n_elements: Total elements

    Returns:
        FP32 numpy array
    """
    QK_K = 256
    BLOCK_BYTES = 176  # 2+2+12+32+128
    n_blocks = (n_elements + QK_K - 1) // QK_K

    data_arr = np.frombuffer(data, dtype=np.uint8)
    full_blocks = min(n_blocks, len(data) // BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    blocks = data_arr[:full_blocks * BLOCK_BYTES].reshape(full_blocks, BLOCK_BYTES)

    # --- Extract d and dmin (FP16) ---
    d = np.frombuffer(blocks[:, 0:2].copy().tobytes(), dtype=np.float16).astype(np.float32)
    dmin = np.frombuffer(blocks[:, 2:4].copy().tobytes(), dtype=np.float16).astype(np.float32)

    # --- Unpack 6-bit scales and mins from 12 bytes → 8 pairs each ---
    sr = blocks[:, 4:16]  # (n_blocks, 12)

    sc = np.empty((full_blocks, 8), dtype=np.float32)
    m_arr = np.empty((full_blocks, 8), dtype=np.float32)

    # First 4 sub-blocks
    sc[:, 0:4] = (sr[:, 0:4] & 0x3F).astype(np.float32)
    m_arr[:, 0:4] = (sr[:, 4:8] & 0x3F).astype(np.float32)

    # Next 4 sub-blocks
    sc[:, 4:8] = ((sr[:, 8:12] & 0x0F) | ((sr[:, 0:4] >> 6) << 4)).astype(np.float32)
    m_arr[:, 4:8] = ((sr[:, 8:12] >> 4) | ((sr[:, 4:8] >> 6) << 4)).astype(np.float32)

    # --- Extract qh (32 bytes) and qs (128 bytes) ---
    qh = blocks[:, 16:48]   # (n_blocks, 32)
    qs = blocks[:, 48:176]  # (n_blocks, 128)

    # --- Unpack all 256 elements per block ---
    # Process 4 iterations of 64 elements: each uses 32 qs bytes
    # Iteration j: elements [j*64 .. j*64+63]
    #   First 32:  low nibble of qs[j*32+l] + high bit from qh[l] bit (2*j)
    #   Next 32:   high nibble of qs[j*32+l] + high bit from qh[l] bit (2*j+1)
    result_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for j in range(4):
        qs_chunk = qs[:, j*32:(j+1)*32]  # (n_blocks, 32)

        # Low nibbles → first 32 elements
        low_nibs = (qs_chunk & 0x0F).astype(np.uint8)       # (n_blocks, 32)
        # High nibbles → next 32 elements
        high_nibs = ((qs_chunk >> 4) & 0x0F).astype(np.uint8)  # (n_blocks, 32)

        # High bits from qh: bit (2*j) for low half, bit (2*j+1) for high half
        hb_low = ((qh >> (2 * j)) & 1).astype(np.uint8)         # (n_blocks, 32)
        hb_high = ((qh >> (2 * j + 1)) & 1).astype(np.uint8)    # (n_blocks, 32)

        # Combine: 5-bit quant = low_nib + 16*high_bit
        q_low = low_nibs.astype(np.float32) + 16.0 * hb_low.astype(np.float32)
        q_high = high_nibs.astype(np.float32) + 16.0 * hb_high.astype(np.float32)

        # Scale indices: sub-block 2*j and 2*j+1
        d1 = (d * sc[:, 2*j])[:, np.newaxis]       # (n_blocks, 1)
        m1 = (dmin * m_arr[:, 2*j])[:, np.newaxis]
        d2 = (d * sc[:, 2*j+1])[:, np.newaxis]
        m2 = (dmin * m_arr[:, 2*j+1])[:, np.newaxis]

        result_blocks[:, j*64:j*64+32] = d1 * q_low - m1
        result_blocks[:, j*64+32:j*64+64] = d2 * q_high - m2

    result = result_blocks.reshape(-1)[:n_elements]
    return result


@lru_cache(maxsize=1)
def _load_iq3s_grid() -> np.ndarray:
    """
    Load the IQ3_S grid table from the C++ source of truth.

    IQ3_S uses ``iq3s_grid[512]`` from ``IQQuantTables.h``. The C++ decoder
    casts each uint32_t entry to ``uint8_t*`` and reads four little-endian grid
    values, so this loader returns a ``(512, 4)`` FP32 array in that byte order.
    """
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ3_S grid table from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+uint32_t\s+iq3s_grid\s*\[\s*512\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find iq3s_grid[512] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(values) != 512:
        raise RuntimeError(f"Expected 512 IQ3_S grid entries, found {len(values)} in {header_path}")

    return np.array(values, dtype="<u4").view(np.uint8).reshape(512, 4).astype(np.float32)


@lru_cache(maxsize=1)
def _load_iq3xxs_grid() -> np.ndarray:
    """
    Load the IQ3_XXS grid table from the C++ source of truth.

    IQ3_XXS uses ``iq3xxs_grid[256]`` from ``IQQuantTables.h``. Each uint32_t
    stores four little-endian grid values, matching the C++ decoder's
    ``reinterpret_cast<const uint8_t*>`` access pattern.
    """
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ3_XXS grid table from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+uint32_t\s+iq3xxs_grid\s*\[\s*256\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find iq3xxs_grid[256] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(values) != 256:
        raise RuntimeError(f"Expected 256 IQ3_XXS grid entries, found {len(values)} in {header_path}")

    return np.array(values, dtype="<u4").view(np.uint8).reshape(256, 4).astype(np.float32)


@lru_cache(maxsize=1)
def _load_ksigns_iq2xs() -> np.ndarray:
    """Load the packed IQ sign-pattern table used by IQ3_XXS."""
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ sign table from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+uint8_t\s+ksigns_iq2xs\s*\[\s*128\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find ksigns_iq2xs[128] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [int(value, 0) for value in re.findall(r"0x[0-9a-fA-F]+|\d+", body)]
    if len(values) != 128:
        raise RuntimeError(f"Expected 128 IQ sign entries, found {len(values)} in {header_path}")

    return np.array(values, dtype=np.uint8)


@lru_cache(maxsize=1)
def _load_iq2xxs_grid() -> np.ndarray:
    """Load the IQ2_XXS grid table from the C++ source of truth."""
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ2_XXS grid table from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+uint64_t\s+iq2xxs_grid\s*\[\s*256\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find iq2xxs_grid[256] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(values) != 256:
        raise RuntimeError(f"Expected 256 IQ2_XXS grid entries, found {len(values)} in {header_path}")

    return np.array(values, dtype="<u8").view(np.uint8).reshape(256, 8).astype(np.float32)


@lru_cache(maxsize=1)
def _load_iq2xs_grid() -> np.ndarray:
    """Load the IQ2_XS grid table from the C++ source of truth."""
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ2_XS grid table from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+uint64_t\s+iq2xs_grid\s*\[\s*512\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find iq2xs_grid[512] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(values) != 512:
        raise RuntimeError(f"Expected 512 IQ2_XS grid entries, found {len(values)} in {header_path}")

    return np.array(values, dtype="<u8").view(np.uint8).reshape(512, 8).astype(np.float32)


@lru_cache(maxsize=1)
def _load_iq2s_grid() -> np.ndarray:
    """Load the IQ2_S grid table from the C++ source of truth."""
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ2_S grid table from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+uint64_t\s+iq2s_grid\s*\[\s*1024\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find iq2s_grid[1024] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(values) != 1024:
        raise RuntimeError(f"Expected 1024 IQ2_S grid entries, found {len(values)} in {header_path}")

    return np.array(values, dtype="<u8").view(np.uint8).reshape(1024, 8).astype(np.float32)


@lru_cache(maxsize=1)
def _load_iq4nl_values() -> np.ndarray:
    """Load the IQ4_NL/IQ4_XS codebook from the C++ source of truth."""
    header_path = Path(__file__).resolve().parents[3] / "src" / "v2" / "tensors" / "IQQuantTables.h"
    try:
        table_source = header_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Unable to load IQ4_NL values from {header_path}") from exc

    match = re.search(
        r"static\s+constexpr\s+float\s+kvalues_iq4nl\s*\[\s*16\s*\]\s*=\s*\{(?P<body>.*?)\};",
        table_source,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"Unable to find kvalues_iq4nl[16] in {header_path}")

    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group("body"), flags=re.DOTALL)
    values = [float(value.replace("f", "")) for value in re.findall(r"-?\d+(?:\.\d+)?f?", body)]
    if len(values) != 16:
        raise RuntimeError(f"Expected 16 IQ4_NL values, found {len(values)} in {header_path}")

    return np.array(values, dtype=np.float32)


def _copy_rowwise_superblocks(
    decoded_blocks: np.ndarray,
    shape: Tuple[int, ...],
    cols: int,
    rows: int,
    blocks_per_row: int,
    expected_blocks: int,
    full_blocks: int,
    block_size: int,
    n_elements: int,
) -> np.ndarray:
    if full_blocks == expected_blocks and cols % block_size == 0:
        return decoded_blocks.reshape(-1)[:n_elements]

    result = np.zeros(n_elements, dtype=np.float32)
    for row in range(rows):
        for block_in_row in range(blocks_per_row):
            block_idx = row * blocks_per_row + block_in_row
            if block_idx >= full_blocks:
                break

            col_offset = block_in_row * block_size
            valid_count = min(block_size, cols - col_offset)
            if valid_count <= 0:
                continue

            dst_offset = row * cols + col_offset
            result[dst_offset:dst_offset + valid_count] = decoded_blocks[block_idx, :valid_count]

    return result


def _rowwise_block_view(
    data: bytes,
    shape: Tuple[int, ...],
    block_size: int,
    block_bytes: int,
) -> tuple[int, int, int, int, int, int, np.ndarray]:
    n_elements = 1
    for dim in shape:
        n_elements *= dim

    if n_elements == 0:
        return n_elements, 0, 0, 0, 0, 0, np.empty((0, block_bytes), dtype=np.uint8)

    cols = shape[-1] if len(shape) > 0 else n_elements
    if cols == 0:
        return n_elements, cols, 0, 0, 0, 0, np.empty((0, block_bytes), dtype=np.uint8)

    rows = n_elements // cols
    blocks_per_row = (cols + block_size - 1) // block_size
    expected_blocks = rows * blocks_per_row
    full_blocks = min(expected_blocks, len(data) // block_bytes)
    data_array = np.frombuffer(data, dtype=np.uint8, count=full_blocks * block_bytes)
    blocks = data_array.reshape(full_blocks, block_bytes) if full_blocks else np.empty((0, block_bytes), dtype=np.uint8)
    return n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks


def dequantize_q2_k(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize Q2_K row-wise super-blocks to FP32."""
    QK_K = 256
    BLOCK_BYTES = 84
    n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks = _rowwise_block_view(
        data, shape, QK_K, BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    scales = blocks[:, 0:16]
    qs = blocks[:, 16:80]
    d = np.ascontiguousarray(blocks[:, 80:82]).view(np.float16).reshape(full_blocks).astype(np.float32)
    dmin = np.ascontiguousarray(blocks[:, 82:84]).view(np.float16).reshape(full_blocks).astype(np.float32)
    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        half = sub_block // 4
        group = sub_block % 4
        sc = scales[:, half * 8:(half + 1) * 8]
        sc0 = sc[:, group * 2 + 0]
        sc1 = sc[:, group * 2 + 1]

        dl0 = d * (sc0 & 0x0F).astype(np.float32)
        ml0 = dmin * (sc0 >> 4).astype(np.float32)
        dl1 = d * (sc1 & 0x0F).astype(np.float32)
        ml1 = dmin * (sc1 >> 4).astype(np.float32)

        q = qs[:, half * 32:(half + 1) * 32]
        shift = group * 2
        out = sub_block * 32
        decoded_blocks[:, out:out + 16] = dl0[:, np.newaxis] * ((q[:, 0:16] >> shift) & 0x03).astype(np.float32) - ml0[:, np.newaxis]
        decoded_blocks[:, out + 16:out + 32] = dl1[:, np.newaxis] * ((q[:, 16:32] >> shift) & 0x03).astype(np.float32) - ml1[:, np.newaxis]

    return _copy_rowwise_superblocks(
        decoded_blocks, shape, cols, rows, blocks_per_row,
        expected_blocks, full_blocks, QK_K, n_elements)


def dequantize_iq2_xxs(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize IQ2_XXS row-wise super-blocks to FP32 matching IQ2_XXSTensor::decodeBlockScalar."""
    QK_K = 256
    BLOCK_BYTES = 66
    n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks = _rowwise_block_view(
        data, shape, QK_K, BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    qs = blocks[:, 2:66]
    grid = _load_iq2xxs_grid()
    ksigns = _load_ksigns_iq2xs()
    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        chunk = qs[:, sub_block * 8:sub_block * 8 + 8]
        aux0 = chunk[:, 0:4]
        aux1 = np.ascontiguousarray(chunk[:, 4:8]).view("<u4").reshape(full_blocks)
        db = d * (0.5 + (aux1 >> 28).astype(np.float32)) * 0.25
        out = sub_block * 32
        for group in range(4):
            grid_idx = aux0[:, group]
            sign_byte = ksigns[(aux1 >> (7 * group)) & 127]
            sign = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS) != 0, -1.0, 1.0).astype(np.float32)
            decoded_blocks[:, out + group * 8:out + group * 8 + 8] = (
                db[:, np.newaxis] * grid[grid_idx] * sign)

    return _copy_rowwise_superblocks(
        decoded_blocks, shape, cols, rows, blocks_per_row,
        expected_blocks, full_blocks, QK_K, n_elements)


def dequantize_iq2_xs(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize IQ2_XS row-wise super-blocks to FP32 matching IQ2_XSTensor::decodeBlockScalar."""
    QK_K = 256
    BLOCK_BYTES = 74
    n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks = _rowwise_block_view(
        data, shape, QK_K, BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    qs = np.ascontiguousarray(blocks[:, 2:66]).view("<u2").reshape(full_blocks, 32)
    scales = blocks[:, 66:74]
    grid = _load_iq2xs_grid()
    ksigns = _load_ksigns_iq2xs()
    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        scale_byte = scales[:, sub_block]
        db = [
            d * (0.5 + (scale_byte & 0x0F).astype(np.float32)) * 0.25,
            d * (0.5 + (scale_byte >> 4).astype(np.float32)) * 0.25,
        ]
        out = sub_block * 32
        for group in range(4):
            q16 = qs[:, sub_block * 4 + group]
            grid_idx = q16 & 511
            sign_byte = ksigns[q16 >> 9]
            sign = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS) != 0, -1.0, 1.0).astype(np.float32)
            decoded_blocks[:, out + group * 8:out + group * 8 + 8] = (
                db[group // 2][:, np.newaxis] * grid[grid_idx] * sign)

    return _copy_rowwise_superblocks(
        decoded_blocks, shape, cols, rows, blocks_per_row,
        expected_blocks, full_blocks, QK_K, n_elements)


def dequantize_q2_0(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize Q2_0 row-wise blocks to FP32 matching Q2_0Tensor::decodeBlockScalar."""
    BLOCK_SIZE = 64
    BLOCK_BYTES = 18
    n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks = _rowwise_block_view(
        data, shape, BLOCK_SIZE, BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    scales = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    qs = blocks[:, 2:18]
    unpacked = np.empty((full_blocks, 64), dtype=np.int16)
    unpacked[:, 0::4] = (qs & 0x03).astype(np.int16) - 1
    unpacked[:, 1::4] = ((qs >> 2) & 0x03).astype(np.int16) - 1
    unpacked[:, 2::4] = ((qs >> 4) & 0x03).astype(np.int16) - 1
    unpacked[:, 3::4] = ((qs >> 6) & 0x03).astype(np.int16) - 1
    decoded_blocks = unpacked.astype(np.float32) * scales[:, np.newaxis]

    return _copy_rowwise_superblocks(
        decoded_blocks, shape, cols, rows, blocks_per_row,
        expected_blocks, full_blocks, BLOCK_SIZE, n_elements)


def dequantize_iq2_s(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize IQ2_S row-wise super-blocks to FP32."""
    QK_K = 256
    BLOCK_BYTES = 82
    n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks = _rowwise_block_view(
        data, shape, QK_K, BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    qs = blocks[:, 2:66]
    qh = blocks[:, 66:74].astype(np.uint16)
    scales = blocks[:, 74:82]
    grid = _load_iq2s_grid()
    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        qs4 = qs[:, sub_block * 4:sub_block * 4 + 4]
        signs4 = qs[:, 32 + sub_block * 4:32 + sub_block * 4 + 4]
        qh_byte = qh[:, sub_block]
        scale_byte = scales[:, sub_block]
        db = [
            d * (0.5 + (scale_byte & 0x0F).astype(np.float32)) * 0.25,
            d * (0.5 + (scale_byte >> 4).astype(np.float32)) * 0.25,
        ]

        out = sub_block * 32
        for group in range(4):
            grid_idx = qs4[:, group].astype(np.uint16) | ((qh_byte << (8 - 2 * group)) & 0x300)
            sign_byte = signs4[:, group]
            sign = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS) != 0, -1.0, 1.0).astype(np.float32)
            decoded_blocks[:, out + group * 8:out + group * 8 + 8] = (
                db[group // 2][:, np.newaxis] * grid[grid_idx] * sign)

    return _copy_rowwise_superblocks(
        decoded_blocks, shape, cols, rows, blocks_per_row,
        expected_blocks, full_blocks, QK_K, n_elements)


def dequantize_iq4_xs(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize IQ4_XS row-wise super-blocks to FP32."""
    QK_K = 256
    BLOCK_BYTES = 136
    n_elements, cols, rows, blocks_per_row, expected_blocks, full_blocks, blocks = _rowwise_block_view(
        data, shape, QK_K, BLOCK_BYTES)
    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    scales_h = np.ascontiguousarray(blocks[:, 2:4]).view("<u2").reshape(full_blocks).astype(np.uint16)
    scales_l = blocks[:, 4:8]
    qs = blocks[:, 8:136]
    values = _load_iq4nl_values()
    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        low = (scales_l[:, sub_block // 2] >> (4 * (sub_block % 2))) & 0x0F
        high = (scales_h >> (2 * sub_block)) & 0x03
        ls = low.astype(np.int16) | (high.astype(np.int16) << 4)
        dl = d * (ls.astype(np.float32) - 32.0)

        qbytes = qs[:, sub_block * 16:sub_block * 16 + 16]
        out = sub_block * 32
        decoded_blocks[:, out:out + 16] = dl[:, np.newaxis] * values[qbytes & 0x0F]
        decoded_blocks[:, out + 16:out + 32] = dl[:, np.newaxis] * values[qbytes >> 4]

    return _copy_rowwise_superblocks(
        decoded_blocks, shape, cols, rows, blocks_per_row,
        expected_blocks, full_blocks, QK_K, n_elements)


def dequantize_iq3_s(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """
    Dequantize IQ3_S (3-bit small IQ) to FP32.

    IQ3_S format matches ``IQ3_SBlock`` in ``BlockStructures.h``:
      - d (FP16, 2 bytes): super-block scale
      - qs[64]: 8-bit portions of 9-bit grid indices
      - qh[8]: high bits for grid indices, one byte per 32-element sub-block
      - signs[32]: direct sign bits, four bytes per sub-block
      - scales[4]: two 4-bit scale nibbles per byte, eight sub-blocks total

    Each 110-byte super-block produces 256 values. The final dimension is
    treated as the row stride so tensors with row padding decode correctly.
    """
    QK_K = 256
    BLOCK_BYTES = 110

    n_elements = 1
    for dim in shape:
        n_elements *= dim

    if n_elements == 0:
        return np.zeros(0, dtype=np.float32)

    cols = shape[-1] if len(shape) > 0 else n_elements
    if cols == 0:
        return np.zeros(n_elements, dtype=np.float32)
    rows = n_elements // cols
    blocks_per_row = (cols + QK_K - 1) // QK_K
    expected_blocks = rows * blocks_per_row
    full_blocks = min(expected_blocks, len(data) // BLOCK_BYTES)

    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    data_array = np.frombuffer(data, dtype=np.uint8, count=full_blocks * BLOCK_BYTES)
    blocks = data_array.reshape(full_blocks, BLOCK_BYTES)

    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    qs = blocks[:, 2:66]
    qh = blocks[:, 66:74].astype(np.uint16)
    signs = blocks[:, 74:106]
    scales = blocks[:, 106:110]
    grid = _load_iq3s_grid()

    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        scale_byte = scales[:, sub_block // 2]
        if sub_block & 1:
            scale_nibble = scale_byte >> 4
        else:
            scale_nibble = scale_byte & 0x0F
        block_scale = d * (1.0 + 2.0 * scale_nibble.astype(np.float32))

        qh_byte = qh[:, sub_block]
        qs_offset = sub_block * 8
        signs_offset = sub_block * 4
        out_offset = sub_block * 32

        for group in range(4):
            grid_idx1 = qs[:, qs_offset + 2 * group].astype(np.uint16) | ((qh_byte << (8 - 2 * group)) & 0x100)
            grid_idx2 = qs[:, qs_offset + 2 * group + 1].astype(np.uint16) | ((qh_byte << (7 - 2 * group)) & 0x100)

            sign_byte = signs[:, signs_offset + group]
            sign1 = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS[:4]) != 0, -1.0, 1.0).astype(np.float32)
            sign2 = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS[4:]) != 0, -1.0, 1.0).astype(np.float32)

            dst = out_offset + group * 8
            decoded_blocks[:, dst:dst + 4] = block_scale[:, np.newaxis] * grid[grid_idx1] * sign1
            decoded_blocks[:, dst + 4:dst + 8] = block_scale[:, np.newaxis] * grid[grid_idx2] * sign2

    if full_blocks == expected_blocks and cols % QK_K == 0:
        return decoded_blocks.reshape(-1)[:n_elements]

    result = np.zeros(n_elements, dtype=np.float32)
    for row in range(rows):
        for block_in_row in range(blocks_per_row):
            block_idx = row * blocks_per_row + block_in_row
            if block_idx >= full_blocks:
                break

            col_offset = block_in_row * QK_K
            valid_count = min(QK_K, cols - col_offset)
            if valid_count <= 0:
                continue

            dst_offset = row * cols + col_offset
            result[dst_offset:dst_offset + valid_count] = decoded_blocks[block_idx, :valid_count]

    return result


def dequantize_iq3_xxs(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """
    Dequantize IQ3_XXS (3-bit extra-extra-small IQ) to FP32.

    IQ3_XXS format matches ``IQ3_XXSBlock`` in ``BlockStructures.h``:
      - d (FP16, 2 bytes): super-block scale
      - qs[0:64]: eight 8-bit grid indices per 32-element sub-block
      - qs[64:96]: eight little-endian aux words containing sign codes and scale nibbles

    Each 98-byte super-block produces 256 values. The final dimension is
    treated as the row stride so tensors with row padding decode correctly.
    """
    QK_K = 256
    BLOCK_BYTES = 98

    n_elements = 1
    for dim in shape:
        n_elements *= dim

    if n_elements == 0:
        return np.zeros(0, dtype=np.float32)

    cols = shape[-1] if len(shape) > 0 else n_elements
    if cols == 0:
        return np.zeros(n_elements, dtype=np.float32)
    rows = n_elements // cols
    blocks_per_row = (cols + QK_K - 1) // QK_K
    expected_blocks = rows * blocks_per_row
    full_blocks = min(expected_blocks, len(data) // BLOCK_BYTES)

    if full_blocks == 0:
        return np.zeros(n_elements, dtype=np.float32)

    data_array = np.frombuffer(data, dtype=np.uint8, count=full_blocks * BLOCK_BYTES)
    blocks = data_array.reshape(full_blocks, BLOCK_BYTES)

    d = np.ascontiguousarray(blocks[:, 0:2]).view(np.float16).reshape(full_blocks).astype(np.float32)
    qs = blocks[:, 2:66]
    aux = blocks[:, 66:98]
    grid = _load_iq3xxs_grid()
    signs_table = _load_ksigns_iq2xs()

    decoded_blocks = np.empty((full_blocks, QK_K), dtype=np.float32)

    for sub_block in range(8):
        aux32 = np.ascontiguousarray(aux[:, 4 * sub_block:4 * sub_block + 4]).view("<u4").reshape(full_blocks)
        block_scale = d * (0.5 + (aux32 >> 28).astype(np.float32)) * 0.5

        qs_offset = sub_block * 8
        out_offset = sub_block * 32
        for group in range(4):
            grid_idx1 = qs[:, qs_offset + 2 * group]
            grid_idx2 = qs[:, qs_offset + 2 * group + 1]
            sign_code = ((aux32 >> (7 * group)) & 0x7F).astype(np.uint8)
            sign_byte = signs_table[sign_code]

            sign1 = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS[:4]) != 0, -1.0, 1.0).astype(np.float32)
            sign2 = np.where((sign_byte[:, np.newaxis] & _IQ_SIGN_MASKS[4:]) != 0, -1.0, 1.0).astype(np.float32)

            dst = out_offset + group * 8
            decoded_blocks[:, dst:dst + 4] = block_scale[:, np.newaxis] * grid[grid_idx1] * sign1
            decoded_blocks[:, dst + 4:dst + 8] = block_scale[:, np.newaxis] * grid[grid_idx2] * sign2

    if full_blocks == expected_blocks and cols % QK_K == 0:
        return decoded_blocks.reshape(-1)[:n_elements]

    result = np.zeros(n_elements, dtype=np.float32)
    for row in range(rows):
        for block_in_row in range(blocks_per_row):
            block_idx = row * blocks_per_row + block_in_row
            if block_idx >= full_blocks:
                break

            col_offset = block_in_row * QK_K
            valid_count = min(QK_K, cols - col_offset)
            if valid_count <= 0:
                continue

            dst_offset = row * cols + col_offset
            result[dst_offset:dst_offset + valid_count] = decoded_blocks[block_idx, :valid_count]

    return result


def dequantize_f16(data: bytes, n_elements: int) -> np.ndarray:
    """
    Convert FP16 (half precision) to FP32.
    
    Args:
        data: Raw FP16 data (2 bytes per element)
        n_elements: Total number of elements
        
    Returns:
        NumPy array of FP32 values
    """
    # NumPy has built-in FP16 support
    fp16_array = np.frombuffer(data, dtype=np.float16, count=n_elements)
    return fp16_array.astype(np.float32)


def dequantize_f32(data: bytes, n_elements: int) -> np.ndarray:
    """
    Read FP32 data directly (no dequantization needed).
    
    Args:
        data: Raw FP32 data (4 bytes per element)
        n_elements: Total number of elements
        
    Returns:
        NumPy array of FP32 values
    """
    return np.frombuffer(data, dtype=np.float32, count=n_elements)


def dequantize_iq4_nl(data: bytes, n_elements: int) -> np.ndarray:
    """Decode native 32-element IQ4_NL blocks, preserving GGML half-block order.

    Each block contains an FP16 scale followed by sixteen bytes whose low
    nibbles describe elements 0..15 and high nibbles describe 16..31. The
    canonical project codebook is shared with IQ4_XS, never approximated.
    """
    if n_elements % 32 or len(data) != n_elements // 32 * 18:
        raise ValueError("IQ4_NL requires complete, exact 32-element blocks")
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 18)
    scale = np.frombuffer(blocks[:, :2].copy().tobytes(), dtype='<f2').astype(np.float32)
    codes = np.concatenate((blocks[:, 2:] & 15, blocks[:, 2:] >> 4), axis=1)
    return (scale[:, None] * _load_iq4nl_values()[codes]).reshape(-1)


def dequantize_mxfp4(data: bytes, n_elements: int) -> np.ndarray:
    """Decode OCP MXFP4 blocks (GGUF type 39): 1-byte E8M0 exponent + 16 nibble bytes.

    Matches src/v2/tensors/MXFP4Format.h and GGML block_mxfp4 exactly:
    low nibbles populate elements [0..15], high nibbles populate [16..31],
    values are kvalues_mxfp4[code] * 2^(e - 128).
    """
    if n_elements % 32 or len(data) != n_elements // 32 * 17:
        raise ValueError("MXFP4 requires complete, exact 32-element blocks")
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 17)
    e = blocks[:, 0].astype(np.uint32)
    scale_bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23))
    scale = scale_bits.view(np.float32)
    qs = blocks[:, 1:]
    codes = np.concatenate((qs & 0x0F, qs >> 4), axis=1)
    lut = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
    return (scale[:, None] * lut[codes]).reshape(-1)


def dequantize_q5_1(data: bytes, n_elements: int) -> np.ndarray:
    """Decode affine Q5_1 blocks using GGML's low-half/high-half nibble order."""
    if n_elements % 32 or len(data) != n_elements // 32 * 24:
        raise ValueError("Q5_1 requires complete, exact 32-element blocks")
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 24)
    dm = np.frombuffer(blocks[:, :4].copy().tobytes(), dtype='<f2').astype(np.float32).reshape(-1, 2)
    high = np.unpackbits(blocks[:, 4:8], axis=1, bitorder='little')
    low = np.concatenate((blocks[:, 8:] & 15, blocks[:, 8:] >> 4), axis=1)
    codes = low | (high << 4)
    return (dm[:, :1] * codes.astype(np.float32) + dm[:, 1:]).reshape(-1)


# ggml kvalues_mxfp4: E2M1 code values doubled (the block scale is halved to match).
_MXFP4_KVALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def dequantize_mxfp4(data: bytes, n_elements: int) -> np.ndarray:
    """
    Dequantize MXFP4 (OCP microscaling FP4) to FP32.

    Block layout (ggml ``block_mxfp4``, 32 elements, 17 bytes):
    - 1 byte E8M0 biased exponent ``e``; scale = 2^(e - 127)
    - 16 bytes of 4-bit E2M1 codes: byte j holds element j in the low nibble
      and element j + 16 in the high nibble.

    ggml stores doubled code values and multiplies by 2^(e - 128), which is
    the same real value as the OCP definition E2M1(code) * 2^(e - 127).
    """
    BLOCK_BYTES = 17
    raw = np.frombuffer(data, dtype=np.uint8)
    n_blocks = n_elements // 32
    blocks = raw[:n_blocks * BLOCK_BYTES].reshape(n_blocks, BLOCK_BYTES)
    scale = np.ldexp(np.float32(1.0), blocks[:, 0].astype(np.int32) - 128).astype(np.float32)
    qs = blocks[:, 1:]
    lo = _MXFP4_KVALUES[qs & 0x0F]
    hi = _MXFP4_KVALUES[qs >> 4]
    vals = np.concatenate([lo, hi], axis=1) * scale[:, None]
    return vals.reshape(-1).astype(np.float32)


def dequantize_q3_k(data: bytes, n_elements: int) -> np.ndarray:
    """Dequantize Q3_K (3-bit K-quant) to FP32 (VECTORIZED).

    Block layout (block_q3_K, 256 elements per super-block, 110 bytes):
      - hmask[32] (offset 0): high bit (bit 2) of each 3-bit quant
      - qs[64]    (offset 32): lower 2 bits of each 3-bit quant
      - scales[12](offset 96): 16 signed 6-bit scales (offset by -32)
      - d (FP16)  (offset 108): super-block scale
    """
    BLOCK_BYTES = 110
    if n_elements % 256 != 0:
        raise ValueError(f"Q3_K requires complete 256-element super-blocks, got {n_elements}")
    n_blocks = n_elements // 256
    if len(data) < n_blocks * BLOCK_BYTES:
        raise ValueError(f"Q3_K buffer truncated: need {n_blocks * BLOCK_BYTES} bytes, got {len(data)}")
    raw = np.frombuffer(data[:n_blocks * BLOCK_BYTES], dtype=np.uint8).reshape(n_blocks, BLOCK_BYTES)
    hmask = raw[:, 0:32]
    qs = raw[:, 32:96]
    sc_bytes = raw[:, 96:108]
    d_all = np.ascontiguousarray(raw[:, 108:110]).view('<f2').reshape(n_blocks).astype(np.float32)

    # Unpack 16 6-bit scales matching ggml dequantize_row_q3_K / Q3_KTensor::decodeBlockScalar.
    aux = np.ascontiguousarray(sc_bytes).view('<u4').reshape(n_blocks, 3)
    a0, a1, tmp = aux[:, 0], aux[:, 1], aux[:, 2]
    kmask1 = np.uint32(0x03030303)
    kmask2 = np.uint32(0x0F0F0F0F)
    u0 = (a0 & kmask2) | (((tmp >> np.uint32(0)) & kmask1) << np.uint32(4))
    u1 = (a1 & kmask2) | (((tmp >> np.uint32(2)) & kmask1) << np.uint32(4))
    u2 = ((a0 >> np.uint32(4)) & kmask2) | (((tmp >> np.uint32(4)) & kmask1) << np.uint32(4))
    u3 = ((a1 >> np.uint32(4)) & kmask2) | (((tmp >> np.uint32(6)) & kmask1) << np.uint32(4))
    scales_u32 = np.stack([u0, u1, u2, u3], axis=1)
    scales_i8 = scales_u32.view(np.int8).reshape(n_blocks, 16).astype(np.float32) - np.float32(32.0)

    out = np.empty((n_blocks, 256), dtype=np.float32)
    is_idx = 0
    m = 1
    y_off = 0
    for chunk in range(2):
        q = qs[:, chunk * 32:(chunk + 1) * 32]
        shift = 0
        for _ in range(4):
            mask = np.uint8(m)
            dl0 = (d_all * scales_i8[:, is_idx])[:, None]
            is_idx += 1
            lo0 = ((q[:, 0:16] >> shift) & np.uint8(3)).astype(np.int16)
            hi0 = np.where((hmask[:, 0:16] & mask) != 0, np.int16(0), np.int16(4))
            out[:, y_off:y_off + 16] = dl0 * (lo0 - hi0).astype(np.float32)
            y_off += 16

            dl1 = (d_all * scales_i8[:, is_idx])[:, None]
            is_idx += 1
            lo1 = ((q[:, 16:32] >> shift) & np.uint8(3)).astype(np.int16)
            hi1 = np.where((hmask[:, 16:32] & mask) != 0, np.int16(0), np.int16(4))
            out[:, y_off:y_off + 16] = dl1 * (lo1 - hi1).astype(np.float32)
            y_off += 16

            shift += 2
            m <<= 1
    return out.reshape(-1)


def dequantize(data: bytes, tensor_type: GGUFTensorType, shape: Tuple[int, ...]) -> np.ndarray:
    """
    Dequantize tensor data based on its type.
    
    Main entry point for dequantization. Routes to appropriate
    dequantization function based on tensor type.
    
    Args:
        data: Raw quantized tensor data
        tensor_type: GGUF tensor type (Q4_0, Q8_0, Q6_K, F16, F32)
        shape: Tensor shape (used to calculate n_elements)
        
    Returns:
        NumPy array of FP32 values with the given shape
        
    Raises:
        ValueError: If tensor type is not supported
    """
    # Calculate total number of elements
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    
    # Route to appropriate dequantization function
    if tensor_type == GGUFTensorType.F32:
        result = dequantize_f32(data, n_elements)
    elif tensor_type == GGUFTensorType.F16:
        result = dequantize_f16(data, n_elements)
    elif tensor_type == GGUFTensorType.BF16:
        result = dequantize_bf16(data, n_elements)
    elif tensor_type == GGUFTensorType.Q4_0:
        result = dequantize_q4_0(data, n_elements)
    elif tensor_type == GGUFTensorType.Q4_1:
        result = dequantize_q4_1(data, n_elements)
    elif tensor_type == GGUFTensorType.Q5_0:
        result = dequantize_q5_0(data, n_elements)
    elif tensor_type == GGUFTensorType.Q5_1:
        result = dequantize_q5_1(data, n_elements)
    elif tensor_type == GGUFTensorType.IQ4_NL:
        result = dequantize_iq4_nl(data, n_elements)
    elif tensor_type == GGUFTensorType.Q8_0:
        result = dequantize_q8_0(data, n_elements)
    elif tensor_type == GGUFTensorType.Q6_K:
        result = dequantize_q6_k(data, n_elements)
    elif tensor_type == GGUFTensorType.Q2_K:
        result = dequantize_q2_k(data, shape)
    elif tensor_type == GGUFTensorType.Q3_K:
        result = dequantize_q3_k(data, n_elements)
    elif tensor_type == GGUFTensorType.Q5_K:
        result = dequantize_q5_k(data, n_elements)
    elif tensor_type == GGUFTensorType.Q4_K:
        result = dequantize_q4_k(data, n_elements)
    elif tensor_type == GGUFTensorType.IQ2_XXS:
        result = dequantize_iq2_xxs(data, shape)
    elif tensor_type == GGUFTensorType.IQ2_XS:
        result = dequantize_iq2_xs(data, shape)
    elif tensor_type == GGUFTensorType.IQ2_S:
        result = dequantize_iq2_s(data, shape)
    elif tensor_type == GGUFTensorType.Q2_0:
        result = dequantize_q2_0(data, shape)
    elif tensor_type == GGUFTensorType.IQ3_S:
        result = dequantize_iq3_s(data, shape)
    elif tensor_type == GGUFTensorType.IQ3_XXS:
        result = dequantize_iq3_xxs(data, shape)
    elif tensor_type == GGUFTensorType.IQ4_XS:
        result = dequantize_iq4_xs(data, shape)
    elif tensor_type == GGUFTensorType.MXFP4:
        result = dequantize_mxfp4(data, n_elements)
    elif tensor_type == GGUFTensorType.I32:
        result = np.frombuffer(data[:n_elements * 4], dtype='<i4').astype(np.float32)
    else:
        raise ValueError(f"Unsupported tensor type for dequantization: {tensor_type.name}")
    
    # Reshape to match tensor shape
    return result.reshape(shape)



def get_quantization_info(tensor_type: GGUFTensorType) -> dict:
    """
    Get information about a quantization format.
    
    Args:
        tensor_type: GGUF tensor type
        
    Returns:
        Dictionary with:
        - block_size: Number of elements per quantization block
        - block_bytes: Bytes per quantization block
        - bits_per_weight: Effective bits per weight
        - name: Human-readable name
    """
    info_map = {
        GGUFTensorType.Q5_K: {
            'block_size': 256, 'block_bytes': 176,
            'bits_per_weight': 5.5, 'name': 'Q5_K (5-bit K-quantization)',
        },
        GGUFTensorType.Q4_K: {
            'block_size': 256, 'block_bytes': 144,
            'bits_per_weight': 4.5, 'name': 'Q4_K (4-bit K-quantization)',
        },
        GGUFTensorType.IQ4_NL: {
            'block_size': 32, 'block_bytes': 18,
            'bits_per_weight': 4.5, 'name': 'IQ4_NL (nonlinear 4-bit)',
        },
        GGUFTensorType.Q5_1: {
            'block_size': 32, 'block_bytes': 24,
            'bits_per_weight': 6, 'name': 'Q5_1 (affine 5-bit)',
        },
        GGUFTensorType.F32: {
            'block_size': 1,
            'block_bytes': 4,
            'bits_per_weight': 32,
            'name': 'FP32 (unquantized)',
        },
        GGUFTensorType.F16: {
            'block_size': 1,
            'block_bytes': 2,
            'bits_per_weight': 16,
            'name': 'FP16 (half precision)',
        },
        GGUFTensorType.BF16: {
            'block_size': 1,
            'block_bytes': 2,
            'bits_per_weight': 16,
            'name': 'BF16 (bfloat16)',
        },
        GGUFTensorType.Q4_0: {
            'block_size': 32,
            'block_bytes': 18,
            'bits_per_weight': 4.5,  # (18*8)/32
            'name': 'Q4_0 (4-bit symmetric)',
        },
        GGUFTensorType.Q4_1: {
            'block_size': 32,
            'block_bytes': 20,
            'bits_per_weight': 5.0,  # (20*8)/32
            'name': 'Q4_1 (4-bit affine)',
        },
        GGUFTensorType.Q5_0: {
            'block_size': 32,
            'block_bytes': 22,
            'bits_per_weight': 5.5,  # (22*8)/32
            'name': 'Q5_0 (5-bit symmetric)',
        },
        GGUFTensorType.Q3_K: {
            'block_size': 256,
            'block_bytes': 110,
            'bits_per_weight': 3.4375,  # (110*8)/256
            'name': 'Q3_K (3-bit K-quantization)',
        },
        GGUFTensorType.Q8_0: {
            'block_size': 32,
            'block_bytes': 34,
            'bits_per_weight': 8.5,  # (34*8)/32
            'name': 'Q8_0 (8-bit symmetric)',
        },
        GGUFTensorType.Q6_K: {
            'block_size': 256,
            'block_bytes': 210,
            'bits_per_weight': 6.5625,  # (210*8)/256
            'name': 'Q6_K (6-bit K-quantization)',
        },
        GGUFTensorType.Q2_K: {
            'block_size': 256,
            'block_bytes': 84,
            'bits_per_weight': 2.625,  # (84*8)/256
            'name': 'Q2_K (2-bit K-quantization)',
        },
        GGUFTensorType.IQ2_XXS: {
            'block_size': 256,
            'block_bytes': 66,
            'bits_per_weight': 2.0625,  # (66*8)/256
            'name': 'IQ2_XXS (2-bit extra-extra-small importance quantization)',
        },
        GGUFTensorType.IQ2_XS: {
            'block_size': 256,
            'block_bytes': 74,
            'bits_per_weight': 2.3125,  # (74*8)/256
            'name': 'IQ2_XS (2-bit extra-small importance quantization)',
        },
        GGUFTensorType.IQ2_S: {
            'block_size': 256,
            'block_bytes': 82,
            'bits_per_weight': 2.5625,  # (82*8)/256
            'name': 'IQ2_S (2-bit small importance quantization)',
        },
        GGUFTensorType.Q2_0: {
            'block_size': 64,
            'block_bytes': 18,
            'bits_per_weight': 2.25,  # (18*8)/64
            'name': 'Q2_0 (2-bit ternary-offset symmetric)',
        },
        GGUFTensorType.IQ3_S: {
            'block_size': 256,
            'block_bytes': 110,
            'bits_per_weight': 3.4375,  # (110*8)/256
            'name': 'IQ3_S (3-bit small importance quantization)',
        },
        GGUFTensorType.IQ3_XXS: {
            'block_size': 256,
            'block_bytes': 98,
            'bits_per_weight': 3.0625,  # (98*8)/256
            'name': 'IQ3_XXS (3-bit extra-extra-small importance quantization)',
        },
        GGUFTensorType.IQ4_XS: {
            'block_size': 256,
            'block_bytes': 136,
            'bits_per_weight': 4.25,  # (136*8)/256
            'name': 'IQ4_XS (4-bit extra-small importance quantization)',
        },
        GGUFTensorType.MXFP4: {
            'block_size': 32,
            'block_bytes': 17,
            'bits_per_weight': 4.25,  # (17*8)/32
            'name': 'MXFP4 (OCP E8M0 + E2M1 4-bit)',
        },
    }
    
    return info_map.get(tensor_type, {
        'block_size': 0,
        'block_bytes': 0,
        'bits_per_weight': 0,
        'name': f'Unknown ({tensor_type.name})',
    })
