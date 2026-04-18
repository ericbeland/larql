//! Q1_0 (PrismML 1-bit) dequantization.
//!
//! True sign-only quantization: each weight is {-d, +d} where d is a
//! per-block f16 scale. 32 values per block, 1 bit each, packed into
//! 4 bytes + 2 bytes scale = 6 bytes per block.
//!
//! Block layout:
//!   [0..1]  f16 scale (d)
//!   [2..5]  32 bits packed into 4 bytes (bit=1 → +d, bit=0 → -d)
//!
//! Also supports Q1_0_g128: same format but 128 values per block
//! (16 bytes of bits + 2 bytes scale = 18 bytes per block).

use crate::ModelError;

const QK1_0: usize = 32;
const BLOCK_SIZE_Q1_0: usize = 2 + QK1_0 / 8;  // 6 bytes

const QK1_0_G128: usize = 128;
const BLOCK_SIZE_Q1_0_G128: usize = 2 + QK1_0_G128 / 8;  // 18 bytes

/// GGML type IDs (must match PrismML's llama.cpp fork)
pub const TYPE_Q1_0: u32 = 42;
pub const TYPE_Q1_0_G128: u32 = 41;

fn decode_f16_scalar(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    super::half::f16_to_f32(bits)
}

/// Dequantize Q1_0 data to f32.
pub fn dequantize_q1_0(data: &[u8], n_elements: usize) -> Result<Vec<f32>, ModelError> {
    let n_blocks = n_elements / QK1_0;
    let expected_bytes = n_blocks * BLOCK_SIZE_Q1_0;
    if data.len() < expected_bytes {
        return Err(ModelError::Parse(format!(
            "Q1_0: expected {} bytes for {} elements, got {}",
            expected_bytes, n_elements, data.len()
        )));
    }

    let mut out = Vec::with_capacity(n_elements);

    for i in 0..n_blocks {
        let block = &data[i * BLOCK_SIZE_Q1_0..];
        let d = decode_f16_scalar(&block[0..2]);
        let neg_d = -d;

        for j in 0..QK1_0 {
            let byte_idx = 2 + j / 8;
            let bit_off = j % 8;
            let bit = (block[byte_idx] >> bit_off) & 1;
            out.push(if bit == 1 { d } else { neg_d });
        }
    }

    Ok(out)
}

/// Dequantize Q1_0_g128 data to f32.
pub fn dequantize_q1_0_g128(data: &[u8], n_elements: usize) -> Result<Vec<f32>, ModelError> {
    let n_blocks = n_elements / QK1_0_G128;
    let expected_bytes = n_blocks * BLOCK_SIZE_Q1_0_G128;
    if data.len() < expected_bytes {
        return Err(ModelError::Parse(format!(
            "Q1_0_g128: expected {} bytes for {} elements, got {}",
            expected_bytes, n_elements, data.len()
        )));
    }

    let mut out = Vec::with_capacity(n_elements);

    for i in 0..n_blocks {
        let block = &data[i * BLOCK_SIZE_Q1_0_G128..];
        let d = decode_f16_scalar(&block[0..2]);
        let neg_d = -d;

        for j in 0..QK1_0_G128 {
            let byte_idx = 2 + j / 8;
            let bit_off = j % 8;
            let bit = (block[byte_idx] >> bit_off) & 1;
            out.push(if bit == 1 { d } else { neg_d });
        }
    }

    Ok(out)
}

/// Data size for Q1_0 tensors.
pub fn tensor_data_size(tensor_type: u32, n_elements: usize) -> Result<usize, ModelError> {
    match tensor_type {
        TYPE_Q1_0 => Ok(n_elements / QK1_0 * BLOCK_SIZE_Q1_0),
        TYPE_Q1_0_G128 => Ok(n_elements / QK1_0_G128 * BLOCK_SIZE_Q1_0_G128),
        _ => Err(ModelError::UnsupportedDtype(format!("not a Q1_0 type: {tensor_type}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q1_0_all_positive() {
        // Scale = 1.0 (f16), all bits = 1
        let mut block = vec![0u8; BLOCK_SIZE_Q1_0];
        block[0..2].copy_from_slice(&super::super::half::f32_to_f16(1.0).to_le_bytes());
        block[2] = 0xFF; block[3] = 0xFF; block[4] = 0xFF; block[5] = 0xFF;
        let result = dequantize_q1_0(&block, 32).unwrap();
        assert_eq!(result.len(), 32);
        assert!(result.iter().all(|&v| (v - 1.0).abs() < 1e-3));
    }

    #[test]
    fn q1_0_all_negative() {
        // Scale = 2.0, all bits = 0
        let mut block = vec![0u8; BLOCK_SIZE_Q1_0];
        block[0..2].copy_from_slice(&super::super::half::f32_to_f16(2.0).to_le_bytes());
        // bits already 0
        let result = dequantize_q1_0(&block, 32).unwrap();
        assert!(result.iter().all(|&v| (v + 2.0).abs() < 1e-3));
    }

    #[test]
    fn q1_0_mixed() {
        // Scale = 1.0, first bit = 1, rest = 0
        let mut block = vec![0u8; BLOCK_SIZE_Q1_0];
        block[0..2].copy_from_slice(&super::super::half::f32_to_f16(1.0).to_le_bytes());
        block[2] = 0x01; // bit 0 = 1, bits 1-7 = 0
        let result = dequantize_q1_0(&block, 32).unwrap();
        assert!((result[0] - 1.0).abs() < 1e-3);  // bit=1 → +d
        assert!((result[1] + 1.0).abs() < 1e-3);  // bit=0 → -d
    }
}
