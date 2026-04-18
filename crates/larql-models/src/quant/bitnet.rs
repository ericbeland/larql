//! BitNet 1.58-bit ternary dequantization.
//!
//! BitNet packs 4 ternary values (-1, 0, +1) per byte:
//!   bits [1:0] → value 0,  bits [3:2] → value 1,
//!   bits [5:4] → value 2,  bits [7:6] → value 3
//!
//! Raw 2-bit values are in {0, 1, 2} and map to {-1, 0, +1} via subtract 1.
//!
//! Packed shape: [out_features / 4, in_features] (uint8)
//! Unpacked shape: [out_features, in_features] (f32)
//!
//! Each layer also has a `weight_scale` scalar (bf16/f32) that multiplies
//! the unpacked ternary values.

/// Dequantize a BitNet ternary-packed tensor to f32.
///
/// `packed`: raw uint8 bytes, row-major [rows_packed, cols]
/// `rows_packed`: number of packed rows (= out_features / 4)
/// `cols`: number of columns (= in_features)
/// `scale`: weight_scale scalar for this layer
///
/// Returns: f32 values in row-major order [out_features, cols]
///   where out_features = rows_packed * 4
pub fn dequantize(packed: &[u8], rows_packed: usize, cols: usize, scale: f32) -> Vec<f32> {
    let out_features = rows_packed * 4;
    let n_elements = out_features * cols;
    let mut result = vec![0.0f32; n_elements];

    // Each byte at position [r, c] in the packed tensor contains 4 ternary
    // values for rows [r, r + rows_packed, r + 2*rows_packed, r + 3*rows_packed]
    // at column c.
    for r in 0..rows_packed {
        for c in 0..cols {
            let byte = packed[r * cols + c];
            for i in 0..4u8 {
                let shift = 2 * i;
                let raw = ((byte >> shift) & 0x03) as i8 - 1; // {0,1,2} → {-1,0,+1}
                let out_row = i as usize * rows_packed + r;
                result[out_row * cols + c] = raw as f32 * scale;
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_single_byte() {
        // Byte 0b_10_01_00_01 = 0x49
        //   bits[1:0] = 01 → raw 1 → ternary  0
        //   bits[3:2] = 00 → raw 0 → ternary -1
        //   bits[5:4] = 01 → raw 1 → ternary  0
        //   bits[7:6] = 10 → raw 2 → ternary +1
        let packed = vec![0x49u8]; // 1 packed row, 1 col
        let result = dequantize(&packed, 1, 1, 1.0);
        assert_eq!(result.len(), 4);
        assert_eq!(result[0], 0.0);  // row 0
        assert_eq!(result[1], -1.0); // row 1
        assert_eq!(result[2], 0.0);  // row 2
        assert_eq!(result[3], 1.0);  // row 3
    }

    #[test]
    fn unpack_with_scale() {
        // All +1 values: byte = 0b_10_10_10_10 = 0xAA
        let packed = vec![0xAAu8];
        let result = dequantize(&packed, 1, 1, 0.5);
        assert_eq!(result, vec![0.5, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn unpack_all_zeros() {
        // All 0 values: byte = 0b_01_01_01_01 = 0x55
        let packed = vec![0x55u8];
        let result = dequantize(&packed, 1, 1, 2.0);
        assert_eq!(result, vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn unpack_all_negative() {
        // All -1 values: byte = 0b_00_00_00_00 = 0x00
        let packed = vec![0x00u8];
        let result = dequantize(&packed, 1, 1, 1.0);
        assert_eq!(result, vec![-1.0, -1.0, -1.0, -1.0]);
    }

    #[test]
    fn unpack_2x2() {
        // 2 packed rows, 2 cols → 8 rows, 2 cols
        let packed = vec![
            0x55, 0x55, // row 0: all zeros
            0xAA, 0xAA, // row 1: all +1
        ];
        let result = dequantize(&packed, 2, 2, 1.0);
        assert_eq!(result.len(), 16); // 8 rows × 2 cols
        // Row 0 (from packed row 0, value 0): 0, 0
        assert_eq!(result[0], 0.0);
        assert_eq!(result[1], 0.0);
        // Row 2 (from packed row 0, value 1): 0, 0
        assert_eq!(result[4], 0.0);
        // Row 1 (from packed row 1, value 0): +1, +1
        assert_eq!(result[2], 1.0);
        assert_eq!(result[3], 1.0);
    }
}
