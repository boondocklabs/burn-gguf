use burn_gguf::quantized_format::gguf::{Q1_0, quantize_bf16_rows};
use half::{bf16, f16};

#[test]
fn signed_blocks_and_row_boundaries() {
    let input: Vec<_> = (0..256)
        .flat_map(|i| {
            let v = if i >= 128 {
                -0.0
            } else if i % 2 == 0 {
                1.0
            } else {
                -3.0
            };
            bf16::from_f32(v).to_le_bytes()
        })
        .collect();
    let packed = quantize_bf16_rows::<Q1_0>(&input, 128).unwrap();
    assert_eq!(&packed[..2], &f16::from_f32(2.0).to_le_bytes());
    assert_eq!(&packed[2..18], &[0x55; 16]);
    assert_eq!(&packed[18..20], &[0; 2]);
    assert_eq!(&packed[20..], &[255; 16]);
    assert!(quantize_bf16_rows::<Q1_0>(&input, 64).is_err());
    assert!(quantize_bf16_rows::<Q1_0>(&input[1..], 128).is_err());
    assert!(quantize_bf16_rows::<Q1_0>(&bf16::NAN.to_le_bytes().repeat(128), 128).is_err());
}
