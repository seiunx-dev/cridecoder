//! IMDCT (Inverse Modified Discrete Cosine Transform) for HCA decoding

use super::decoder::{StChannel, HCA_SAMPLES_PER_SUBFRAME};
use super::tables::IMDCT_WINDOW;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    float32x4_t, float32x4x2_t, vaddq_f32, vcombine_f32, vextq_f32, vget_high_f32, vget_low_f32,
    vld1q_f32, vld2q_f32, vmulq_f32, vrev64q_f32, vst1q_f32, vst2q_f32, vsubq_f32,
};

// x86_64 guarantees SSE2 in its baseline, so these are usable without a
// target_feature gate and run on every x86_64 CI target (Linux/macOS/Windows).
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_permutevar8x32_ps, _mm256_set_epi32,
    _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm_add_ps, _mm_loadu_ps, _mm_movehl_ps,
    _mm_movelh_ps, _mm_mul_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_sub_ps, _mm_unpackhi_ps,
    _mm_unpacklo_ps,
};

const HALF: usize = HCA_SAMPLES_PER_SUBFRAME / 2;

const fn table_from_bits(hex: [[u32; 64]; 7]) -> [[f32; 64]; 7] {
    let mut result = [[0.0f32; 64]; 7];
    let mut i = 0;
    while i < 7 {
        let mut j = 0;
        while j < 64 {
            result[i][j] = f32::from_bits(hex[i][j]);
            j += 1;
        }
        i += 1;
    }
    result
}

/// Sin tables for DCT-IV (7 x 64 arrays)
static SIN_TABLES: [[f32; 64]; 7] = table_from_bits([
    [
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75, 0x3DA73D75,
        0x3DA73D75,
    ],
    [
        0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE,
        0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31,
        0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE,
        0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31,
        0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE,
        0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31,
        0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE,
        0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31,
        0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE, 0x3F54DB31, 0x3F7B14BE,
        0x3F54DB31,
    ],
    [
        0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598,
        0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B,
        0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D,
        0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403,
        0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598,
        0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B,
        0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D,
        0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403,
        0x3F7EC46D, 0x3F74FA0B, 0x3F61C598, 0x3F45E403, 0x3F7EC46D, 0x3F74FA0B, 0x3F61C598,
        0x3F45E403,
    ],
    [
        0x3F7FB10F, 0x3F7D3AAC, 0x3F7853F8, 0x3F710908, 0x3F676BD8, 0x3F5B941A, 0x3F4D9F02,
        0x3F3DAEF9, 0x3F7FB10F, 0x3F7D3AAC, 0x3F7853F8, 0x3F710908, 0x3F676BD8, 0x3F5B941A,
        0x3F4D9F02, 0x3F3DAEF9, 0x3F7FB10F, 0x3F7D3AAC, 0x3F7853F8, 0x3F710908, 0x3F676BD8,
        0x3F5B941A, 0x3F4D9F02, 0x3F3DAEF9, 0x3F7FB10F, 0x3F7D3AAC, 0x3F7853F8, 0x3F710908,
        0x3F676BD8, 0x3F5B941A, 0x3F4D9F02, 0x3F3DAEF9, 0x3F7FB10F, 0x3F7D3AAC, 0x3F7853F8,
        0x3F710908, 0x3F676BD8, 0x3F5B941A, 0x3F4D9F02, 0x3F3DAEF9, 0x3F7FB10F, 0x3F7D3AAC,
        0x3F7853F8, 0x3F710908, 0x3F676BD8, 0x3F5B941A, 0x3F4D9F02, 0x3F3DAEF9, 0x3F7FB10F,
        0x3F7D3AAC, 0x3F7853F8, 0x3F710908, 0x3F676BD8, 0x3F5B941A, 0x3F4D9F02, 0x3F3DAEF9,
        0x3F7FB10F, 0x3F7D3AAC, 0x3F7853F8, 0x3F710908, 0x3F676BD8, 0x3F5B941A, 0x3F4D9F02,
        0x3F3DAEF9,
    ],
    [
        0x3F7FEC43, 0x3F7F4E6D, 0x3F7E1324, 0x3F7C3B28, 0x3F79C79D, 0x3F76BA07, 0x3F731447,
        0x3F6ED89E, 0x3F6A09A7, 0x3F64AA59, 0x3F5EBE05, 0x3F584853, 0x3F514D3D, 0x3F49D112,
        0x3F41D870, 0x3F396842, 0x3F7FEC43, 0x3F7F4E6D, 0x3F7E1324, 0x3F7C3B28, 0x3F79C79D,
        0x3F76BA07, 0x3F731447, 0x3F6ED89E, 0x3F6A09A7, 0x3F64AA59, 0x3F5EBE05, 0x3F584853,
        0x3F514D3D, 0x3F49D112, 0x3F41D870, 0x3F396842, 0x3F7FEC43, 0x3F7F4E6D, 0x3F7E1324,
        0x3F7C3B28, 0x3F79C79D, 0x3F76BA07, 0x3F731447, 0x3F6ED89E, 0x3F6A09A7, 0x3F64AA59,
        0x3F5EBE05, 0x3F584853, 0x3F514D3D, 0x3F49D112, 0x3F41D870, 0x3F396842, 0x3F7FEC43,
        0x3F7F4E6D, 0x3F7E1324, 0x3F7C3B28, 0x3F79C79D, 0x3F76BA07, 0x3F731447, 0x3F6ED89E,
        0x3F6A09A7, 0x3F64AA59, 0x3F5EBE05, 0x3F584853, 0x3F514D3D, 0x3F49D112, 0x3F41D870,
        0x3F396842,
    ],
    [
        0x3F7FFB11, 0x3F7FD397, 0x3F7F84AB, 0x3F7F0E58, 0x3F7E70B0, 0x3F7DABCC, 0x3F7CBFC9,
        0x3F7BACCD, 0x3F7A7302, 0x3F791298, 0x3F778BC5, 0x3F75DEC6, 0x3F740BDD, 0x3F721352,
        0x3F6FF573, 0x3F6DB293, 0x3F6B4B0C, 0x3F68BF3C, 0x3F660F88, 0x3F633C5A, 0x3F604621,
        0x3F5D2D53, 0x3F59F26A, 0x3F5695E5, 0x3F531849, 0x3F4F7A1F, 0x3F4BBBF8, 0x3F47DE65,
        0x3F43E200, 0x3F3FC767, 0x3F3B8F3B, 0x3F373A23, 0x3F7FFB11, 0x3F7FD397, 0x3F7F84AB,
        0x3F7F0E58, 0x3F7E70B0, 0x3F7DABCC, 0x3F7CBFC9, 0x3F7BACCD, 0x3F7A7302, 0x3F791298,
        0x3F778BC5, 0x3F75DEC6, 0x3F740BDD, 0x3F721352, 0x3F6FF573, 0x3F6DB293, 0x3F6B4B0C,
        0x3F68BF3C, 0x3F660F88, 0x3F633C5A, 0x3F604621, 0x3F5D2D53, 0x3F59F26A, 0x3F5695E5,
        0x3F531849, 0x3F4F7A1F, 0x3F4BBBF8, 0x3F47DE65, 0x3F43E200, 0x3F3FC767, 0x3F3B8F3B,
        0x3F373A23,
    ],
    [
        0x3F7FFEC4, 0x3F7FF4E6, 0x3F7FE129, 0x3F7FC38F, 0x3F7F9C18, 0x3F7F6AC7, 0x3F7F2F9D,
        0x3F7EEA9D, 0x3F7E9BC9, 0x3F7E4323, 0x3F7DE0B1, 0x3F7D7474, 0x3F7CFE73, 0x3F7C7EB0,
        0x3F7BF531, 0x3F7B61FC, 0x3F7AC516, 0x3F7A1E84, 0x3F796E4E, 0x3F78B47B, 0x3F77F110,
        0x3F772417, 0x3F764D97, 0x3F756D97, 0x3F748422, 0x3F73913F, 0x3F7294F8, 0x3F718F57,
        0x3F708066, 0x3F6F6830, 0x3F6E46BE, 0x3F6D1C1D, 0x3F6BE858, 0x3F6AAB7B, 0x3F696591,
        0x3F6816A8, 0x3F66BECC, 0x3F655E0B, 0x3F63F473, 0x3F628210, 0x3F6106F2, 0x3F5F8327,
        0x3F5DF6BE, 0x3F5C61C7, 0x3F5AC450, 0x3F591E6A, 0x3F577026, 0x3F55B993, 0x3F53FAC3,
        0x3F5233C6, 0x3F5064AF, 0x3F4E8D90, 0x3F4CAE79, 0x3F4AC77F, 0x3F48D8B3, 0x3F46E22A,
        0x3F44E3F5, 0x3F42DE29, 0x3F40D0DA, 0x3F3EBC1B, 0x3F3CA003, 0x3F3A7CA4, 0x3F385216,
        0x3F36206C,
    ],
]);

/// Cos tables for DCT-IV (7 x 64 arrays)
static COS_TABLES: [[f32; 64]; 7] = table_from_bits([
    [
        0xBD0A8BD4, 0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4,
        0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4,
        0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4,
        0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4,
        0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4,
        0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4,
        0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4,
        0x3D0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4,
        0x3D0A8BD4, 0xBD0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0xBD0A8BD4, 0x3D0A8BD4, 0x3D0A8BD4,
        0xBD0A8BD4,
    ],
    [
        0xBE47C5C2, 0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2,
        0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0xBE47C5C2, 0xBF0E39DA,
        0x3E47C5C2, 0x3F0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0xBE47C5C2,
        0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA,
        0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2,
        0xBF0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA,
        0x3E47C5C2, 0x3F0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0xBE47C5C2,
        0xBF0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA,
        0x3E47C5C2, 0x3F0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0xBE47C5C2, 0xBF0E39DA, 0x3E47C5C2,
        0x3F0E39DA,
    ],
    [
        0xBDC8BD36, 0xBE94A031, 0xBEF15AEA, 0xBF226799, 0x3DC8BD36, 0x3E94A031, 0x3EF15AEA,
        0x3F226799, 0x3DC8BD36, 0x3E94A031, 0x3EF15AEA, 0x3F226799, 0xBDC8BD36, 0xBE94A031,
        0xBEF15AEA, 0xBF226799, 0x3DC8BD36, 0x3E94A031, 0x3EF15AEA, 0x3F226799, 0xBDC8BD36,
        0xBE94A031, 0xBEF15AEA, 0xBF226799, 0xBDC8BD36, 0xBE94A031, 0xBEF15AEA, 0xBF226799,
        0x3DC8BD36, 0x3E94A031, 0x3EF15AEA, 0x3F226799, 0x3DC8BD36, 0x3E94A031, 0x3EF15AEA,
        0x3F226799, 0xBDC8BD36, 0xBE94A031, 0xBEF15AEA, 0xBF226799, 0xBDC8BD36, 0xBE94A031,
        0xBEF15AEA, 0xBF226799, 0x3DC8BD36, 0x3E94A031, 0x3EF15AEA, 0x3F226799, 0xBDC8BD36,
        0xBE94A031, 0xBEF15AEA, 0xBF226799, 0x3DC8BD36, 0x3E94A031, 0x3EF15AEA, 0x3F226799,
        0x3DC8BD36, 0x3E94A031, 0x3EF15AEA, 0x3F226799, 0xBDC8BD36, 0xBE94A031, 0xBEF15AEA,
        0xBF226799,
    ],
    [
        0xBD48FB30, 0xBE164083, 0xBE78CFCC, 0xBEAC7CD4, 0xBEDAE880, 0xBF039C3D, 0xBF187FC0,
        0xBF2BEB4A, 0x3D48FB30, 0x3E164083, 0x3E78CFCC, 0x3EAC7CD4, 0x3EDAE880, 0x3F039C3D,
        0x3F187FC0, 0x3F2BEB4A, 0x3D48FB30, 0x3E164083, 0x3E78CFCC, 0x3EAC7CD4, 0x3EDAE880,
        0x3F039C3D, 0x3F187FC0, 0x3F2BEB4A, 0xBD48FB30, 0xBE164083, 0xBE78CFCC, 0xBEAC7CD4,
        0xBEDAE880, 0xBF039C3D, 0xBF187FC0, 0xBF2BEB4A, 0x3D48FB30, 0x3E164083, 0x3E78CFCC,
        0x3EAC7CD4, 0x3EDAE880, 0x3F039C3D, 0x3F187FC0, 0x3F2BEB4A, 0xBD48FB30, 0xBE164083,
        0xBE78CFCC, 0xBEAC7CD4, 0xBEDAE880, 0xBF039C3D, 0xBF187FC0, 0xBF2BEB4A, 0xBD48FB30,
        0xBE164083, 0xBE78CFCC, 0xBEAC7CD4, 0xBEDAE880, 0xBF039C3D, 0xBF187FC0, 0xBF2BEB4A,
        0x3D48FB30, 0x3E164083, 0x3E78CFCC, 0x3EAC7CD4, 0x3EDAE880, 0x3F039C3D, 0x3F187FC0,
        0x3F2BEB4A,
    ],
    [
        0xBCC90AB0, 0xBD96A905, 0xBDFAB273, 0xBE2F10A2, 0xBE605C13, 0xBE888E93, 0xBEA09AE5,
        0xBEB8442A, 0xBECF7BCA, 0xBEE63375, 0xBEFC5D27, 0xBF08F59B, 0xBF13682A, 0xBF1D7FD1,
        0xBF273656, 0xBF3085BB, 0x3CC90AB0, 0x3D96A905, 0x3DFAB273, 0x3E2F10A2, 0x3E605C13,
        0x3E888E93, 0x3EA09AE5, 0x3EB8442A, 0x3ECF7BCA, 0x3EE63375, 0x3EFC5D27, 0x3F08F59B,
        0x3F13682A, 0x3F1D7FD1, 0x3F273656, 0x3F3085BB, 0x3CC90AB0, 0x3D96A905, 0x3DFAB273,
        0x3E2F10A2, 0x3E605C13, 0x3E888E93, 0x3EA09AE5, 0x3EB8442A, 0x3ECF7BCA, 0x3EE63375,
        0x3EFC5D27, 0x3F08F59B, 0x3F13682A, 0x3F1D7FD1, 0x3F273656, 0x3F3085BB, 0xBCC90AB0,
        0xBD96A905, 0xBDFAB273, 0xBE2F10A2, 0xBE605C13, 0xBE888E93, 0xBEA09AE5, 0xBEB8442A,
        0xBECF7BCA, 0xBEE63375, 0xBEFC5D27, 0xBF08F59B, 0xBF13682A, 0xBF1D7FD1, 0xBF273656,
        0xBF3085BB,
    ],
    [
        0xBC490E90, 0xBD16C32C, 0xBD7B2B74, 0xBDAFB680, 0xBDE1BC2E, 0xBE09CF86, 0xBE22ABB6,
        0xBE3B6ECF, 0xBE541501, 0xBE6C9A7F, 0xBE827DC0, 0xBE8E9A22, 0xBE9AA086, 0xBEA68F12,
        0xBEB263EF, 0xBEBE1D4A, 0xBEC9B953, 0xBED53641, 0xBEE0924F, 0xBEEBCBBB, 0xBEF6E0CB,
        0xBF00E7E4, 0xBF064B82, 0xBF0B9A6B, 0xBF10D3CD, 0xBF15F6D9, 0xBF1B02C6, 0xBF1FF6CB,
        0xBF24D225, 0xBF299415, 0xBF2E3BDE, 0xBF32C8C9, 0x3C490E90, 0x3D16C32C, 0x3D7B2B74,
        0x3DAFB680, 0x3DE1BC2E, 0x3E09CF86, 0x3E22ABB6, 0x3E3B6ECF, 0x3E541501, 0x3E6C9A7F,
        0x3E827DC0, 0x3E8E9A22, 0x3E9AA086, 0x3EA68F12, 0x3EB263EF, 0x3EBE1D4A, 0x3EC9B953,
        0x3ED53641, 0x3EE0924F, 0x3EEBCBBB, 0x3EF6E0CB, 0x3F00E7E4, 0x3F064B82, 0x3F0B9A6B,
        0x3F10D3CD, 0x3F15F6D9, 0x3F1B02C6, 0x3F1FF6CB, 0x3F24D225, 0x3F299415, 0x3F2E3BDE,
        0x3F32C8C9,
    ],
    [
        0xBBC90F88, 0xBC96C9B6, 0xBCFB49BA, 0xBD2FE007, 0xBD621469, 0xBD8A200A, 0xBDA3308C,
        0xBDBC3AC3, 0xBDD53DB9, 0xBDEE3876, 0xBE039502, 0xBE1008B7, 0xBE1C76DE, 0xBE28DEFC,
        0xBE354098, 0xBE419B37, 0xBE4DEE60, 0xBE5A3997, 0xBE667C66, 0xBE72B651, 0xBE7EE6E1,
        0xBE8586CE, 0xBE8B9507, 0xBE919DDD, 0xBE97A117, 0xBE9D9E78, 0xBEA395C5, 0xBEA986C4,
        0xBEAF713A, 0xBEB554EC, 0xBEBB31A0, 0xBEC1071E, 0xBEC6D529, 0xBECC9B8B, 0xBED25A09,
        0xBED8106B, 0xBEDDBE79, 0xBEE363FA, 0xBEE900B7, 0xBEEE9479, 0xBEF41F07, 0xBEF9A02D,
        0xBEFF17B2, 0xBF0242B1, 0xBF04F484, 0xBF07A136, 0xBF0A48AD, 0xBF0CEAD0, 0xBF0F8784,
        0xBF121EB0, 0xBF14B039, 0xBF173C07, 0xBF19C200, 0xBF1C420C, 0xBF1EBC12, 0xBF212FF9,
        0xBF239DA9, 0xBF26050A, 0xBF286605, 0xBF2AC082, 0xBF2D1469, 0xBF2F61A5, 0xBF31A81D,
        0xBF33E7BC,
    ],
]);

/// Apply IMDCT transform to dequantized spectra.
///
/// On x86_64 the AVX2-vs-SSE2 choice is made ONCE here (whole-transform
/// multiversioning) so the per-stage SIMD helpers fully inline into one
/// function — per-stage runtime dispatch would force non-inlinable
/// `#[target_feature]` calls and lose the win. Other arches ignore AVX2 and
/// use NEON/scalar via the stage dispatch.
pub fn imdct_transform(ch: &mut StChannel, subframe: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { imdct_transform_avx2(ch, subframe) }
        } else {
            imdct_body::<false>(ch, subframe)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    imdct_body::<false>(ch, subframe);
}

// AVX2 whole-transform entry: target_feature so imdct_body<true> and its AVX2
// stage helpers all inline into this single function. Reached only after the
// runtime is_x86_feature_detected!("avx2") check above.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn imdct_transform_avx2(ch: &mut StChannel, subframe: usize) {
    imdct_body::<true>(ch, subframe);
}

/// DCT stages only (no overlap-add), leaving the DCT-IV result in
/// `ch.spectra[subframe]`. Used by the block-parallel decode path, where the
/// serial overlap-add runs later via `imdct_overlap`.
pub(crate) fn imdct_dct(ch: &mut StChannel, subframe: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { imdct_dct_avx2(ch, subframe) }
        } else {
            dct_stages::<false>(ch.spectra[subframe].as_mut_ptr(), ch.temp.as_mut_ptr())
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    dct_stages::<false>(ch.spectra[subframe].as_mut_ptr(), ch.temp.as_mut_ptr());
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn imdct_dct_avx2(ch: &mut StChannel, subframe: usize) {
    dct_stages::<true>(ch.spectra[subframe].as_mut_ptr(), ch.temp.as_mut_ptr());
}

/// In-place orthonormal DCT-IV on a standalone 128-sample buffer:
/// `X[k] = sqrt(2/N) * sum(x[n] * cos(pi/N * (n + 1/2) * (k + 1/2)))` with
/// `N = 128`, so the scale is exactly the `0.125` the HCA MDCT uses. This is
/// the decoder's factorized kernel (DCT-IV is its own inverse), exposed so the
/// encoder's forward MDCT runs in O(N log N) on the same tables.
pub(crate) fn dct4(buf: &mut [f32; HCA_SAMPLES_PER_SUBFRAME]) {
    let mut temp = [0.0f32; HCA_SAMPLES_PER_SUBFRAME];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { dct4_avx2(buf.as_mut_ptr(), temp.as_mut_ptr()) }
        } else {
            dct_stages::<false>(buf.as_mut_ptr(), temp.as_mut_ptr())
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    dct_stages::<false>(buf.as_mut_ptr(), temp.as_mut_ptr());
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dct4_avx2(buf: *mut f32, temp: *mut f32) {
    dct_stages::<true>(buf, temp);
}

/// Overlap-add window on standalone 128-sample slices, bit-identical to the
/// tail of `imdct_body`. `dct` is a DCT-IV output (from `imdct_dct`),
/// `previous` carries the running overlap state, `wave` receives the samples.
pub(crate) fn imdct_overlap(
    dct: &[f32; HCA_SAMPLES_PER_SUBFRAME],
    previous: &mut [f32; HCA_SAMPLES_PER_SUBFRAME],
    wave: &mut [f32; HCA_SAMPLES_PER_SUBFRAME],
) {
    // SAFETY: three distinct 128-sample buffers, as `overlap_add` requires.
    unsafe { overlap_add(dct.as_ptr(), previous.as_mut_ptr(), wave.as_mut_ptr()) }
}

/// Windowed overlap-add of one DCT-IV output block:
///
/// ```text
/// wave[i]          = window[i]       * dct[i + 64]  + previous[i]
/// wave[i + 64]     = window[i + 64]  * dct[127 - i] - previous[i + 64]
/// previous[i]      = window[127 - i] * dct[63 - i]
/// previous[i + 64] = window[63 - i]  * dct[i]
/// ```
///
/// for `i` in `0..64`. Every output is one multiply and at most one add, so
/// the SIMD forms are bit-identical to the scalar loop (no FMA).
///
/// # Safety
/// `dct`, `previous` and `wave` must each point to 128 valid `f32`s, and the
/// three buffers must not overlap.
#[inline(always)]
unsafe fn overlap_add(dct: *const f32, previous: *mut f32, wave: *mut f32) {
    let window = IMDCT_WINDOW.as_ptr();

    #[cfg(target_arch = "aarch64")]
    {
        let reversed = |v: float32x4_t| vextq_f32::<2>(vrev64q_f32(v), vrev64q_f32(v));
        let mut i = 0;
        while i < HALF {
            let previous_low = vld1q_f32(previous.add(i));
            let previous_high = vld1q_f32(previous.add(i + HALF));
            let dct_low = vld1q_f32(dct.add(i));
            let dct_high = vld1q_f32(dct.add(i + HALF));
            // Lane j holds index (63 - i - j) / (127 - i - j).
            let dct_low_rev = reversed(vld1q_f32(dct.add(HALF - 4 - i)));
            let dct_high_rev = reversed(vld1q_f32(dct.add(HCA_SAMPLES_PER_SUBFRAME - 4 - i)));
            let window_low = vld1q_f32(window.add(i));
            let window_high = vld1q_f32(window.add(i + HALF));
            let window_low_rev = reversed(vld1q_f32(window.add(HALF - 4 - i)));
            let window_high_rev = reversed(vld1q_f32(window.add(HCA_SAMPLES_PER_SUBFRAME - 4 - i)));

            vst1q_f32(
                wave.add(i),
                vaddq_f32(vmulq_f32(window_low, dct_high), previous_low),
            );
            vst1q_f32(
                wave.add(i + HALF),
                vsubq_f32(vmulq_f32(window_high, dct_high_rev), previous_high),
            );
            vst1q_f32(previous.add(i), vmulq_f32(window_high_rev, dct_low_rev));
            vst1q_f32(previous.add(i + HALF), vmulq_f32(window_low_rev, dct_low));
            i += 4;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut i = 0;
        while i < HALF {
            let previous_low = _mm_loadu_ps(previous.add(i));
            let previous_high = _mm_loadu_ps(previous.add(i + HALF));
            let dct_low = _mm_loadu_ps(dct.add(i));
            let dct_high = _mm_loadu_ps(dct.add(i + HALF));
            // Lane j holds index (63 - i - j) / (127 - i - j).
            let v = _mm_loadu_ps(dct.add(HALF - 4 - i));
            let dct_low_rev = _mm_shuffle_ps::<0x1B>(v, v);
            let v = _mm_loadu_ps(dct.add(HCA_SAMPLES_PER_SUBFRAME - 4 - i));
            let dct_high_rev = _mm_shuffle_ps::<0x1B>(v, v);
            let window_low = _mm_loadu_ps(window.add(i));
            let window_high = _mm_loadu_ps(window.add(i + HALF));
            let v = _mm_loadu_ps(window.add(HALF - 4 - i));
            let window_low_rev = _mm_shuffle_ps::<0x1B>(v, v);
            let v = _mm_loadu_ps(window.add(HCA_SAMPLES_PER_SUBFRAME - 4 - i));
            let window_high_rev = _mm_shuffle_ps::<0x1B>(v, v);

            _mm_storeu_ps(
                wave.add(i),
                _mm_add_ps(_mm_mul_ps(window_low, dct_high), previous_low),
            );
            _mm_storeu_ps(
                wave.add(i + HALF),
                _mm_sub_ps(_mm_mul_ps(window_high, dct_high_rev), previous_high),
            );
            _mm_storeu_ps(previous.add(i), _mm_mul_ps(window_high_rev, dct_low_rev));
            _mm_storeu_ps(previous.add(i + HALF), _mm_mul_ps(window_low_rev, dct_low));
            i += 4;
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..HALF {
        *wave.add(i) = *window.add(i) * *dct.add(i + HALF) + *previous.add(i);
        *wave.add(i + HALF) = *window.add(i + HALF) * *dct.add(HCA_SAMPLES_PER_SUBFRAME - 1 - i)
            - *previous.add(i + HALF);
        *previous.add(i) = *window.add(HCA_SAMPLES_PER_SUBFRAME - 1 - i) * *dct.add(HALF - i - 1);
        *previous.add(i + HALF) = *window.add(HALF - i - 1) * *dct.add(i);
    }
}

#[inline(always)]
fn dct_stages<const AVX2: bool>(spectra: *mut f32, temp: *mut f32) {
    butterfly_stage::<1, 64, false, AVX2>(spectra, temp);
    butterfly_stage::<2, 32, true, AVX2>(spectra, temp);
    butterfly_stage::<4, 16, false, AVX2>(spectra, temp);
    butterfly_stage::<8, 8, true, AVX2>(spectra, temp);
    butterfly_stage::<16, 4, false, AVX2>(spectra, temp);
    butterfly_stage::<32, 2, true, AVX2>(spectra, temp);
    butterfly_stage::<64, 1, false, AVX2>(spectra, temp);

    dct_stage::<0, 64, 1, true, AVX2>(spectra, temp);
    dct_stage::<1, 32, 2, false, AVX2>(spectra, temp);
    dct_stage::<2, 16, 4, true, AVX2>(spectra, temp);
    dct_stage::<3, 8, 8, false, AVX2>(spectra, temp);
    dct_stage::<4, 4, 16, true, AVX2>(spectra, temp);
    dct_stage::<5, 2, 32, false, AVX2>(spectra, temp);
    dct_stage::<6, 1, 64, true, AVX2>(spectra, temp);
}

#[inline(always)]
fn imdct_body<const AVX2: bool>(ch: &mut StChannel, subframe: usize) {
    // The IMDCT operates on fixed 128-sample buffers. The stage schedule
    // only indexes within those arrays.
    let spectra = ch.spectra[subframe].as_mut_ptr();
    let temp = ch.temp.as_mut_ptr();

    dct_stages::<AVX2>(spectra, temp);

    // Update output/IMDCT with overlapped window.
    // SAFETY: `spectra[subframe]`, `imdct_previous` and `wave[subframe]` are
    // distinct 128-sample fields of the channel.
    unsafe {
        overlap_add(
            spectra,
            ch.imdct_previous.as_mut_ptr(),
            ch.wave[subframe].as_mut_ptr(),
        )
    }
}

#[inline(always)]
fn butterfly_stage<
    const COUNT1: usize,
    const COUNT2: usize,
    const TEMP_SRC: bool,
    const AVX2: bool,
>(
    spectra: *mut f32,
    temp: *mut f32,
) {
    // TEMP_SRC: read temp, write spectra; else read spectra, write temp.
    let (src, dst): (*const f32, *mut f32) = if TEMP_SRC {
        (temp, spectra)
    } else {
        (spectra, temp)
    };

    #[cfg(target_arch = "aarch64")]
    {
        if COUNT2 >= 4 {
            unsafe { butterfly_neon::<COUNT1, COUNT2>(src, dst) };
            return;
        }
        if COUNT2 == 2 {
            unsafe { butterfly2_neon(src, dst) };
            return;
        }
        if COUNT2 == 1 {
            unsafe { butterfly1_neon(src, dst) };
            return;
        }
    }

    // AVX2 vs SSE2 chosen at compile time via the AVX2 const (set once by the
    // whole-transform dispatcher), so the chosen helper inlines.
    #[cfg(target_arch = "x86_64")]
    {
        if AVX2 && COUNT2 >= 8 {
            unsafe { butterfly_avx2::<COUNT1, COUNT2>(src, dst) };
            return;
        }
        if COUNT2 >= 4 {
            unsafe { butterfly_sse::<COUNT1, COUNT2>(src, dst) };
            return;
        }
        if COUNT2 == 2 {
            unsafe { butterfly2_sse(src, dst) };
            return;
        }
        if COUNT2 == 1 {
            unsafe { butterfly1_sse(src, dst) };
            return;
        }
    }

    // Scalar fallback (no SIMD path for this target). Bit-identical to the SIMD path.
    let mut d1_idx = 0usize;
    let mut d2_idx = COUNT2;
    let mut t1_idx = 0usize;
    for _ in 0..COUNT1 {
        for _ in 0..COUNT2 {
            unsafe {
                let a = *src.add(t1_idx);
                let b = *src.add(t1_idx + 1);
                t1_idx += 2;
                *dst.add(d1_idx) = a + b;
                *dst.add(d2_idx) = a - b;
            }
            d1_idx += 1;
            d2_idx += 1;
        }
        d1_idx += COUNT2;
        d2_idx += COUNT2;
    }
}

// NEON butterfly: deinterleave a/b pairs (vld2q), write a+b ascending and a-b
// ascending. COUNT2 is always a multiple of 4 here. Bit-identical to scalar
// (same IEEE add/sub, no FMA).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn butterfly_neon<const COUNT1: usize, const COUNT2: usize>(src: *const f32, dst: *mut f32) {
    let mut d1 = 0usize;
    let mut d2 = COUNT2;
    let mut t = 0usize;
    for _ in 0..COUNT1 {
        let mut k = 0;
        while k + 4 <= COUNT2 {
            let ab = vld2q_f32(src.add(t)); // ab.0 = a[4], ab.1 = b[4]
            vst1q_f32(dst.add(d1), vaddq_f32(ab.0, ab.1));
            vst1q_f32(dst.add(d2), vsubq_f32(ab.0, ab.1));
            t += 8;
            d1 += 4;
            d2 += 4;
            k += 4;
        }
        d1 += COUNT2;
        d2 += COUNT2;
    }
}

// NEON butterfly for groups of two pairs: [a0,b0,a1,b1] -> [a0+b0, a1+b1,
// a0-b0, a1-b1]. vld2q splits eight inputs (two groups) into a/b lanes; the
// low halves of sum/diff form the first group's output, the high halves the
// second's. Bit-identical to scalar.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn butterfly2_neon(src: *const f32, dst: *mut f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let ab = vld2q_f32(src.add(i));
        let sum = vaddq_f32(ab.0, ab.1);
        let diff = vsubq_f32(ab.0, ab.1);
        vst1q_f32(
            dst.add(i),
            vcombine_f32(vget_low_f32(sum), vget_low_f32(diff)),
        );
        vst1q_f32(
            dst.add(i + 4),
            vcombine_f32(vget_high_f32(sum), vget_high_f32(diff)),
        );
        i += 8;
    }
}

// NEON butterfly for single pairs: [a,b] -> [a+b, a-b], four pairs per step
// (vld2q deinterleaves, vst2q re-interleaves). Bit-identical to scalar.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn butterfly1_neon(src: *const f32, dst: *mut f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let ab = vld2q_f32(src.add(i));
        vst2q_f32(
            dst.add(i),
            float32x4x2_t(vaddq_f32(ab.0, ab.1), vsubq_f32(ab.0, ab.1)),
        );
        i += 8;
    }
}

// SSE2 forms of the two-pair and single-pair butterflies above.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn butterfly2_sse(src: *const f32, dst: *mut f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let v0 = _mm_loadu_ps(src.add(i)); // [a0,b0,a1,b1]
        let v1 = _mm_loadu_ps(src.add(i + 4)); // [a2,b2,a3,b3]
        let a = _mm_shuffle_ps::<0x88>(v0, v1);
        let b = _mm_shuffle_ps::<0xDD>(v0, v1);
        let sum = _mm_add_ps(a, b);
        let diff = _mm_sub_ps(a, b);
        _mm_storeu_ps(dst.add(i), _mm_movelh_ps(sum, diff)); // [s0,s1,d0,d1]
        _mm_storeu_ps(dst.add(i + 4), _mm_movehl_ps(diff, sum)); // [s2,s3,d2,d3]
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn butterfly1_sse(src: *const f32, dst: *mut f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let v0 = _mm_loadu_ps(src.add(i));
        let v1 = _mm_loadu_ps(src.add(i + 4));
        let a = _mm_shuffle_ps::<0x88>(v0, v1);
        let b = _mm_shuffle_ps::<0xDD>(v0, v1);
        let sum = _mm_add_ps(a, b);
        let diff = _mm_sub_ps(a, b);
        _mm_storeu_ps(dst.add(i), _mm_unpacklo_ps(sum, diff)); // [s0,d0,s1,d1]
        _mm_storeu_ps(dst.add(i + 4), _mm_unpackhi_ps(sum, diff)); // [s2,d2,s3,d3]
        i += 8;
    }
}

// SSE2 butterfly (x86_64 baseline), 4-wide. Deinterleave a/b pairs via
// _mm_shuffle_ps, write a+b and a-b. Bit-identical to scalar (IEEE add/sub, no FMA).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn butterfly_sse<const COUNT1: usize, const COUNT2: usize>(src: *const f32, dst: *mut f32) {
    let mut d1 = 0usize;
    let mut d2 = COUNT2;
    let mut t = 0usize;
    for _ in 0..COUNT1 {
        let mut k = 0;
        while k + 4 <= COUNT2 {
            let v0 = _mm_loadu_ps(src.add(t)); // [a0,b0,a1,b1]
            let v1 = _mm_loadu_ps(src.add(t + 4)); // [a2,b2,a3,b3]
            let a = _mm_shuffle_ps::<0x88>(v0, v1); // [a0,a1,a2,a3]
            let b = _mm_shuffle_ps::<0xDD>(v0, v1); // [b0,b1,b2,b3]
            _mm_storeu_ps(dst.add(d1), _mm_add_ps(a, b));
            _mm_storeu_ps(dst.add(d2), _mm_sub_ps(a, b));
            t += 8;
            d1 += 4;
            d2 += 4;
            k += 4;
        }
        d1 += COUNT2;
        d2 += COUNT2;
    }
}

// AVX2 butterfly (8-wide). Per-lane shuffle leaves [a0,a1,a4,a5,a2,a3,a6,a7];
// a cross-lane permutevar8x32 restores contiguous order, then a+b / a-b.
// COUNT2>=8. Bit-identical to scalar (IEEE add/sub, no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn butterfly_avx2<const COUNT1: usize, const COUNT2: usize>(src: *const f32, dst: *mut f32) {
    let deint = _mm256_set_epi32(7, 6, 3, 2, 5, 4, 1, 0);
    let mut d1 = 0usize;
    let mut d2 = COUNT2;
    let mut t = 0usize;
    for _ in 0..COUNT1 {
        let mut k = 0;
        while k + 8 <= COUNT2 {
            let v0 = _mm256_loadu_ps(src.add(t));
            let v1 = _mm256_loadu_ps(src.add(t + 8));
            let a = _mm256_permutevar8x32_ps(_mm256_shuffle_ps::<0x88>(v0, v1), deint);
            let b = _mm256_permutevar8x32_ps(_mm256_shuffle_ps::<0xDD>(v0, v1), deint);
            _mm256_storeu_ps(dst.add(d1), _mm256_add_ps(a, b));
            _mm256_storeu_ps(dst.add(d2), _mm256_sub_ps(a, b));
            t += 16;
            d1 += 8;
            d2 += 8;
            k += 8;
        }
        d1 += COUNT2;
        d2 += COUNT2;
    }
}

#[inline(always)]
fn dct_stage<
    const TABLE: usize,
    const COUNT1: usize,
    const COUNT2: usize,
    const TEMP_SRC: bool,
    const AVX2: bool,
>(
    spectra: *mut f32,
    temp: *mut f32,
) {
    let (src, dst): (*const f32, *mut f32) = if TEMP_SRC {
        (temp, spectra)
    } else {
        (spectra, temp)
    };
    let sin_table = &SIN_TABLES[TABLE];
    let cos_table = &COS_TABLES[TABLE];

    #[cfg(target_arch = "aarch64")]
    {
        if COUNT2 >= 4 {
            unsafe { dct_neon::<COUNT1, COUNT2>(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
        if COUNT2 == 2 {
            unsafe { dct2_neon(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
        if COUNT2 == 1 {
            unsafe { dct1_neon(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if AVX2 && COUNT2 >= 8 {
            unsafe { dct_avx2::<COUNT1, COUNT2>(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
        if COUNT2 >= 4 {
            unsafe { dct_sse::<COUNT1, COUNT2>(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
        if COUNT2 == 2 {
            unsafe { dct2_sse(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
        if COUNT2 == 1 {
            unsafe { dct1_sse(src, dst, sin_table.as_ptr(), cos_table.as_ptr()) };
            return;
        }
    }

    // Scalar fallback (no SIMD path for this target). Bit-identical to the SIMD path.
    let mut sin_idx = 0;
    let mut cos_idx = 0;
    let mut d1_idx = 0usize;
    let mut d2_idx = COUNT2 * 2 - 1;
    let mut s1_idx = 0usize;
    let mut s2_idx = COUNT2;
    for _ in 0..COUNT1 {
        for _ in 0..COUNT2 {
            unsafe {
                let a = *src.add(s1_idx);
                let b = *src.add(s2_idx);
                s1_idx += 1;
                s2_idx += 1;
                let sin = sin_table[sin_idx];
                let cos = cos_table[cos_idx];
                sin_idx += 1;
                cos_idx += 1;
                *dst.add(d1_idx) = a * sin - b * cos;
                *dst.add(d2_idx) = a * cos + b * sin;
            }
            d1_idx += 1;
            d2_idx -= 1;
        }
        s1_idx += COUNT2;
        s2_idx += COUNT2;
        d1_idx += COUNT2;
        d2_idx += COUNT2 * 3;
    }
}

// NEON DCT-IV butterfly. d1 ascending = a*sin - b*cos; d2 descends (d2, d2-1,
// d2-2, d2-3) = a*cos + b*sin, so compute the vector, lane-reverse it, and store
// at the block's low end (d2-3). COUNT2 is a multiple of 4 here. Uses
// vmulq + vsubq/vaddq (no FMA) to stay bit-identical to the scalar path.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dct_neon<const COUNT1: usize, const COUNT2: usize>(
    src: *const f32,
    dst: *mut f32,
    sin_table: *const f32,
    cos_table: *const f32,
) {
    let mut tbl = 0usize;
    let mut d1 = 0usize;
    let mut d2 = COUNT2 * 2 - 1;
    let mut s1 = 0usize;
    let mut s2 = COUNT2;
    for _ in 0..COUNT1 {
        let mut k = 0;
        while k + 4 <= COUNT2 {
            let a = vld1q_f32(src.add(s1));
            let b = vld1q_f32(src.add(s2));
            let sin = vld1q_f32(sin_table.add(tbl));
            let cos = vld1q_f32(cos_table.add(tbl));
            vst1q_f32(dst.add(d1), vsubq_f32(vmulq_f32(a, sin), vmulq_f32(b, cos)));
            let d2v = vaddq_f32(vmulq_f32(a, cos), vmulq_f32(b, sin));
            let rev = vextq_f32::<2>(vrev64q_f32(d2v), vrev64q_f32(d2v));
            vst1q_f32(dst.add(d2 - 3), rev);
            s1 += 4;
            s2 += 4;
            tbl += 4;
            d1 += 4;
            d2 -= 4;
            k += 4;
        }
        s1 += COUNT2;
        s2 += COUNT2;
        d1 += COUNT2;
        d2 += COUNT2 * 3;
    }
}

// NEON DCT-IV rotation for groups [a0,a1,b0,b1] -> [x0,x1,y1,y0] with
// x = a*sin - b*cos, y = a*cos + b*sin; two groups (four table entries) per
// step. Bit-identical to scalar (no FMA).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dct2_neon(src: *const f32, dst: *mut f32, sin_table: *const f32, cos_table: *const f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let v0 = vld1q_f32(src.add(i));
        let v1 = vld1q_f32(src.add(i + 4));
        let a = vcombine_f32(vget_low_f32(v0), vget_low_f32(v1));
        let b = vcombine_f32(vget_high_f32(v0), vget_high_f32(v1));
        let sin = vld1q_f32(sin_table.add(i / 2));
        let cos = vld1q_f32(cos_table.add(i / 2));
        let x = vsubq_f32(vmulq_f32(a, sin), vmulq_f32(b, cos));
        let y = vrev64q_f32(vaddq_f32(vmulq_f32(a, cos), vmulq_f32(b, sin))); // [y1,y0,y3,y2]
        vst1q_f32(dst.add(i), vcombine_f32(vget_low_f32(x), vget_low_f32(y)));
        vst1q_f32(
            dst.add(i + 4),
            vcombine_f32(vget_high_f32(x), vget_high_f32(y)),
        );
        i += 8;
    }
}

// NEON DCT-IV rotation for single pairs: [a,b] -> [a*sin - b*cos,
// a*cos + b*sin], four pairs per step. Bit-identical to scalar (no FMA).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dct1_neon(src: *const f32, dst: *mut f32, sin_table: *const f32, cos_table: *const f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let ab = vld2q_f32(src.add(i));
        let sin = vld1q_f32(sin_table.add(i / 2));
        let cos = vld1q_f32(cos_table.add(i / 2));
        let x = vsubq_f32(vmulq_f32(ab.0, sin), vmulq_f32(ab.1, cos));
        let y = vaddq_f32(vmulq_f32(ab.0, cos), vmulq_f32(ab.1, sin));
        vst2q_f32(dst.add(i), float32x4x2_t(x, y));
        i += 8;
    }
}

// SSE2 forms of the two-pair and single-pair DCT-IV rotations above.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dct2_sse(src: *const f32, dst: *mut f32, sin_table: *const f32, cos_table: *const f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let v0 = _mm_loadu_ps(src.add(i)); // [a0,a1,b0,b1]
        let v1 = _mm_loadu_ps(src.add(i + 4)); // [a2,a3,b2,b3]
        let a = _mm_movelh_ps(v0, v1);
        let b = _mm_movehl_ps(v1, v0);
        let sin = _mm_loadu_ps(sin_table.add(i / 2));
        let cos = _mm_loadu_ps(cos_table.add(i / 2));
        let x = _mm_sub_ps(_mm_mul_ps(a, sin), _mm_mul_ps(b, cos));
        let y = _mm_add_ps(_mm_mul_ps(a, cos), _mm_mul_ps(b, sin));
        let y = _mm_shuffle_ps::<0xB1>(y, y); // [y1,y0,y3,y2]
        _mm_storeu_ps(dst.add(i), _mm_movelh_ps(x, y)); // [x0,x1,y1,y0]
        _mm_storeu_ps(dst.add(i + 4), _mm_movehl_ps(y, x)); // [x2,x3,y3,y2]
        i += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dct1_sse(src: *const f32, dst: *mut f32, sin_table: *const f32, cos_table: *const f32) {
    let mut i = 0;
    while i < HCA_SAMPLES_PER_SUBFRAME {
        let v0 = _mm_loadu_ps(src.add(i));
        let v1 = _mm_loadu_ps(src.add(i + 4));
        let a = _mm_shuffle_ps::<0x88>(v0, v1);
        let b = _mm_shuffle_ps::<0xDD>(v0, v1);
        let sin = _mm_loadu_ps(sin_table.add(i / 2));
        let cos = _mm_loadu_ps(cos_table.add(i / 2));
        let x = _mm_sub_ps(_mm_mul_ps(a, sin), _mm_mul_ps(b, cos));
        let y = _mm_add_ps(_mm_mul_ps(a, cos), _mm_mul_ps(b, sin));
        _mm_storeu_ps(dst.add(i), _mm_unpacklo_ps(x, y));
        _mm_storeu_ps(dst.add(i + 4), _mm_unpackhi_ps(x, y));
        i += 8;
    }
}

// SSE2 DCT-IV butterfly (x86_64 baseline). d1 ascending = a*sin - b*cos; d2
// descends, so compute a*cos + b*sin, reverse the 4 lanes (_mm_shuffle_ps 0x1B),
// and store at the block's low end (d2-3). Bit-identical to scalar (no FMA).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dct_sse<const COUNT1: usize, const COUNT2: usize>(
    src: *const f32,
    dst: *mut f32,
    sin_table: *const f32,
    cos_table: *const f32,
) {
    let mut tbl = 0usize;
    let mut d1 = 0usize;
    let mut d2 = COUNT2 * 2 - 1;
    let mut s1 = 0usize;
    let mut s2 = COUNT2;
    for _ in 0..COUNT1 {
        let mut k = 0;
        while k + 4 <= COUNT2 {
            let a = _mm_loadu_ps(src.add(s1));
            let b = _mm_loadu_ps(src.add(s2));
            let sin = _mm_loadu_ps(sin_table.add(tbl));
            let cos = _mm_loadu_ps(cos_table.add(tbl));
            _mm_storeu_ps(
                dst.add(d1),
                _mm_sub_ps(_mm_mul_ps(a, sin), _mm_mul_ps(b, cos)),
            );
            let d2v = _mm_add_ps(_mm_mul_ps(a, cos), _mm_mul_ps(b, sin));
            let rev = _mm_shuffle_ps::<0x1B>(d2v, d2v); // [v3,v2,v1,v0]
            _mm_storeu_ps(dst.add(d2 - 3), rev);
            s1 += 4;
            s2 += 4;
            tbl += 4;
            d1 += 4;
            d2 -= 4;
            k += 4;
        }
        s1 += COUNT2;
        s2 += COUNT2;
        d1 += COUNT2;
        d2 += COUNT2 * 3;
    }
}

// AVX2 DCT-IV butterfly (8-wide). d1 = a*sin - b*cos ascending; d2 = a*cos +
// b*sin reversed across all 8 lanes (permutevar8x32) and stored at d2-7.
// COUNT2>=8. No FMA -> bit-identical to scalar.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dct_avx2<const COUNT1: usize, const COUNT2: usize>(
    src: *const f32,
    dst: *mut f32,
    sin_table: *const f32,
    cos_table: *const f32,
) {
    let rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut tbl = 0usize;
    let mut d1 = 0usize;
    let mut d2 = COUNT2 * 2 - 1;
    let mut s1 = 0usize;
    let mut s2 = COUNT2;
    for _ in 0..COUNT1 {
        let mut k = 0;
        while k + 8 <= COUNT2 {
            let a = _mm256_loadu_ps(src.add(s1));
            let b = _mm256_loadu_ps(src.add(s2));
            let sin = _mm256_loadu_ps(sin_table.add(tbl));
            let cos = _mm256_loadu_ps(cos_table.add(tbl));
            _mm256_storeu_ps(
                dst.add(d1),
                _mm256_sub_ps(_mm256_mul_ps(a, sin), _mm256_mul_ps(b, cos)),
            );
            let d2v = _mm256_add_ps(_mm256_mul_ps(a, cos), _mm256_mul_ps(b, sin));
            _mm256_storeu_ps(dst.add(d2 - 7), _mm256_permutevar8x32_ps(d2v, rev));
            s1 += 8;
            s2 += 8;
            tbl += 8;
            d1 += 8;
            d2 -= 8;
            k += 8;
        }
        s1 += COUNT2;
        s2 += COUNT2;
        d1 += COUNT2;
        d2 += COUNT2 * 3;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = HCA_SAMPLES_PER_SUBFRAME;

    fn pattern(seed: u32) -> [f32; N] {
        let mut state = seed;
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
    }

    fn bits(values: &[f32; N]) -> [u32; N] {
        values.map(f32::to_bits)
    }

    // Plain-Rust reference for the factorized DCT-IV, written from the stage
    // definitions rather than shared with the production code.
    fn reference_butterfly(src: &[f32; N], dst: &mut [f32; N], count2: usize) {
        for group in 0..N / (2 * count2) {
            let base = group * 2 * count2;
            for j in 0..count2 {
                let a = src[base + 2 * j];
                let b = src[base + 2 * j + 1];
                dst[base + j] = a + b;
                dst[base + count2 + j] = a - b;
            }
        }
    }

    fn reference_rotation(src: &[f32; N], dst: &mut [f32; N], table: usize, count2: usize) {
        for group in 0..N / (2 * count2) {
            let base = group * 2 * count2;
            for j in 0..count2 {
                let a = src[base + j];
                let b = src[base + count2 + j];
                let sin = SIN_TABLES[table][group * count2 + j];
                let cos = COS_TABLES[table][group * count2 + j];
                dst[base + j] = a * sin - b * cos;
                dst[base + 2 * count2 - 1 - j] = a * cos + b * sin;
            }
        }
    }

    fn reference_dct4(input: &[f32; N]) -> [f32; N] {
        let mut a = *input;
        let mut b = [0.0f32; N];
        for count2 in [64, 32, 16, 8, 4, 2, 1] {
            reference_butterfly(&a, &mut b, count2);
            std::mem::swap(&mut a, &mut b);
        }
        for (table, count2) in [1, 2, 4, 8, 16, 32, 64].into_iter().enumerate() {
            reference_rotation(&a, &mut b, table, count2);
            std::mem::swap(&mut a, &mut b);
        }
        a
    }

    fn reference_overlap(dct: &[f32; N], previous: &mut [f32; N], wave: &mut [f32; N]) {
        let old = *previous;
        for i in 0..HALF {
            wave[i] = IMDCT_WINDOW[i] * dct[i + HALF] + old[i];
            wave[i + HALF] = IMDCT_WINDOW[i + HALF] * dct[N - 1 - i] - old[i + HALF];
            previous[i] = IMDCT_WINDOW[N - 1 - i] * dct[HALF - 1 - i];
            previous[i + HALF] = IMDCT_WINDOW[HALF - 1 - i] * dct[i];
        }
    }

    #[test]
    fn dct_stages_match_scalar_reference_bit_for_bit() {
        for seed in [1, 2, 0xDEAD_BEEF] {
            let input = pattern(seed);
            let expected = bits(&reference_dct4(&input));

            // Baseline path (NEON on aarch64, SSE2 on x86_64, scalar elsewhere).
            let mut baseline = input;
            let mut temp = [0.0f32; N];
            dct_stages::<false>(baseline.as_mut_ptr(), temp.as_mut_ptr());
            assert_eq!(bits(&baseline), expected, "baseline path, seed {seed:#x}");

            // Runtime-dispatched path (AVX2 where the CPU has it).
            let mut dispatched = input;
            dct4(&mut dispatched);
            assert_eq!(
                bits(&dispatched),
                expected,
                "dispatched path, seed {seed:#x}"
            );
        }
    }

    #[test]
    fn overlap_add_matches_scalar_reference_bit_for_bit() {
        let dct = pattern(7);
        let mut previous = pattern(8);
        let mut wave = [0.0f32; N];
        let mut expected_previous = previous;
        let mut expected_wave = [0.0f32; N];
        reference_overlap(&dct, &mut expected_previous, &mut expected_wave);

        imdct_overlap(&dct, &mut previous, &mut wave);
        assert_eq!(bits(&wave), bits(&expected_wave));
        assert_eq!(bits(&previous), bits(&expected_previous));
    }

    #[test]
    fn imdct_transform_matches_reference_across_subframes() {
        // Boxed: StChannel carries ~10 KiB of buffers.
        let mut channel = Box::new(StChannel::default());
        let mut expected_previous = [0.0f32; N];
        for subframe in 0..2 {
            let spectra = pattern(100 + subframe as u32);
            channel.spectra[subframe] = spectra;
            imdct_transform(&mut channel, subframe);

            let dct = reference_dct4(&spectra);
            let mut expected_wave = [0.0f32; N];
            reference_overlap(&dct, &mut expected_previous, &mut expected_wave);
            assert_eq!(bits(&channel.wave[subframe]), bits(&expected_wave));
            assert_eq!(bits(&channel.imdct_previous), bits(&expected_previous));
        }
    }
}
