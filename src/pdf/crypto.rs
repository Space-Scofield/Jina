//! ISO 32000-1 §7.6 Standard Security Handler (`V = 1, 2, 4`, `R = 2, 3, 4`).
//!
//! Pure Rust implementation of RFC 1321 MD5, RC4, and FIPS 197 AES-128-CBC with
//! zero external dependencies and zero heap allocations inside [`PdfCrypto`].

use crate::PdfError;
use crate::pdf::ObjRef;

/// Stream or string encryption cipher selected by the PDF security handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CryptMethod {
    None,
    Rc4,
    Aes128,
}

/// Compact, `Copy` PDF encryption context derived from the `/Encrypt` dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfCrypto {
    file_key: [u8; 16],
    key_len: u8,
    stm_method: CryptMethod,
    str_method: CryptMethod,
    encrypt_obj_num: u32,
}

const PDF_PASSWORD_PADDING: [u8; 32] = [
    0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
    0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
];

impl PdfCrypto {
    /// Initializes a Standard Security Handler context (`V = 1, 2, 4`, `R = 2, 3, 4`)
    /// by attempting to authenticate the empty user password `b""`.
    ///
    /// Returns `None` if parameters are unsupported/invalid or the empty user password
    /// does not match the `/U` entry.
    #[allow(clippy::too_many_arguments)]
    pub fn new_standard(
        v: i64,
        r: i64,
        length_bits: u32,
        p: i32,
        o_val: &[u8],
        u_val: &[u8],
        id0: &[u8],
        encrypt_metadata: bool,
        stm_method: CryptMethod,
        str_method: CryptMethod,
        encrypt_obj_num: u32,
    ) -> Option<Self> {
        if !(1..=4).contains(&v) || !(2..=4).contains(&r) {
            return None;
        }
        if o_val.len() < 32 || u_val.len() < 32 {
            return None;
        }

        let key_len = if v == 1 {
            5usize
        } else {
            (length_bits / 8).clamp(5, 16) as usize
        };

        // ISO 32000-1 §7.6.3.3 Algorithm 2: Computing the encryption key (empty password).
        let mut hash_in = Vec::with_capacity(32 + 32 + 4 + id0.len() + 4);
        hash_in.extend_from_slice(&PDF_PASSWORD_PADDING);
        hash_in.extend_from_slice(&o_val[..32]);
        hash_in.extend_from_slice(&p.to_le_bytes());
        hash_in.extend_from_slice(id0);
        if r >= 4 && !encrypt_metadata {
            hash_in.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        }

        let mut h = md5(&hash_in);
        if r >= 3 {
            for _ in 0..50 {
                h = md5(&h[..key_len]);
            }
        }

        // Verify empty user password against /U (Algorithms 4 and 5).
        if r == 2 {
            let computed = rc4(&h[..key_len], &PDF_PASSWORD_PADDING);
            if computed.as_slice() != &u_val[..32] {
                return None;
            }
        } else {
            let mut d_in = Vec::with_capacity(32 + id0.len());
            d_in.extend_from_slice(&PDF_PASSWORD_PADDING);
            d_in.extend_from_slice(id0);
            let mut d = md5(&d_in);
            for i in 0u8..20 {
                let mut k_i = [0u8; 16];
                for j in 0..key_len {
                    k_i[j] = h[j] ^ i;
                }
                let next = rc4(&k_i[..key_len], &d);
                d.copy_from_slice(&next);
            }
            if d != u_val[..16] {
                return None;
            }
        }

        let mut file_key = [0u8; 16];
        file_key[..key_len].copy_from_slice(&h[..key_len]);

        Some(Self {
            file_key,
            key_len: key_len as u8,
            stm_method,
            str_method,
            encrypt_obj_num,
        })
    }

    /// ISO 32000-1 §7.6.2 Algorithm 1: Derives the per-object encryption key.
    fn object_key(&self, obj_ref: ObjRef, is_aes: bool) -> ([u8; 16], usize) {
        let n = self.key_len as usize;
        let mut buf = Vec::with_capacity(n + 9);
        buf.extend_from_slice(&self.file_key[..n]);
        let obj_bytes = obj_ref.num.to_le_bytes();
        buf.extend_from_slice(&obj_bytes[0..3]);
        let gen_bytes = obj_ref.generation.to_le_bytes();
        buf.extend_from_slice(&gen_bytes[0..2]);
        if is_aes {
            buf.extend_from_slice(b"sAlT");
        }
        let h = md5(&buf);
        (h, (n + 5).min(16))
    }

    /// Decrypts the raw bytes of an indirect stream object.
    pub fn decrypt_stream(&self, obj_ref: ObjRef, data: &[u8]) -> Result<Vec<u8>, PdfError> {
        match self.stm_method {
            CryptMethod::None => Ok(data.to_vec()),
            CryptMethod::Rc4 => {
                let (key, key_len) = self.object_key(obj_ref, false);
                Ok(rc4(&key[..key_len], data))
            }
            CryptMethod::Aes128 => {
                let (key, _key_len) = self.object_key(obj_ref, true);
                aes128_cbc_decrypt(&key, data)
            }
        }
    }

    /// Decrypts the raw bytes of a PDF string inside an indirect object.
    pub fn decrypt_string(&self, obj_ref: ObjRef, data: &[u8]) -> Result<Vec<u8>, PdfError> {
        match self.str_method {
            CryptMethod::None => Ok(data.to_vec()),
            CryptMethod::Rc4 => {
                let (key, key_len) = self.object_key(obj_ref, false);
                Ok(rc4(&key[..key_len], data))
            }
            CryptMethod::Aes128 => {
                let (key, _key_len) = self.object_key(obj_ref, true);
                aes128_cbc_decrypt(&key, data)
            }
        }
    }

    /// Returns the indirect object number of the `/Encrypt` dictionary itself
    /// (which must not be decrypted).
    #[inline]
    pub fn encrypt_obj_num(&self) -> u32 {
        self.encrypt_obj_num
    }
}

// =============================================================================
// RFC 1321 MD5
// =============================================================================

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// Computes the RFC 1321 MD5 digest of `data`.
pub(crate) fn md5(data: &[u8]) -> [u8; 16] {
    let mut a0: u32 = 0x6745_2301;
    let mut b0: u32 = 0xefcd_ab89;
    let mut c0: u32 = 0x98ba_dcfe;
    let mut d0: u32 = 0x1032_5476;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let pad_len = (56usize.wrapping_sub(data.len() + 1)) % 64;
    let total_len = data.len() + 1 + pad_len + 8;

    let mut msg = Vec::with_capacity(total_len);
    msg.extend_from_slice(data);
    msg.push(0x80);
    msg.resize(data.len() + 1 + pad_len, 0);
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let mut m = [0u32; 16];
    for chunk in msg.as_chunks::<64>().0 {
        for (i, word) in m.iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }

        let mut a = a0;
        let mut b = b0;
        let mut c = c0;
        let mut d = d0;

        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
            a = temp;
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

// =============================================================================
// RC4
// =============================================================================

/// Encrypts or decrypts `data` using RC4 with `key`.
///
/// If `key` is empty, returns a copy of `data` unchanged.
pub(crate) fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }

    let mut s = [0u8; 256];
    for (i, slot) in s.iter_mut().enumerate() {
        *slot = i as u8;
    }

    let mut j: u8 = 0;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }

    let mut out = Vec::with_capacity(data.len());
    let mut i: u8 = 0;
    let mut j: u8 = 0;
    for &byte in data {
        i = i.wrapping_add(1);
        j = j.wrapping_add(s[i as usize]);
        s.swap(i as usize, j as usize);
        let k = s[s[i as usize].wrapping_add(s[j as usize]) as usize];
        out.push(byte ^ k);
    }
    out
}

// =============================================================================
// FIPS 197 AES-128-CBC
// =============================================================================

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const AES_RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline]
fn xtime(a: u8) -> u8 {
    (a << 1) ^ (((a >> 7) & 1) * 0x1b)
}

#[inline]
fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if b & 1 != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

fn aes128_expand_key(key: &[u8; 16]) -> [[u8; 16]; 11] {
    let mut rk = [[0u8; 16]; 11];
    rk[0] = *key;
    for r in 1..=10 {
        let prev = rk[r - 1];
        let mut t = [
            AES_SBOX[prev[13] as usize] ^ AES_RCON[r - 1],
            AES_SBOX[prev[14] as usize],
            AES_SBOX[prev[15] as usize],
            AES_SBOX[prev[12] as usize],
        ];
        for i in 0..4 {
            rk[r][i] = prev[i] ^ t[i];
            t[i] = rk[r][i];
        }
        for i in 4..8 {
            rk[r][i] = prev[i] ^ rk[r][i - 4];
        }
        for i in 8..12 {
            rk[r][i] = prev[i] ^ rk[r][i - 4];
        }
        for i in 12..16 {
            rk[r][i] = prev[i] ^ rk[r][i - 4];
        }
    }
    rk
}

#[inline]
fn add_round_key(state: &mut [u8; 16], round_key: &[u8; 16]) {
    for i in 0..16 {
        state[i] ^= round_key[i];
    }
}

fn inv_shift_rows(s: &mut [u8; 16]) {
    // Row 1: shift right by 1
    let t = s[13];
    s[13] = s[9];
    s[9] = s[5];
    s[5] = s[1];
    s[1] = t;
    // Row 2: shift right by 2
    s.swap(2, 10);
    s.swap(6, 14);
    // Row 3: shift right by 3 (left by 1)
    let t = s[3];
    s[3] = s[7];
    s[7] = s[11];
    s[11] = s[15];
    s[15] = t;
}

fn inv_mix_columns(s: &mut [u8; 16]) {
    for col in 0..4 {
        let i = col * 4;
        let a0 = s[i];
        let a1 = s[i + 1];
        let a2 = s[i + 2];
        let a3 = s[i + 3];
        s[i] = gmul(a0, 0x0e) ^ gmul(a1, 0x0b) ^ gmul(a2, 0x0d) ^ gmul(a3, 0x09);
        s[i + 1] = gmul(a0, 0x09) ^ gmul(a1, 0x0e) ^ gmul(a2, 0x0b) ^ gmul(a3, 0x0d);
        s[i + 2] = gmul(a0, 0x0d) ^ gmul(a1, 0x09) ^ gmul(a2, 0x0e) ^ gmul(a3, 0x0b);
        s[i + 3] = gmul(a0, 0x0b) ^ gmul(a1, 0x0d) ^ gmul(a2, 0x09) ^ gmul(a3, 0x0e);
    }
}

fn aes128_decrypt_block(rk: &[[u8; 16]; 11], block: &[u8]) -> [u8; 16] {
    let mut s = [0u8; 16];
    s.copy_from_slice(&block[..16]);

    add_round_key(&mut s, &rk[10]);
    for r in (1..10).rev() {
        inv_shift_rows(&mut s);
        for b in &mut s {
            *b = AES_INV_SBOX[*b as usize];
        }
        add_round_key(&mut s, &rk[r]);
        inv_mix_columns(&mut s);
    }
    inv_shift_rows(&mut s);
    for b in &mut s {
        *b = AES_INV_SBOX[*b as usize];
    }
    add_round_key(&mut s, &rk[0]);
    s
}

/// Decrypts an AES-128-CBC ciphertext whose first 16 bytes are the IV, stripping PKCS#7 padding.
pub(crate) fn aes128_cbc_decrypt(key: &[u8; 16], data: &[u8]) -> Result<Vec<u8>, PdfError> {
    if data.len() < 16 || !(data.len() - 16).is_multiple_of(16) {
        return Err(PdfError::FilterError("invalid aes ciphertext length"));
    }
    if data.len() == 16 {
        return Ok(Vec::new());
    }

    let rk = aes128_expand_key(key);
    let mut prev: &[u8] = &data[0..16];
    let mut out = Vec::with_capacity(data.len() - 16);

    for block in data[16..].as_chunks::<16>().0 {
        let mut dec = aes128_decrypt_block(&rk, block);
        for i in 0..16 {
            dec[i] ^= prev[i];
        }
        out.extend_from_slice(&dec);
        prev = block.as_slice();
    }

    if let Some(&last) = out.last() {
        let pad = last as usize;
        if (1..=16).contains(&pad)
            && pad <= out.len()
            && out[out.len() - pad..].iter().all(|&b| b as usize == pad)
        {
            out.truncate(out.len() - pad);
        }
    }

    Ok(out)
}

#[cfg(test)]
fn shift_rows(s: &mut [u8; 16]) {
    // Row 1: shift left by 1
    let t = s[1];
    s[1] = s[5];
    s[5] = s[9];
    s[9] = s[13];
    s[13] = t;
    // Row 2: shift left by 2
    s.swap(2, 10);
    s.swap(6, 14);
    // Row 3: shift left by 3 (right by 1)
    let t = s[15];
    s[15] = s[11];
    s[11] = s[7];
    s[7] = s[3];
    s[3] = t;
}

#[cfg(test)]
fn mix_columns(s: &mut [u8; 16]) {
    for col in 0..4 {
        let i = col * 4;
        let a0 = s[i];
        let a1 = s[i + 1];
        let a2 = s[i + 2];
        let a3 = s[i + 3];
        s[i] = gmul(a0, 2) ^ gmul(a1, 3) ^ a2 ^ a3;
        s[i + 1] = a0 ^ gmul(a1, 2) ^ gmul(a2, 3) ^ a3;
        s[i + 2] = a0 ^ a1 ^ gmul(a2, 2) ^ gmul(a3, 3);
        s[i + 3] = gmul(a0, 3) ^ a1 ^ a2 ^ gmul(a3, 2);
    }
}

#[cfg(test)]
fn aes128_encrypt_block(rk: &[[u8; 16]; 11], block: &[u8; 16]) -> [u8; 16] {
    let mut s = *block;
    add_round_key(&mut s, &rk[0]);
    for round_key in rk.iter().take(10).skip(1) {
        for b in &mut s {
            *b = AES_SBOX[*b as usize];
        }
        shift_rows(&mut s);
        mix_columns(&mut s);
        add_round_key(&mut s, round_key);
    }
    for b in &mut s {
        *b = AES_SBOX[*b as usize];
    }
    shift_rows(&mut s);
    add_round_key(&mut s, &rk[10]);
    s
}

#[cfg(test)]
fn aes128_cbc_encrypt(key: &[u8; 16], iv: &[u8; 16], plaintext: &[u8]) -> Vec<u8> {
    let rk = aes128_expand_key(key);
    let pad = 16 - (plaintext.len() % 16);
    let mut padded = Vec::with_capacity(plaintext.len() + pad);
    padded.extend_from_slice(plaintext);
    padded.resize(plaintext.len() + pad, pad as u8);

    let mut out = Vec::with_capacity(16 + padded.len());
    out.extend_from_slice(iv);
    let mut prev = *iv;
    for chunk in padded.as_chunks::<16>().0 {
        let mut block = [0u8; 16];
        for i in 0..16 {
            block[i] = chunk[i] ^ prev[i];
        }
        let enc = aes128_encrypt_block(&rk, &block);
        out.extend_from_slice(&enc);
        prev = enc;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
            s.push(char::from_digit((b & 0xf) as u32, 16).unwrap());
        }
        s
    }

    fn compute_file_key(
        o_val: &[u8; 32],
        p: i32,
        id0: &[u8],
        r: i64,
        key_len: usize,
        encrypt_metadata: bool,
    ) -> [u8; 16] {
        let mut hash_in = Vec::with_capacity(32 + 32 + 4 + id0.len() + 4);
        hash_in.extend_from_slice(&PDF_PASSWORD_PADDING);
        hash_in.extend_from_slice(o_val);
        hash_in.extend_from_slice(&p.to_le_bytes());
        hash_in.extend_from_slice(id0);
        if r >= 4 && !encrypt_metadata {
            hash_in.extend_from_slice(&[0xFF; 4]);
        }
        let mut h = md5(&hash_in);
        if r >= 3 {
            for _ in 0..50 {
                h = md5(&h[..key_len]);
            }
        }
        h
    }

    fn compute_u_r3(file_key: &[u8; 16], key_len: usize, id0: &[u8]) -> [u8; 32] {
        let mut d_in = Vec::with_capacity(32 + id0.len());
        d_in.extend_from_slice(&PDF_PASSWORD_PADDING);
        d_in.extend_from_slice(id0);
        let mut d = md5(&d_in);
        for i in 0u8..20 {
            let mut k_i = [0u8; 16];
            for j in 0..key_len {
                k_i[j] = file_key[j] ^ i;
            }
            let next = rc4(&k_i[..key_len], &d);
            d.copy_from_slice(&next);
        }
        let mut u = [0u8; 32];
        u[..16].copy_from_slice(&d);
        u
    }

    #[test]
    fn md5_rfc1321_vectors() {
        assert_eq!(to_hex(&md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(to_hex(&md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            to_hex(&md5(b"message digest")),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
    }

    #[test]
    fn rc4_known_vector() {
        let ct = rc4(b"Key", b"Plaintext");
        assert_eq!(to_hex(&ct), "bbf316e8d940af0ad3");
        assert_eq!(rc4(b"Key", &ct), b"Plaintext");
        assert_eq!(rc4(b"", b"unchanged"), b"unchanged");
    }

    #[test]
    fn aes128_fips197_block_vector() {
        let key: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let pt: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let expected_ct = "69c4e0d86a7b0430d8cdb78070b4c55a";
        let rk = aes128_expand_key(&key);
        let ct = aes128_encrypt_block(&rk, &pt);
        assert_eq!(to_hex(&ct), expected_ct);
        assert_eq!(aes128_decrypt_block(&rk, &ct), pt);
    }

    #[test]
    fn aes128_cbc_edge_cases() {
        let key = [0x42u8; 16];
        assert!(aes128_cbc_decrypt(&key, &[0u8; 15]).is_err());
        assert!(aes128_cbc_decrypt(&key, &[0u8; 17]).is_err());
        assert_eq!(
            aes128_cbc_decrypt(&key, &[0u8; 16]).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn pdf_r3_rc4_roundtrip() {
        let o_val = [0xAAu8; 32];
        let p = -4i32;
        let id0 = b"0123456789abcdef";
        let key_len = 16usize;
        let file_key = compute_file_key(&o_val, p, id0, 3, key_len, true);
        let u_val = compute_u_r3(&file_key, key_len, id0);

        let crypto = PdfCrypto::new_standard(
            2,
            3,
            128,
            p,
            &o_val,
            &u_val,
            id0,
            true,
            CryptMethod::Rc4,
            CryptMethod::Rc4,
            7,
        )
        .expect("R=3 empty password auth should succeed");
        assert_eq!(crypto.encrypt_obj_num(), 7);

        let obj_ref = ObjRef {
            num: 4,
            generation: 0,
        };
        let (obj_key, obj_key_len) = crypto.object_key(obj_ref, false);
        let msg = b"BT /F1 12 Tf (Hello RC4) Tj ET";
        let enc = rc4(&obj_key[..obj_key_len], msg);
        assert_eq!(crypto.decrypt_stream(obj_ref, &enc).unwrap(), msg);
        assert_eq!(crypto.decrypt_string(obj_ref, &enc).unwrap(), msg);
    }

    #[test]
    fn pdf_r4_aes128_roundtrip() {
        let o_val = [0x55u8; 32];
        let p = -3904i32;
        let id0 = b"fedcba9876543210";
        let key_len = 16usize;
        let file_key = compute_file_key(&o_val, p, id0, 4, key_len, true);
        let u_val = compute_u_r3(&file_key, key_len, id0);

        let crypto = PdfCrypto::new_standard(
            4,
            4,
            128,
            p,
            &o_val,
            &u_val,
            id0,
            true,
            CryptMethod::Aes128,
            CryptMethod::Aes128,
            12,
        )
        .expect("R=4 empty password auth should succeed");
        assert_eq!(crypto.encrypt_obj_num(), 12);

        let obj_ref = ObjRef {
            num: 9,
            generation: 2,
        };
        let (obj_key, _) = crypto.object_key(obj_ref, true);
        let iv = [0x11u8; 16];
        let msg = b"Hello AES-128-CBC in PDF R=4!";
        let enc = aes128_cbc_encrypt(&obj_key, &iv, msg);
        assert_eq!(crypto.decrypt_stream(obj_ref, &enc).unwrap(), msg);
        assert_eq!(crypto.decrypt_string(obj_ref, &enc).unwrap(), msg);
    }
}
