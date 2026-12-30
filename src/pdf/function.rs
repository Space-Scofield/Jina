//! Zero-dependency PDF Functions (ISO 32000-1 §7.10):
//! Type 0 (Sampled), Type 2 (Exponential), Type 3 (Stitching), and Type 4 (PostScript Calculator).

use crate::PdfError;
use crate::arena::PageArena;
use crate::pdf::object::{DictEntry, PdfDoc, PdfObj};

const MAX_FUNC_INPUTS: usize = 8;
const MAX_FUNC_OUTPUTS: usize = 16;
const MAX_FUNC_DEPTH: u32 = 8;
const MAX_SAMPLE_BYTES: usize = 8 * 1024 * 1024;
const MAX_STITCH_FUNCS: usize = 8192;
const MAX_PS_STACK: usize = 256;
const MAX_PS_STEPS: usize = 100_000;
const MAX_PS_OPS: usize = 100_000;

/// Parsed PDF function ready for fast repeated evaluation.
#[derive(Debug, Clone)]
pub struct PdfFunction {
    domain: Vec<(f32, f32)>,
    range: Option<Vec<(f32, f32)>>,
    kind: FunctionKind,
}

#[derive(Debug, Clone)]
enum FunctionKind {
    Sampled {
        sizes: Vec<usize>,
        encode: Vec<(f32, f32)>,
        decode: Vec<(f32, f32)>,
        max_sample: f32,
        samples: Vec<u16>,
    },
    Exponential {
        c0: Vec<f32>,
        c1: Vec<f32>,
        n: f32,
    },
    Stitching {
        funcs: Vec<PdfFunction>,
        bounds: Vec<f32>,
        encode: Vec<(f32, f32)>,
    },
    PostScript {
        ops: Vec<PsOp>,
    },
}

#[derive(Debug, Clone, Copy)]
enum PsOp {
    Num(f32),
    Bool(bool),
    /// Jump if top-of-stack bool is `false` to `target` (after `{ ... }`).
    JumpIfFalse(usize),
    /// Unconditional jump to `target` (skipping `else` branch).
    Jump(usize),
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    And,
    Bitshift,
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Xor,
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
}

fn read_f32_array<'d, 'a>(
    doc: &PdfDoc<'d>,
    dict: &'a [DictEntry<'a>],
    backing: &'a [u8],
    key: &[u8],
    arena: &'a PageArena,
) -> Result<Option<Vec<f32>>, PdfError>
where
    'd: 'a,
{
    let Some(raw) = PdfObj::dict_get_raw(dict, backing, key) else {
        return Ok(None);
    };
    let res = doc.resolve_obj(raw, backing, arena)?;
    let Some(arr) = res.obj.as_array() else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(arr.len());
    for &elem in arr {
        let er = doc.resolve_obj(elem, res.backing, arena)?;
        let v = er.obj.as_f64().ok_or(PdfError::InvalidObject)? as f32;
        if !v.is_finite() {
            return Err(PdfError::InvalidObject);
        }
        out.push(v);
    }
    Ok(Some(out))
}

fn pairs_from_flat(flat: &[f32]) -> Result<Vec<(f32, f32)>, PdfError> {
    if !flat.len().is_multiple_of(2) {
        return Err(PdfError::InvalidObject);
    }
    Ok(flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| (c[0], c[1]))
        .collect())
}

/// Parses a PDF Function dictionary or stream object (Types 0, 2, 3, or 4).
pub fn parse_pdf_function<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
) -> Result<PdfFunction, PdfError>
where
    'd: 'a,
{
    parse_pdf_function_inner(doc, obj, backing, arena, 0)
}

fn parse_pdf_function_inner<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
    depth: u32,
) -> Result<PdfFunction, PdfError>
where
    'd: 'a,
{
    if depth > MAX_FUNC_DEPTH {
        return Err(PdfError::RecursionLimitExceeded);
    }
    let resolved = doc.resolve_obj(obj, backing, arena)?;
    let (dict, stm_opt) = match resolved.obj {
        PdfObj::Dict(d) => (d, None),
        PdfObj::Stream(s) => (s.dict, Some(s)),
        _ => return Err(PdfError::InvalidObject),
    };
    let d_back = resolved.backing;

    let ft_raw =
        PdfObj::dict_get_raw(dict, d_back, b"FunctionType").ok_or(PdfError::InvalidObject)?;
    let ft_res = doc.resolve_obj(ft_raw, d_back, arena)?;
    let func_type = ft_res.obj.as_int().ok_or(PdfError::InvalidObject)?;

    let domain_flat =
        read_f32_array(doc, dict, d_back, b"Domain", arena)?.ok_or(PdfError::InvalidObject)?;
    let domain = pairs_from_flat(&domain_flat)?;
    if domain.is_empty() || domain.len() > MAX_FUNC_INPUTS {
        return Err(PdfError::InvalidObject);
    }
    let range = match read_f32_array(doc, dict, d_back, b"Range", arena)? {
        Some(flat) => {
            let p = pairs_from_flat(&flat)?;
            if p.is_empty() || p.len() > MAX_FUNC_OUTPUTS {
                return Err(PdfError::InvalidObject);
            }
            Some(p)
        }
        None => None,
    };

    let kind = match func_type {
        0 => {
            let stm = stm_opt.ok_or(PdfError::InvalidObject)?;
            let r = range.as_ref().ok_or(PdfError::InvalidObject)?;
            let sizes_flat = read_f32_array(doc, dict, d_back, b"Size", arena)?
                .ok_or(PdfError::InvalidObject)?;
            if sizes_flat.len() != domain.len() {
                return Err(PdfError::InvalidObject);
            }
            let mut sizes = Vec::with_capacity(sizes_flat.len());
            let mut total_points = 1usize;
            for &sf in &sizes_flat {
                let s = (sf.round() as i64).max(0) as usize;
                if s == 0 {
                    return Err(PdfError::InvalidObject);
                }
                total_points = total_points
                    .checked_mul(s)
                    .ok_or(PdfError::OutputLimitExceeded)?;
                sizes.push(s);
            }
            let total_samples = total_points
                .checked_mul(r.len())
                .ok_or(PdfError::OutputLimitExceeded)?;
            if total_samples > MAX_SAMPLE_BYTES / 2 {
                return Err(PdfError::OutputLimitExceeded);
            }

            let bps_raw = PdfObj::dict_get_raw(dict, d_back, b"BitsPerSample")
                .ok_or(PdfError::InvalidObject)?;
            let bps_res = doc.resolve_obj(bps_raw, d_back, arena)?;
            let bps = bps_res.obj.as_int().ok_or(PdfError::InvalidObject)? as usize;
            if !matches!(bps, 1 | 2 | 4 | 8 | 12 | 16) {
                return Err(PdfError::InvalidObject);
            }
            let encode = match read_f32_array(doc, dict, d_back, b"Encode", arena)? {
                Some(flat) => pairs_from_flat(&flat)?,
                None => sizes.iter().map(|&s| (0.0, (s - 1) as f32)).collect(),
            };
            let decode = match read_f32_array(doc, dict, d_back, b"Decode", arena)? {
                Some(flat) => pairs_from_flat(&flat)?,
                None => r.clone(),
            };
            if encode.len() != domain.len() || decode.len() != r.len() {
                return Err(PdfError::InvalidObject);
            }

            let raw = doc.decode_stream(stm, d_back, arena, MAX_SAMPLE_BYTES)?;
            let samples = unpack_samples(&raw, bps, total_samples)?;
            let max_sample = ((1u32 << bps) - 1) as f32;
            FunctionKind::Sampled {
                sizes,
                encode,
                decode,
                max_sample,
                samples,
            }
        }
        2 => {
            let c0 = read_f32_array(doc, dict, d_back, b"C0", arena)?.unwrap_or_else(|| vec![0.0]);
            let c1 = read_f32_array(doc, dict, d_back, b"C1", arena)?.unwrap_or_else(|| vec![1.0]);
            if c0.is_empty() || c0.len() != c1.len() || c0.len() > MAX_FUNC_OUTPUTS {
                return Err(PdfError::InvalidObject);
            }
            let n_raw = PdfObj::dict_get_raw(dict, d_back, b"N").ok_or(PdfError::InvalidObject)?;
            let n_res = doc.resolve_obj(n_raw, d_back, arena)?;
            let n = n_res.obj.as_f64().ok_or(PdfError::InvalidObject)? as f32;
            if !n.is_finite() {
                return Err(PdfError::InvalidObject);
            }
            FunctionKind::Exponential { c0, c1, n }
        }
        3 => {
            let funcs_raw =
                PdfObj::dict_get_raw(dict, d_back, b"Functions").ok_or(PdfError::InvalidObject)?;
            let funcs_res = doc.resolve_obj(funcs_raw, d_back, arena)?;
            let funcs_arr = funcs_res.obj.as_array().ok_or(PdfError::InvalidObject)?;
            if funcs_arr.is_empty() || funcs_arr.len() > MAX_STITCH_FUNCS {
                return Err(PdfError::InvalidObject);
            }
            let mut funcs = Vec::with_capacity(funcs_arr.len());
            for &f_obj in funcs_arr {
                funcs.push(parse_pdf_function_inner(
                    doc,
                    f_obj,
                    funcs_res.backing,
                    arena,
                    depth + 1,
                )?);
            }
            let bounds = read_f32_array(doc, dict, d_back, b"Bounds", arena)?.unwrap_or_default();
            let encode_flat = read_f32_array(doc, dict, d_back, b"Encode", arena)?
                .ok_or(PdfError::InvalidObject)?;
            let encode = pairs_from_flat(&encode_flat)?;
            if bounds.len() + 1 != funcs.len() || encode.len() != funcs.len() {
                return Err(PdfError::InvalidObject);
            }
            FunctionKind::Stitching {
                funcs,
                bounds,
                encode,
            }
        }
        4 => {
            let stm = stm_opt.ok_or(PdfError::InvalidObject)?;
            if range.is_none() {
                return Err(PdfError::InvalidObject);
            }
            let code = doc.decode_stream(stm, d_back, arena, 4 * 1024 * 1024)?;
            let ops = compile_ps4(&code)?;
            FunctionKind::PostScript { ops }
        }
        _ => return Err(PdfError::InvalidObject),
    };

    Ok(PdfFunction {
        domain,
        range,
        kind,
    })
}

fn unpack_samples(raw: &[u8], bps: usize, count: usize) -> Result<Vec<u16>, PdfError> {
    let mut out = Vec::with_capacity(count);
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    let mut pos = 0usize;
    let mask = (1u64 << bps) - 1;
    for _ in 0..count {
        while bits < bps {
            let &b = raw.get(pos).ok_or(PdfError::UnexpectedEof)?;
            pos += 1;
            bit_buf = (bit_buf << 8) | u64::from(b);
            bits += 8;
        }
        bits -= bps;
        let val = (bit_buf >> bits) & mask;
        out.push(val as u16);
    }
    Ok(out)
}

fn compile_ps4(code: &[u8]) -> Result<Vec<PsOp>, PdfError> {
    compile_ps4_scan(code)
}

#[derive(Clone)]
enum PsToken {
    Num(f32),
    Name([u8; 16], u8),
    LBrace,
    RBrace,
}

fn tokenize_ps4(code: &[u8]) -> Result<Vec<PsToken>, PdfError> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < code.len() {
        let b = code[p];
        if matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20) {
            p += 1;
            continue;
        }
        if b == b'%' {
            while p < code.len() && code[p] != b'\n' && code[p] != b'\r' {
                p += 1;
            }
            continue;
        }
        if b == b'{' {
            out.push(PsToken::LBrace);
            p += 1;
            continue;
        }
        if b == b'}' {
            out.push(PsToken::RBrace);
            p += 1;
            continue;
        }
        let start = p;
        while p < code.len()
            && !matches!(
                code[p],
                0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20 | b'{' | b'}' | b'%'
            )
        {
            p += 1;
        }
        let word = &code[start..p];
        if word.is_empty() {
            continue;
        }
        if let Ok(s) = core::str::from_utf8(word)
            && let Ok(v) = s.parse::<f32>()
            && v.is_finite()
        {
            out.push(PsToken::Num(v));
        } else {
            let mut buf = [0u8; 16];
            let ln = word.len().min(16);
            buf[..ln].copy_from_slice(&word[..ln]);
            out.push(PsToken::Name(buf, ln as u8));
        }
        if out.len() > MAX_PS_OPS {
            return Err(PdfError::OutputLimitExceeded);
        }
    }
    Ok(out)
}

fn compile_ps4_scan(code: &[u8]) -> Result<Vec<PsOp>, PdfError> {
    let toks = tokenize_ps4(code)?;
    if toks.is_empty() {
        return Err(PdfError::InvalidObject);
    }
    let mut pos = 0usize;
    if !matches!(toks.first(), Some(PsToken::LBrace)) {
        return Err(PdfError::InvalidObject);
    }
    pos += 1;
    let ops = compile_ps4_block(&toks, &mut pos, 0)?;
    Ok(ops)
}

fn compile_ps4_block(toks: &[PsToken], pos: &mut usize, depth: u32) -> Result<Vec<PsOp>, PdfError> {
    if depth > 64 {
        return Err(PdfError::RecursionLimitExceeded);
    }
    let mut out = Vec::new();
    let mut pending_blocks: Vec<Vec<PsOp>> = Vec::new();

    while *pos < toks.len() {
        let tok = toks[*pos].clone();
        *pos += 1;
        match tok {
            PsToken::LBrace => {
                let blk = compile_ps4_block(toks, pos, depth + 1)?;
                pending_blocks.push(blk);
            }
            PsToken::RBrace => {
                return Ok(out);
            }
            PsToken::Num(v) => {
                out.push(PsOp::Num(v));
            }
            PsToken::Name(buf, len) => {
                let name = &buf[..len as usize];
                match name {
                    b"if" => {
                        let then_blk = pending_blocks.pop().ok_or(PdfError::InvalidObject)?;
                        let jump_idx = out.len();
                        out.push(PsOp::JumpIfFalse(0));
                        out.extend_from_slice(&then_blk);
                        let after = out.len();
                        out[jump_idx] = PsOp::JumpIfFalse(after);
                    }
                    b"ifelse" => {
                        let else_blk = pending_blocks.pop().ok_or(PdfError::InvalidObject)?;
                        let then_blk = pending_blocks.pop().ok_or(PdfError::InvalidObject)?;
                        let jfalse_idx = out.len();
                        out.push(PsOp::JumpIfFalse(0));
                        out.extend_from_slice(&then_blk);
                        let jend_idx = out.len();
                        out.push(PsOp::Jump(0));
                        let else_start = out.len();
                        out.extend_from_slice(&else_blk);
                        let after = out.len();
                        out[jfalse_idx] = PsOp::JumpIfFalse(else_start);
                        out[jend_idx] = PsOp::Jump(after);
                    }
                    b"true" => out.push(PsOp::Bool(true)),
                    b"false" => out.push(PsOp::Bool(false)),
                    b"abs" => out.push(PsOp::Abs),
                    b"add" => out.push(PsOp::Add),
                    b"atan" => out.push(PsOp::Atan),
                    b"ceiling" => out.push(PsOp::Ceiling),
                    b"cos" => out.push(PsOp::Cos),
                    b"cvi" => out.push(PsOp::Cvi),
                    b"cvr" => out.push(PsOp::Cvr),
                    b"div" => out.push(PsOp::Div),
                    b"exp" => out.push(PsOp::Exp),
                    b"floor" => out.push(PsOp::Floor),
                    b"idiv" => out.push(PsOp::Idiv),
                    b"ln" => out.push(PsOp::Ln),
                    b"log" => out.push(PsOp::Log),
                    b"mod" => out.push(PsOp::Mod),
                    b"mul" => out.push(PsOp::Mul),
                    b"neg" => out.push(PsOp::Neg),
                    b"round" => out.push(PsOp::Round),
                    b"sin" => out.push(PsOp::Sin),
                    b"sqrt" => out.push(PsOp::Sqrt),
                    b"sub" => out.push(PsOp::Sub),
                    b"truncate" => out.push(PsOp::Truncate),
                    b"and" => out.push(PsOp::And),
                    b"bitshift" => out.push(PsOp::Bitshift),
                    b"eq" => out.push(PsOp::Eq),
                    b"ge" => out.push(PsOp::Ge),
                    b"gt" => out.push(PsOp::Gt),
                    b"le" => out.push(PsOp::Le),
                    b"lt" => out.push(PsOp::Lt),
                    b"ne" => out.push(PsOp::Ne),
                    b"not" => out.push(PsOp::Not),
                    b"or" => out.push(PsOp::Or),
                    b"xor" => out.push(PsOp::Xor),
                    b"copy" => out.push(PsOp::Copy),
                    b"dup" => out.push(PsOp::Dup),
                    b"exch" => out.push(PsOp::Exch),
                    b"index" => out.push(PsOp::Index),
                    b"pop" => out.push(PsOp::Pop),
                    b"roll" => out.push(PsOp::Roll),
                    _ => return Err(PdfError::InvalidObject),
                }
            }
        }
        if out.len() > MAX_PS_OPS {
            return Err(PdfError::OutputLimitExceeded);
        }
    }
    Ok(out)
}

#[inline]
fn lerp_clamp(x: f32, xmin: f32, xmax: f32, ymin: f32, ymax: f32) -> f32 {
    let denom = xmax - xmin;
    if denom.abs() <= 1e-12 {
        return ymin;
    }
    ymin + ((x - xmin) * (ymax - ymin) / denom)
}

impl PdfFunction {
    /// Returns the number of expected input values (`Domain.len() / 2`).
    #[inline]
    pub fn input_count(&self) -> usize {
        self.domain.len()
    }

    /// Returns the number of output values produced by this function.
    #[inline]
    pub fn output_count(&self) -> usize {
        if let Some(ref r) = self.range {
            return r.len();
        }
        match &self.kind {
            FunctionKind::Exponential { c0, .. } => c0.len(),
            FunctionKind::Stitching { funcs, .. } => funcs.first().map_or(0, Self::output_count),
            FunctionKind::Sampled { decode, .. } => decode.len(),
            FunctionKind::PostScript { .. } => 0,
        }
    }

    /// Evaluates the function for `inputs`, writing results into `out`, returning output count.
    pub fn eval(&self, inputs: &[f32], out: &mut [f32]) -> usize {
        let mut budget = MAX_PS_STEPS;
        self.eval_budgeted(inputs, out, &mut budget)
    }

    /// Evaluates the function consuming PostScript calculator steps from `step_budget`.
    pub fn eval_budgeted(&self, inputs: &[f32], out: &mut [f32], step_budget: &mut usize) -> usize {
        let mut clamped_in = [0.0f32; MAX_FUNC_INPUTS];
        let nin = self.domain.len().min(MAX_FUNC_INPUTS);
        for i in 0..nin {
            let (d0, d1) = self.domain[i];
            let v = inputs.get(i).copied().unwrap_or(d0);
            clamped_in[i] = v.clamp(d0.min(d1), d0.max(d1));
        }

        let nout = match &self.kind {
            FunctionKind::Exponential { c0, c1, n } => {
                let x = clamped_in[0];
                let count = c0.len().min(out.len());
                for i in 0..count {
                    let xp = if *n == 1.0 {
                        x
                    } else if x <= 0.0 && *n > 0.0 {
                        0.0
                    } else {
                        x.powf(*n)
                    };
                    out[i] = c0[i] + xp * (c1[i] - c0[i]);
                }
                count
            }
            FunctionKind::Stitching {
                funcs,
                bounds,
                encode,
            } => {
                let x = clamped_in[0];
                let k = bounds.partition_point(|&b| b <= x).min(funcs.len() - 1);
                let (d0, d1) = if funcs.len() == 1 {
                    self.domain[0]
                } else if k == 0 {
                    (self.domain[0].0, bounds[0])
                } else if k + 1 == funcs.len() {
                    (bounds[k - 1], self.domain[0].1)
                } else {
                    (bounds[k - 1], bounds[k])
                };
                let (e0, e1) = encode[k];
                let ex = lerp_clamp(x, d0, d1, e0, e1);
                funcs[k].eval_budgeted(&[ex], out, step_budget)
            }
            FunctionKind::Sampled {
                sizes,
                encode,
                decode,
                max_sample,
                samples,
            } => {
                let count = decode.len().min(out.len());
                let mut coords = [0.0f32; MAX_FUNC_INPUTS];
                for i in 0..nin {
                    let (d0, d1) = self.domain[i];
                    let (e0, e1) = encode[i];
                    let e = lerp_clamp(clamped_in[i], d0, d1, e0, e1);
                    coords[i] = e.clamp(0.0, (sizes[i] - 1) as f32);
                }
                // Multilinear interpolation over up to `nin` dimensions (exact for 1D..4D).
                let corners = 1usize << nin.min(8);
                let mut acc = [0.0f32; MAX_FUNC_OUTPUTS];
                for mask in 0..corners {
                    let mut weight = 1.0f32;
                    let mut flat_idx = 0usize;
                    for d in (0..nin).rev() {
                        let s = sizes[d];
                        let lo = (coords[d].floor() as usize).min(s - 1);
                        let hi = (lo + 1).min(s - 1);
                        let f = coords[d] - lo as f32;
                        let pick_hi = ((mask >> d) & 1) != 0;
                        let idx_d = if pick_hi {
                            weight *= f;
                            hi
                        } else {
                            weight *= 1.0 - f;
                            lo
                        };
                        flat_idx = flat_idx * s + idx_d;
                    }
                    if weight <= 0.0 {
                        continue;
                    }
                    let base = flat_idx * decode.len();
                    for (c, slot) in acc[..count].iter_mut().enumerate() {
                        if let Some(&smp) = samples.get(base + c) {
                            *slot += (f32::from(smp) / max_sample) * weight;
                        }
                    }
                }
                for i in 0..count {
                    let (dec0, dec1) = decode[i];
                    out[i] = dec0 + acc[i] * (dec1 - dec0);
                }
                count
            }
            FunctionKind::PostScript { ops } => {
                let Some(ref r) = self.range else {
                    return 0;
                };
                eval_ps4(ops, &clamped_in[..nin], out, r.len(), step_budget)
            }
        };

        if let Some(ref r) = self.range {
            for i in 0..nout.min(r.len()) {
                let (r0, r1) = r[i];
                out[i] = out[i].clamp(r0.min(r1), r0.max(r1));
            }
        }
        nout
    }
}

#[derive(Clone, Copy)]
enum PsVal {
    Num(f32),
    Bool(bool),
}

impl PsVal {
    #[inline]
    fn as_f32(self) -> f32 {
        match self {
            Self::Num(v) => v,
            Self::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    #[inline]
    fn as_i32(self) -> i32 {
        match self {
            Self::Num(v) => v as i32,
            Self::Bool(b) => i32::from(b),
        }
    }

    #[inline]
    fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Num(v) => v != 0.0,
        }
    }
}

fn eval_ps4(
    ops: &[PsOp],
    inputs: &[f32],
    out: &mut [f32],
    nout: usize,
    step_budget: &mut usize,
) -> usize {
    let mut stack = [PsVal::Num(0.0); MAX_PS_STACK];
    let mut sp = 0usize;
    for &inp in inputs {
        if sp < MAX_PS_STACK {
            stack[sp] = PsVal::Num(inp);
            sp += 1;
        }
    }

    let max_steps = (*step_budget).min(MAX_PS_STEPS);
    let mut pc = 0usize;
    let mut steps = 0usize;
    while pc < ops.len() && steps < max_steps {
        steps += 1;
        let op = ops[pc];
        pc += 1;
        match op {
            PsOp::Num(v) => {
                if sp >= MAX_PS_STACK {
                    break;
                }
                stack[sp] = PsVal::Num(v);
                sp += 1;
            }
            PsOp::Bool(b) => {
                if sp >= MAX_PS_STACK {
                    break;
                }
                stack[sp] = PsVal::Bool(b);
                sp += 1;
            }
            PsOp::JumpIfFalse(target) => {
                if sp == 0 {
                    break;
                }
                sp -= 1;
                if !stack[sp].as_bool() {
                    pc = target;
                }
            }
            PsOp::Jump(target) => pc = target,
            PsOp::Abs if sp >= 1 => stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().abs()),
            PsOp::Neg if sp >= 1 => stack[sp - 1] = PsVal::Num(-stack[sp - 1].as_f32()),
            PsOp::Ceiling if sp >= 1 => stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().ceil()),
            PsOp::Floor if sp >= 1 => stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().floor()),
            PsOp::Round if sp >= 1 => {
                stack[sp - 1] = PsVal::Num((stack[sp - 1].as_f32() + 0.5).floor());
            }
            PsOp::Truncate | PsOp::Cvi if sp >= 1 => {
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().trunc());
            }
            PsOp::Cvr if sp >= 1 => stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32()),
            PsOp::Sqrt if sp >= 1 => {
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().max(0.0).sqrt());
            }
            PsOp::Sin if sp >= 1 => {
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().to_radians().sin());
            }
            PsOp::Cos if sp >= 1 => {
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().to_radians().cos());
            }
            PsOp::Ln if sp >= 1 => {
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().max(1e-30).ln());
            }
            PsOp::Log if sp >= 1 => {
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().max(1e-30).log10());
            }
            PsOp::Add if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32() + stack[sp].as_f32());
            }
            PsOp::Sub if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32() - stack[sp].as_f32());
            }
            PsOp::Mul if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32() * stack[sp].as_f32());
            }
            PsOp::Div if sp >= 2 => {
                sp -= 1;
                let d = stack[sp].as_f32();
                stack[sp - 1] = PsVal::Num(if d == 0.0 {
                    0.0
                } else {
                    stack[sp - 1].as_f32() / d
                });
            }
            PsOp::Idiv if sp >= 2 => {
                sp -= 1;
                let d = stack[sp].as_i32();
                stack[sp - 1] = PsVal::Num(if d == 0 {
                    0.0
                } else {
                    (stack[sp - 1].as_i32().wrapping_div(d)) as f32
                });
            }
            PsOp::Mod if sp >= 2 => {
                sp -= 1;
                let d = stack[sp].as_i32();
                stack[sp - 1] = PsVal::Num(if d == 0 {
                    0.0
                } else {
                    (stack[sp - 1].as_i32().wrapping_rem(d)) as f32
                });
            }
            PsOp::Exp if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Num(stack[sp - 1].as_f32().powf(stack[sp].as_f32()));
            }
            PsOp::Atan if sp >= 2 => {
                sp -= 1;
                let num = stack[sp - 1].as_f32();
                let den = stack[sp].as_f32();
                let deg = num.atan2(den).to_degrees();
                stack[sp - 1] = PsVal::Num(if deg < 0.0 { deg + 360.0 } else { deg });
            }
            PsOp::Eq if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Bool(stack[sp - 1].as_f32() == stack[sp].as_f32());
            }
            PsOp::Ne if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Bool(stack[sp - 1].as_f32() != stack[sp].as_f32());
            }
            PsOp::Gt if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Bool(stack[sp - 1].as_f32() > stack[sp].as_f32());
            }
            PsOp::Ge if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Bool(stack[sp - 1].as_f32() >= stack[sp].as_f32());
            }
            PsOp::Lt if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Bool(stack[sp - 1].as_f32() < stack[sp].as_f32());
            }
            PsOp::Le if sp >= 2 => {
                sp -= 1;
                stack[sp - 1] = PsVal::Bool(stack[sp - 1].as_f32() <= stack[sp].as_f32());
            }
            PsOp::And if sp >= 2 => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = match (a, b) {
                    (PsVal::Bool(x), PsVal::Bool(y)) => PsVal::Bool(x && y),
                    _ => PsVal::Num((a.as_i32() & b.as_i32()) as f32),
                };
            }
            PsOp::Or if sp >= 2 => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = match (a, b) {
                    (PsVal::Bool(x), PsVal::Bool(y)) => PsVal::Bool(x || y),
                    _ => PsVal::Num((a.as_i32() | b.as_i32()) as f32),
                };
            }
            PsOp::Xor if sp >= 2 => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = match (a, b) {
                    (PsVal::Bool(x), PsVal::Bool(y)) => PsVal::Bool(x ^ y),
                    _ => PsVal::Num((a.as_i32() ^ b.as_i32()) as f32),
                };
            }
            PsOp::Not if sp >= 1 => {
                stack[sp - 1] = match stack[sp - 1] {
                    PsVal::Bool(x) => PsVal::Bool(!x),
                    PsVal::Num(v) => PsVal::Num((!(v as i32)) as f32),
                };
            }
            PsOp::Bitshift if sp >= 2 => {
                sp -= 1;
                let shift = stack[sp].as_i32();
                let val = stack[sp - 1].as_i32() as u32;
                let res = if shift >= 32 || shift <= -32 {
                    0u32
                } else if shift >= 0 {
                    val << (shift as u32)
                } else {
                    val >> ((-shift) as u32)
                };
                stack[sp - 1] = PsVal::Num((res as i32) as f32);
            }
            PsOp::Pop if sp >= 1 => sp -= 1,
            PsOp::Dup if (1..MAX_PS_STACK).contains(&sp) => {
                stack[sp] = stack[sp - 1];
                sp += 1;
            }
            PsOp::Exch if sp >= 2 => stack.swap(sp - 1, sp - 2),
            PsOp::Index if sp >= 1 => {
                sp -= 1;
                let idx = stack[sp].as_i32();
                if idx >= 0 && (idx as usize) < sp && sp < MAX_PS_STACK {
                    stack[sp] = stack[sp - 1 - idx as usize];
                    sp += 1;
                }
            }
            PsOp::Copy if sp >= 1 => {
                sp -= 1;
                let n = stack[sp].as_i32().max(0) as usize;
                if n <= sp && sp + n <= MAX_PS_STACK {
                    let start = sp - n;
                    for i in 0..n {
                        stack[sp + i] = stack[start + i];
                    }
                    sp += n;
                }
            }
            PsOp::Roll if sp >= 2 => {
                sp -= 2;
                let n = stack[sp].as_i32().max(0) as usize;
                let j = stack[sp + 1].as_i32();
                if n > 0 && n <= sp {
                    let k = j.rem_euclid(n as i32) as usize;
                    let slice = &mut stack[sp - n..sp];
                    slice.rotate_right(k);
                }
            }
            _ => {}
        }
    }

    *step_budget = step_budget.saturating_sub(steps);
    let count = nout.min(out.len()).min(sp);
    let base = sp - count;
    for i in 0..count {
        out[i] = stack[base + i].as_f32();
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_exponential_and_stitching() {
        let f_exp = PdfFunction {
            domain: vec![(0.0, 1.0)],
            range: Some(vec![(0.0, 1.0), (0.0, 1.0)]),
            kind: FunctionKind::Exponential {
                c0: vec![0.0, 1.0],
                c1: vec![1.0, 0.0],
                n: 2.0,
            },
        };
        let mut out = [0.0f32; 2];
        assert_eq!(f_exp.eval(&[0.5], &mut out), 2);
        assert!((out[0] - 0.25).abs() < 1e-5);
        assert!((out[1] - 0.75).abs() < 1e-5);

        let f_stitch = PdfFunction {
            domain: vec![(0.0, 1.0)],
            range: Some(vec![(0.0, 1.0)]),
            kind: FunctionKind::Stitching {
                funcs: vec![
                    PdfFunction {
                        domain: vec![(0.0, 1.0)],
                        range: Some(vec![(0.0, 1.0)]),
                        kind: FunctionKind::Exponential {
                            c0: vec![0.0],
                            c1: vec![0.5],
                            n: 1.0,
                        },
                    },
                    PdfFunction {
                        domain: vec![(0.0, 1.0)],
                        range: Some(vec![(0.0, 1.0)]),
                        kind: FunctionKind::Exponential {
                            c0: vec![0.5],
                            c1: vec![1.0],
                            n: 1.0,
                        },
                    },
                ],
                bounds: vec![0.5],
                encode: vec![(0.0, 1.0), (0.0, 1.0)],
            },
        };
        let mut s_out = [0.0f32; 1];
        f_stitch.eval(&[0.25], &mut s_out);
        assert!((s_out[0] - 0.25).abs() < 1e-5);
        f_stitch.eval(&[0.75], &mut s_out);
        assert!((s_out[0] - 0.75).abs() < 1e-5);
    }

    #[test]
    fn eval_sampled_and_ps4() {
        let f_smp = PdfFunction {
            domain: vec![(0.0, 1.0)],
            range: Some(vec![(0.0, 1.0)]),
            kind: FunctionKind::Sampled {
                sizes: vec![3],
                encode: vec![(0.0, 2.0)],
                decode: vec![(0.0, 1.0)],
                max_sample: 255.0,
                samples: vec![0, 128, 255],
            },
        };
        let mut out = [0.0f32; 1];
        f_smp.eval(&[0.5], &mut out);
        assert!((out[0] - 128.0 / 255.0).abs() < 1e-4);

        let ops = compile_ps4(b"{ dup 0.5 gt { pop 1 2 bitshift 4 div } { 1.0 exch sub } ifelse }")
            .unwrap();
        let f_ps = PdfFunction {
            domain: vec![(0.0, 1.0)],
            range: Some(vec![(0.0, 1.0)]),
            kind: FunctionKind::PostScript { ops },
        };
        f_ps.eval(&[0.8], &mut out);
        assert!((out[0] - 1.0).abs() < 1e-5);
        f_ps.eval(&[0.2], &mut out);
        assert!((out[0] - 0.8).abs() < 1e-5);

        let not_ops = compile_ps4(b"{ cvi 0 not -1 eq { 1 } { 0 } ifelse }").unwrap();
        let f_not = PdfFunction {
            domain: vec![(0.0, 1.0)],
            range: Some(vec![(0.0, 1.0)]),
            kind: FunctionKind::PostScript { ops: not_ops },
        };
        f_not.eval(&[0.0], &mut out);
        assert_eq!(out[0], 1.0);
    }
}
