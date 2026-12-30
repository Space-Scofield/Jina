//! Compact, allocation-free error type for `zpdf`.

use core::fmt;

/// Error returned by OS, memory, decompression, and PDF parsing operations.
///
/// Designed to stay `Copy` with zero heap allocations (`String`, `Box<dyn Error>`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfError {
    SyscallFailed { syscall: &'static str, errno: i32 },
    InvalidPath,
    NotRegularFile,
    InvalidCapacity,
    InvalidPdfHeader,
    MissingStartXref,
    InvalidXrefOffset,
    InvalidXrefTable,
    InvalidXrefStream,
    InvalidTrailer,
    XrefCycleDetected,
    ObjectNumberOutOfRange,
    UnsupportedFilter,
    UnsupportedPredictor,
    InflateError(&'static str),
    OutputLimitExceeded,
    UnexpectedEof,
    ArenaExhausted,
    InvalidCoreId,
    InvalidToken,
    InvalidObject,
    InvalidObjectStream,
    ObjectNotFound,
    RecursionLimitExceeded,
    FilterError(&'static str),
    PageOutOfRange,
    InvalidPageTree,
    InvalidContentStream,
    GraphicsStateOverflow,
    InvalidFont(&'static str),
    InvalidCMap,
    AtlasFull,
    DisplayConnectionFailed(&'static str),
    ProtocolError(&'static str),
    ShmError(&'static str),
}

impl PdfError {
    /// Returns `(head, detail, syscall_errno)` for allocation-free, `core::fmt`-free error
    /// reporting.
    ///
    /// Formatting contract:
    /// - If `syscall_errno` is `Some(errno)`, format as
    ///   `syscall \`{head}\` failed with errno {errno}`.
    /// - Otherwise (`None`), format as `{head}{detail}`.
    #[inline(never)]
    pub const fn as_desc_parts(self) -> (&'static str, &'static str, Option<i32>) {
        match self {
            Self::SyscallFailed { syscall, errno } => (syscall, "", Some(errno)),
            Self::InvalidPath => ("invalid file path", "", None),
            Self::NotRegularFile => ("path is not a regular file", "", None),
            Self::InvalidCapacity => ("invalid allocator or buffer capacity", "", None),
            Self::InvalidPdfHeader => ("missing or invalid PDF header", "", None),
            Self::MissingStartXref => ("missing startxref offset near EOF", "", None),
            Self::InvalidXrefOffset => ("invalid xref byte offset", "", None),
            Self::InvalidXrefTable => ("malformed traditional xref table", "", None),
            Self::InvalidXrefStream => ("malformed xref stream", "", None),
            Self::InvalidTrailer => ("malformed trailer dictionary", "", None),
            Self::XrefCycleDetected => ("cycle detected in /Prev xref chain", "", None),
            Self::ObjectNumberOutOfRange => ("object number out of allowed range", "", None),
            Self::UnsupportedFilter => ("unsupported stream filter", "", None),
            Self::UnsupportedPredictor => ("unsupported stream predictor", "", None),
            Self::InflateError(msg) => ("inflate error: ", msg, None),
            Self::OutputLimitExceeded => ("decompressed output exceeded limit", "", None),
            Self::UnexpectedEof => ("unexpected end of input", "", None),
            Self::ArenaExhausted => ("page arena exhausted", "", None),
            Self::InvalidCoreId => ("CPU core id out of range", "", None),
            Self::InvalidToken => ("invalid PDF token", "", None),
            Self::InvalidObject => ("malformed indirect PDF object", "", None),
            Self::InvalidObjectStream => ("malformed compressed object stream", "", None),
            Self::ObjectNotFound => ("PDF object not found", "", None),
            Self::RecursionLimitExceeded => ("recursion depth limit exceeded", "", None),
            Self::FilterError(msg) => ("stream filter error: ", msg, None),
            Self::PageOutOfRange => ("page index out of range", "", None),
            Self::InvalidPageTree => ("malformed PDF page tree", "", None),
            Self::InvalidContentStream => ("malformed PDF content stream", "", None),
            Self::GraphicsStateOverflow => ("graphics state stack overflow", "", None),
            Self::InvalidFont(msg) => ("invalid font: ", msg, None),
            Self::InvalidCMap => ("malformed ToUnicode CMap", "", None),
            Self::AtlasFull => ("glyph atlas full", "", None),
            Self::DisplayConnectionFailed(msg) => ("display connection failed: ", msg, None),
            Self::ProtocolError(msg) => ("display protocol error: ", msg, None),
            Self::ShmError(msg) => ("shared memory error: ", msg, None),
        }
    }
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::SyscallFailed { syscall, errno } => {
                write!(f, "syscall `{syscall}` failed with errno {errno}")
            }
            Self::InvalidPath => f.write_str("invalid file path"),
            Self::NotRegularFile => f.write_str("path is not a regular file"),
            Self::InvalidCapacity => f.write_str("invalid allocator or buffer capacity"),
            Self::InvalidPdfHeader => f.write_str("missing or invalid PDF header"),
            Self::MissingStartXref => f.write_str("missing startxref offset near EOF"),
            Self::InvalidXrefOffset => f.write_str("invalid xref byte offset"),
            Self::InvalidXrefTable => f.write_str("malformed traditional xref table"),
            Self::InvalidXrefStream => f.write_str("malformed xref stream"),
            Self::InvalidTrailer => f.write_str("malformed trailer dictionary"),
            Self::XrefCycleDetected => f.write_str("cycle detected in /Prev xref chain"),
            Self::ObjectNumberOutOfRange => f.write_str("object number out of allowed range"),
            Self::UnsupportedFilter => f.write_str("unsupported stream filter"),
            Self::UnsupportedPredictor => f.write_str("unsupported stream predictor"),
            Self::InflateError(msg) => write!(f, "inflate error: {msg}"),
            Self::OutputLimitExceeded => f.write_str("decompressed output exceeded limit"),
            Self::UnexpectedEof => f.write_str("unexpected end of input"),
            Self::ArenaExhausted => f.write_str("page arena exhausted"),
            Self::InvalidCoreId => f.write_str("CPU core id out of range"),
            Self::InvalidToken => f.write_str("invalid PDF token"),
            Self::InvalidObject => f.write_str("malformed indirect PDF object"),
            Self::InvalidObjectStream => f.write_str("malformed compressed object stream"),
            Self::ObjectNotFound => f.write_str("PDF object not found"),
            Self::RecursionLimitExceeded => f.write_str("recursion depth limit exceeded"),
            Self::FilterError(msg) => write!(f, "stream filter error: {msg}"),
            Self::PageOutOfRange => f.write_str("page index out of range"),
            Self::InvalidPageTree => f.write_str("malformed PDF page tree"),
            Self::InvalidContentStream => f.write_str("malformed PDF content stream"),
            Self::GraphicsStateOverflow => f.write_str("graphics state stack overflow"),
            Self::InvalidFont(msg) => write!(f, "invalid font: {msg}"),
            Self::InvalidCMap => f.write_str("malformed ToUnicode CMap"),
            Self::AtlasFull => f.write_str("glyph atlas full"),
            Self::DisplayConnectionFailed(msg) => write!(f, "display connection failed: {msg}"),
            Self::ProtocolError(msg) => write!(f, "display protocol error: {msg}"),
            Self::ShmError(msg) => write!(f, "shared memory error: {msg}"),
        }
    }
}

impl std::error::Error for PdfError {}
