//! USM video/audio extraction

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::reader::Reader;
use encoding_rs::SHIFT_JIS;
use thiserror::Error;

/// Column storage masks
const COLUMN_STORAGE_MASK: u8 = 0xF0;
const _COLUMN_STORAGE_PERROW: u8 = 0x50;
const COLUMN_STORAGE_CONSTANT: u8 = 0x30;
const COLUMN_STORAGE_CONSTANT2: u8 = 0x70;
const _COLUMN_STORAGE_ZERO: u8 = 0x10;

/// Column type masks
const COLUMN_TYPE_MASK: u8 = 0x0F;
const COLUMN_TYPE_DATA: u8 = 0x0B;
const COLUMN_TYPE_STRING: u8 = 0x0A;
const COLUMN_TYPE_FLOAT: u8 = 0x08;
const COLUMN_TYPE_8BYTE: u8 = 0x06;
const COLUMN_TYPE_4BYTE2: u8 = 0x05;
const COLUMN_TYPE_4BYTE: u8 = 0x04;
const COLUMN_TYPE_2BYTE2: u8 = 0x03;
const COLUMN_TYPE_2BYTE: u8 = 0x02;
const COLUMN_TYPE_1BYTE2: u8 = 0x01;
const COLUMN_TYPE_1BYTE: u8 = 0x00;
const MASK_LEN: usize = 0x20;

type VideoMask = ([u8; MASK_LEN], [u8; MASK_LEN]);
type AudioMask = [u8; MASK_LEN];

/// (filename, has_audio, mpeg_codec, audio_codec) parsed from the USM CRID header.
type UsmHeaderInfo = (Vec<u8>, bool, Option<u32>, Option<u32>);

/// USM extraction errors
#[derive(Debug, Error)]
pub enum UsmError {
    #[error("IO error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid CRID signature")]
    InvalidCridSignature,
    #[error("invalid UTF signature")]
    InvalidUtfSignature,
    #[error("expected {0} signature")]
    ExpectedSignature(String),
    #[error("expected {0}")]
    ExpectedMarker(String),
    #[error("unknown column type: {0}")]
    UnknownColumnType(u8),
}

/// A value from a UTF table row
#[derive(Debug, Clone)]
pub enum UtfValue {
    Byte(u8),
    SByte(i8),
    UShort(u16),
    Short(i16),
    UInt(u32),
    Int(i32),
    ULong(u64),
    Float(f32),
    String(Vec<u8>),
    Data(Vec<u8>),
}

/// A row in a UTF table
pub type UtfRow = std::collections::HashMap<String, UtfValue>;

/// A UTF table
pub type UtfTable = Vec<UtfRow>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedUsmStream {
    pub name: String,
    pub extension: String,
    pub data: Vec<u8>,
}

/// Read the first row's named integer column as u32 (codec fields), if present.
fn utf_first_u32(table: &UtfTable, key: &str) -> Option<u32> {
    Some(match table.first()?.get(key)? {
        UtfValue::Byte(v) => *v as u32,
        UtfValue::SByte(v) => *v as u32,
        UtfValue::UShort(v) => *v as u32,
        UtfValue::Short(v) => *v as u32,
        UtfValue::UInt(v) => *v,
        UtfValue::Int(v) => *v as u32,
        UtfValue::ULong(v) => *v as u32,
        _ => return None,
    })
}

/// @SFA AUDIO_HDRINFO.audio_codec: 2 = ADX, 4 = HCA (PyCriCodecs usm.py:168).
/// Defaults to adx when the column is absent (e.g. minimal builder-made USMs).
fn audio_ext(audio_codec: Option<u32>) -> &'static str {
    match audio_codec {
        Some(4) => "hca",
        _ => "adx",
    }
}

/// @SFV VIDEO_HDRINFO.mpeg_codec: 9 = VP9 (pjsk) -> ivf; default m2v (MPEG2).
fn video_ext(mpeg_codec: Option<u32>) -> &'static str {
    match mpeg_codec {
        Some(9) => "ivf",
        _ => "m2v",
    }
}

/// Read column data from a UTF table
fn read_column_data<R: Read + Seek>(
    reader: &mut Reader<R>,
    column_type: u8,
    string_table_offset: i64,
    data_offset: i64,
) -> Result<UtfValue, UsmError> {
    match column_type {
        COLUMN_TYPE_DATA => {
            let offset = reader.read_u32()?;
            let size = reader.read_u32()?;
            let current_pos = reader.stream_position()?;
            reader.seek(SeekFrom::Start((data_offset + offset as i64 - 24) as u64))?;
            let data = reader.read_bytes(size as usize)?;
            reader.seek(SeekFrom::Start(current_pos))?;
            Ok(UtfValue::Data(data))
        }
        COLUMN_TYPE_STRING => {
            let offset = reader.read_u32()?;
            let current_pos = reader.stream_position()?;
            reader.seek(SeekFrom::Start(
                (string_table_offset + offset as i64 - 24) as u64,
            ))?;
            let s = read_cstring(reader)?;
            reader.seek(SeekFrom::Start(current_pos))?;
            Ok(UtfValue::String(s))
        }
        COLUMN_TYPE_FLOAT => Ok(UtfValue::Float(reader.read_f32()?)),
        COLUMN_TYPE_8BYTE => Ok(UtfValue::ULong(reader.read_u64()?)),
        COLUMN_TYPE_4BYTE2 => Ok(UtfValue::Int(reader.read_i32()?)),
        COLUMN_TYPE_4BYTE => Ok(UtfValue::UInt(reader.read_u32()?)),
        COLUMN_TYPE_2BYTE2 => Ok(UtfValue::Short(reader.read_i16()?)),
        COLUMN_TYPE_2BYTE => Ok(UtfValue::UShort(reader.read_u16()?)),
        COLUMN_TYPE_1BYTE2 => Ok(UtfValue::SByte(reader.read_i8()?)),
        COLUMN_TYPE_1BYTE => Ok(UtfValue::Byte(reader.read_u8()?)),
        _ => Err(UsmError::UnknownColumnType(column_type)),
    }
}

/// Read null-terminated C string as bytes
fn read_cstring<R: Read + Seek>(reader: &mut Reader<R>) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    loop {
        let b = reader.read_u8()?;
        if b == 0 {
            break;
        }
        buf.push(b);
    }
    Ok(buf)
}

/// Align stream to boundary
fn align_stream<R: Read + Seek>(reader: &mut Reader<R>, alignment: u64) -> io::Result<u64> {
    let pos = reader.stream_position()?;
    let remainder = pos % alignment;
    if remainder != 0 {
        reader.seek(SeekFrom::Current((alignment - remainder) as i64))
    } else {
        Ok(pos)
    }
}

/// Field info for UTF table parsing
struct FieldInfo {
    name: String,
    column_type: u8,
    constant: Option<UtfValue>,
}

/// Parse a UTF table from the reader
fn get_utf_table<R: Read + Seek>(reader: &mut Reader<R>) -> Result<UtfTable, UsmError> {
    let sig = reader.read_bytes(4)?;
    if &sig != b"@UTF" {
        return Err(UsmError::InvalidUtfSignature);
    }

    let table_size = reader.read_u32()?;
    let _version = reader.read_u16()?;
    let row_offset = reader.read_u16()?;
    let string_table_offset = reader.read_u32()?;
    let data_offset = reader.read_u32()?;
    let _table_name_offset = reader.read_u32()?;
    let number_of_fields = reader.read_u16()?;
    let _row_size = reader.read_u16()?;
    let number_of_rows = reader.read_u32()?;

    let table_data = reader.read_bytes((table_size - 24) as usize)?;
    let mut utf_reader = Reader::new(io::Cursor::new(table_data));

    let mut fields = Vec::with_capacity(number_of_fields as usize);

    for _ in 0..number_of_fields {
        let field_type = utf_reader.read_u8()?;
        let name_offset = utf_reader.read_u32()?;

        let occurrence = field_type & COLUMN_STORAGE_MASK;
        let type_key = field_type & COLUMN_TYPE_MASK;

        // Read field name
        let current_pos = utf_reader.stream_position()?;
        utf_reader.seek(SeekFrom::Start(
            (string_table_offset as i64 + name_offset as i64 - 24) as u64,
        ))?;
        let field_name_bytes = read_cstring(&mut utf_reader)?;
        let field_name = String::from_utf8_lossy(&field_name_bytes).to_string();
        utf_reader.seek(SeekFrom::Start(current_pos))?;

        if occurrence == COLUMN_STORAGE_CONSTANT || occurrence == COLUMN_STORAGE_CONSTANT2 {
            let field_val = read_column_data(
                &mut utf_reader,
                type_key,
                string_table_offset as i64,
                data_offset as i64,
            )?;
            fields.push(FieldInfo {
                name: field_name,
                column_type: type_key,
                constant: Some(field_val),
            });
        } else {
            fields.push(FieldInfo {
                name: field_name,
                column_type: type_key,
                constant: None,
            });
        }
    }

    utf_reader.seek(SeekFrom::Start((row_offset as i64 - 24) as u64))?;

    let mut rows = Vec::with_capacity(number_of_rows as usize);
    for _ in 0..number_of_rows {
        let mut row = UtfRow::new();
        for field in &fields {
            if let Some(ref constant) = field.constant {
                row.insert(field.name.clone(), constant.clone());
            } else {
                let val = read_column_data(
                    &mut utf_reader,
                    field.column_type,
                    string_table_offset as i64,
                    data_offset as i64,
                )?;
                row.insert(field.name.clone(), val);
            }
        }
        rows.push(row);
    }

    Ok(rows)
}

/// Generate mask from key
fn get_mask(key: u64) -> (VideoMask, AudioMask) {
    let key1 = (key & 0xFFFFFFFF) as u32;
    let key2 = ((key >> 32) & 0xFFFFFFFF) as u32;

    let mut t = [0u8; MASK_LEN];
    t[0x00] = (key1 & 0xFF) as u8;
    t[0x01] = ((key1 >> 8) & 0xFF) as u8;
    t[0x02] = ((key1 >> 16) & 0xFF) as u8;
    t[0x03] = (((key1 >> 24) & 0xFF) as u8).wrapping_sub(0x34);
    t[0x04] = ((key2 & 0xF) as u8).wrapping_add(0xF9);
    t[0x05] = ((key2 >> 8) & 0xFF) as u8 ^ 0x13;
    t[0x06] = (((key2 >> 16) & 0xFF) as u8).wrapping_add(0x61);
    t[0x07] = t[0x00] ^ 0xFF;
    t[0x08] = (t[0x02] as u16 + t[0x01] as u16) as u8;
    t[0x09] = (t[0x01] as i16 - t[0x07] as i16) as u8;
    t[0x0A] = t[0x02] ^ 0xFF;
    t[0x0B] = t[0x01] ^ 0xFF;
    t[0x0C] = (t[0x0B] as u16 + t[0x09] as u16) as u8;
    t[0x0D] = (t[0x08] as i16 - t[0x03] as i16) as u8;
    t[0x0E] = t[0x0D] ^ 0xFF;
    t[0x0F] = (t[0x0A] as i16 - t[0x0B] as i16) as u8;
    t[0x10] = (t[0x08] as i16 - t[0x0F] as i16) as u8;
    t[0x11] = t[0x10] ^ t[0x07];
    t[0x12] = t[0x0F] ^ 0xFF;
    t[0x13] = t[0x03] ^ 0x10;
    t[0x14] = (t[0x04] as i16 - 0x32) as u8;
    t[0x15] = (t[0x05] as u16 + 0xED) as u8;
    t[0x16] = t[0x06] ^ 0xF3;
    t[0x17] = (t[0x13] as i16 - t[0x0F] as i16) as u8;
    t[0x18] = (t[0x15] as u16 + t[0x07] as u16) as u8;
    t[0x19] = (0x21i16 - t[0x13] as i16) as u8;
    t[0x1A] = t[0x14] ^ t[0x17];
    t[0x1B] = (t[0x16] as u16 + t[0x16] as u16) as u8;
    t[0x1C] = (t[0x17] as u16 + 0x44) as u8;
    t[0x1D] = (t[0x03] as u16 + t[0x04] as u16) as u8;
    t[0x1E] = (t[0x05] as i16 - t[0x16] as i16) as u8;
    t[0x1F] = t[0x1D] ^ t[0x13];

    let t2 = b"URUC";
    let mut vmask1 = [0u8; MASK_LEN];
    let mut vmask2 = [0u8; MASK_LEN];
    let mut amask = [0u8; MASK_LEN];

    for (i, &ti) in t.iter().enumerate() {
        vmask1[i] = ti;
        vmask2[i] = ti ^ 0xFF;
        if i & 1 != 0 {
            amask[i] = t2[(i >> 1) & 3];
        } else {
            amask[i] = ti ^ 0xFF;
        }
    }

    ((vmask1, vmask2), amask)
}

/// De-mask video content **in place**.
///
/// The bulk (second) pass is written as a 32-byte (mask-width) chunked XOR so
/// LLVM auto-vectorizes it to SSE2/NEON/AVX with no platform-specific
/// intrinsics. The per-lane mask recurrence is preserved exactly: the 32 lanes
/// are independent, so each 32-byte row does `row ^= mask; mask = row ^ vmask1`
/// as two vector ops with `mask` carried in a register across rows. The first
/// pass (256 B, negligible) stays scalar to avoid an aliasing split. Output is
/// bit-identical to the original scalar version (locked by `mask_golden`).
fn mask_video(buf: &mut [u8], vmask: &VideoMask) {
    let len = buf.len();
    if len.saturating_sub(0x40) < 0x200 {
        return;
    }
    let vm1 = vmask.1;
    let mut mask = vmask.1;

    // Second pass: original i in 0x100..size -> buf[0x140..len]. 0x100 is
    // 32-aligned, so row position j maps to mask lane j.
    {
        let (chunks, remainder) = buf[0x140..len].as_chunks_mut::<MASK_LEN>();
        for row in chunks {
            for j in 0..MASK_LEN {
                row[j] ^= mask[j];
                mask[j] = row[j] ^ vm1[j];
            }
        }
        for (j, b) in remainder.iter_mut().enumerate() {
            *b ^= mask[j];
            mask[j] = *b ^ vm1[j];
        }
    }

    // First pass: i in 0..0x100 reads the now-decoded buf[0x140..0x240].
    let mut mask = vmask.0;
    for i in 0..0x100 {
        let v = buf[0x140 + i];
        let l = i & 0x1F;
        mask[l] ^= v;
        buf[0x40 + i] ^= mask[l];
    }
}

/// De-mask audio content **in place** (simple repeating 32-byte XOR). Chunked
/// to the mask width so LLVM auto-vectorizes. Bit-identical to the original.
fn mask_audio(buf: &mut [u8], amask: &AudioMask) {
    let Some(region) = buf.get_mut(0x140..) else {
        return;
    };
    let (chunks, remainder) = region.as_chunks_mut::<MASK_LEN>();
    for row in chunks {
        for j in 0..MASK_LEN {
            row[j] ^= amask[j];
        }
    }
    for (j, b) in remainder.iter_mut().enumerate() {
        *b ^= amask[j];
    }
}

/// Decode Shift-JIS bytes to String
fn decode_shift_jis(data: &[u8]) -> String {
    let (decoded, _, _) = SHIFT_JIS.decode(data);
    decoded.to_string()
}

/// Extract USM from a reader
pub fn extract_usm<R: Read + Seek>(
    usm: R,
    target_dir: &Path,
    fallback_name: &[u8],
    key: Option<u64>,
    export_audio: bool,
) -> Result<Vec<PathBuf>, UsmError> {
    let mut reader = Reader::new(usm);

    let (vmask, amask) = key.map(get_mask).unzip();

    let (filename, has_audio, mpeg_codec, audio_codec) =
        parse_usm_header(&mut reader, fallback_name)?;
    let decoded_filename = decode_shift_jis(&filename);

    let (video_file, audio_file, output_files) = create_output_files(
        target_dir,
        &decoded_filename,
        has_audio,
        export_audio,
        mpeg_codec,
        audio_codec,
    )?;

    // The USM audio XOR mask applies only to ADX (codec 2); HCA has its own
    // internal cipher, so masking it would corrupt the stream (PyCriCodecs usm.py:273).
    let amask = if audio_codec == Some(2) { amask } else { None };

    // Buffer the outputs: chunk payloads are ~32 KiB and io::copy uses an
    // 8 KiB buffer, so unbuffered files pay several write syscalls per chunk.
    let mut video_out = io::BufWriter::with_capacity(1 << 20, video_file);
    let mut audio_out = audio_file.map(|f| io::BufWriter::with_capacity(1 << 20, f));

    extract_usm_chunks(
        &mut reader,
        &mut video_out,
        audio_out.as_mut(),
        vmask.as_ref(),
        amask.as_ref(),
    )?;

    video_out.flush()?;
    if let Some(audio_out) = audio_out.as_mut() {
        audio_out.flush()?;
    }

    Ok(output_files)
}

/// Extract USM video/audio streams from a reader into memory.
pub fn extract_usm_to_memory<R: Read + Seek>(
    usm: R,
    fallback_name: &[u8],
    key: Option<u64>,
    export_audio: bool,
) -> Result<Vec<ExtractedUsmStream>, UsmError> {
    let mut reader = Reader::new(usm);
    let (vmask, amask) = key.map(get_mask).unzip();
    let (filename, has_audio, mpeg_codec, audio_codec) =
        parse_usm_header(&mut reader, fallback_name)?;
    let decoded_filename = decode_shift_jis(&filename);
    let base_name = Path::new(&decoded_filename)
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or(&decoded_filename)
        .to_string();

    // Audio mask only applies to ADX (codec 2); HCA carries its own cipher.
    let amask = if audio_codec == Some(2) { amask } else { None };

    extract_usm_chunks_to_memory(
        &mut reader,
        base_name,
        has_audio && export_audio,
        vmask.as_ref(),
        amask.as_ref(),
        mpeg_codec,
        audio_codec,
    )
}

/// Parse USM header
fn parse_usm_header<R: Read + Seek>(
    reader: &mut Reader<R>,
    fallback_name: &[u8],
) -> Result<UsmHeaderInfo, UsmError> {
    let sig = reader.read_bytes(4)?;
    if &sig != b"CRID" {
        return Err(UsmError::InvalidCridSignature);
    }

    let block_size = reader.read_u32()?;
    reader.seek(SeekFrom::Start(0x20))?;
    let entry_table = get_utf_table(reader)?;

    let filename = extract_filename(&entry_table, fallback_name);
    let offset = 8 + block_size as i64;

    let (has_audio, mpeg_codec, audio_codec, offset) = parse_usm_header_chunks(reader, offset)?;
    skip_metadata_section(reader, offset, has_audio)?;

    Ok((filename, has_audio, mpeg_codec, audio_codec))
}

/// Extract filename from entry table
fn extract_filename(entry_table: &UtfTable, fallback_name: &[u8]) -> Vec<u8> {
    if let Some(row) = entry_table.last() {
        if let Some(UtfValue::String(filename)) = row.get("filename") {
            return filename.clone();
        }
        if let Some(UtfValue::Data(filename)) = row.get("filename") {
            return filename.clone();
        }
    }
    fallback_name.to_vec()
}

/// Parse USM header chunks
fn parse_usm_header_chunks<R: Read + Seek>(
    reader: &mut Reader<R>,
    mut offset: i64,
) -> Result<(bool, Option<u32>, Option<u32>, i64), UsmError> {
    // First @SFV chunk
    seek_and_check_signature(reader, offset, "@SFV")?;
    let block_size = reader.read_u32()?;
    reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
    let sfv_table = get_utf_table(reader)?;
    let mpeg_codec = utf_first_u32(&sfv_table, "mpeg_codec");
    let mut audio_codec: Option<u32> = None;
    offset += 8 + block_size as i64;

    // Check for optional @SFA chunk
    reader.seek(SeekFrom::Start(offset as u64))?;
    let next_sig = reader.read_bytes(4)?;
    let mut has_audio = false;

    let mut next_sig = next_sig;
    if &next_sig == b"@SFA" {
        let block_size = reader.read_u32()?;
        reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
        let sfa_table = get_utf_table(reader)?;
        audio_codec = utf_first_u32(&sfa_table, "audio_codec");
        offset += 8 + block_size as i64;
        has_audio = true;
        reader.seek(SeekFrom::Start(offset as u64))?;
        next_sig = reader.read_bytes(4)?;
    }

    // Second @SFV with HEADER END
    if &next_sig != b"@SFV" {
        return Err(UsmError::ExpectedSignature("@SFV".to_string()));
    }
    let block_size = reader.read_u32()?;
    reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
    let header_end = reader.read_bytes(11)?;
    if &header_end != b"#HEADER END" {
        return Err(UsmError::ExpectedMarker("#HEADER END".to_string()));
    }
    offset += 8 + block_size as i64;

    // Optional @SFA with HEADER END
    if has_audio {
        seek_and_check_signature(reader, offset, "@SFA")?;
        let block_size = reader.read_u32()?;
        reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
        let header_end = reader.read_bytes(11)?;
        if &header_end != b"#HEADER END" {
            return Err(UsmError::ExpectedMarker("#HEADER END".to_string()));
        }
        offset += 8 + block_size as i64;
    }

    Ok((has_audio, mpeg_codec, audio_codec, offset))
}

/// Seek to offset and check signature
fn seek_and_check_signature<R: Read + Seek>(
    reader: &mut Reader<R>,
    offset: i64,
    expected: &str,
) -> Result<(), UsmError> {
    reader.seek(SeekFrom::Start(offset as u64))?;
    let sig = reader.read_bytes(4)?;
    if sig != expected.as_bytes() {
        return Err(UsmError::ExpectedSignature(expected.to_string()));
    }
    Ok(())
}

/// Skip metadata section
fn skip_metadata_section<R: Read + Seek>(
    reader: &mut Reader<R>,
    mut offset: i64,
    has_audio: bool,
) -> Result<(), UsmError> {
    // First metadata @SFV
    seek_and_check_signature(reader, offset, "@SFV")?;
    let block_size = reader.read_u32()?;
    reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
    let _ = get_utf_table(reader)?;
    offset += 8 + block_size as i64;

    // Optional audio metadata: video metadata, audio metadata, then one `#METADATA END` per
    // stream. Stream data starts right after the audio end marker's chunk.
    if has_audio {
        reader.seek(SeekFrom::Start(offset as u64))?;
        if reader.read_bytes(4)? == b"@SFA" {
            let block_size = reader.read_u32()?;
            reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
            let _ = get_utf_table(reader)?;
            offset += 8 + block_size as i64;
            for signature in [b"@SFV", b"@SFA"] {
                seek_and_check_signature(reader, offset, std::str::from_utf8(signature).unwrap())?;
                let block_size = reader.read_u32()?;
                reader.seek(SeekFrom::Start((offset + 0x20) as u64))?;
                if reader.read_bytes(13)? != b"#METADATA END" {
                    return Err(UsmError::ExpectedMarker("#METADATA END".to_string()));
                }
                offset += 8 + block_size as i64;
            }
            reader.seek(SeekFrom::Start(offset as u64))?;
            return Ok(());
        }
    }

    // Second metadata @SFV with METADATA END
    seek_and_check_signature(reader, offset, "@SFV")?;
    reader.seek(SeekFrom::Current(28))?;
    let metadata_end = reader.read_bytes(13)?;
    if &metadata_end != b"#METADATA END" {
        return Err(UsmError::ExpectedMarker("#METADATA END".to_string()));
    }
    align_stream(reader, 4)?;
    reader.seek(SeekFrom::Current(16))?;

    Ok(())
}

/// Create output files
fn create_output_files(
    target_dir: &Path,
    decoded_filename: &str,
    has_audio: bool,
    export_audio: bool,
    mpeg_codec: Option<u32>,
    audio_codec: Option<u32>,
) -> Result<(File, Option<File>, Vec<PathBuf>), UsmError> {
    let base_name = Path::new(decoded_filename)
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or(decoded_filename);

    let video_path = target_dir.join(format!("{}.{}", base_name, video_ext(mpeg_codec)));
    let video_file = File::create(&video_path)?;

    let mut output_files = vec![video_path];
    let audio_file = if has_audio && export_audio {
        let audio_path = target_dir.join(format!("{}.{}", base_name, audio_ext(audio_codec)));
        let file = File::create(&audio_path)?;
        output_files.push(audio_path);
        Some(file)
    } else {
        None
    };

    Ok((video_file, audio_file, output_files))
}

/// Bytes of a stream chunk read up front: signature, block size, the 0x18-byte
/// chunk header and the 13 bytes compared against `#CONTENTS END`.
const CHUNK_PREFIX_LEN: usize = 0x20 + 13;

/// One stream chunk's header, read with a single `read` call instead of a
/// dozen small reads and seeks (each a syscall on an unbuffered `File`).
struct ChunkHeader {
    sig: [u8; 4],
    /// Absolute offset of the next chunk.
    next_offset: u64,
    block_size: u32,
    chunk_header_size: u16,
    chunk_footer_size: u16,
    data_type: u8,
    contents_end: bool,
    /// First 13 payload bytes (the payload starts at chunk offset 0x20).
    head: [u8; 13],
}

impl ChunkHeader {
    /// Payload length: block size minus chunk header and footer sizes. Only
    /// evaluated for chunks whose payload is read, as before.
    fn read_data_len(&self) -> usize {
        self.block_size as usize - self.chunk_header_size as usize - self.chunk_footer_size as usize
    }
}

/// The outcome of reading a chunk prefix: the bytes the source had and the
/// I/O error that cut the read short, if any.
struct ChunkPrefix {
    buf: [u8; CHUNK_PREFIX_LEN],
    filled: usize,
    result: io::Result<()>,
}

impl ChunkPrefix {
    fn read<R: Read + Seek>(reader: &mut Reader<R>) -> Self {
        let mut buf = [0u8; CHUNK_PREFIX_LEN];
        let (filled, result) = reader.read_up_to(&mut buf);
        ChunkPrefix {
            buf,
            filled,
            result,
        }
    }
}

/// Read the chunk header at `chunk_start`, where the reader must be
/// positioned. Returns `None` when fewer than 4 bytes (a signature) remain or
/// the signature read fails, matching the old `while let Ok(sig)` loop;
/// a chunk truncated after its signature is an error, as before. Leaves the
/// reader at `chunk_start + CHUNK_PREFIX_LEN`.
fn read_chunk_header<R: Read + Seek>(
    reader: &mut Reader<R>,
    chunk_start: u64,
) -> Result<Option<ChunkHeader>, UsmError> {
    parse_chunk_header(ChunkPrefix::read(reader), chunk_start)
}

/// Interpret a prefix read at `chunk_start`; see [`read_chunk_header`].
fn parse_chunk_header(
    prefix: ChunkPrefix,
    chunk_start: u64,
) -> Result<Option<ChunkHeader>, UsmError> {
    let ChunkPrefix {
        buf,
        filled,
        result,
    } = prefix;
    if filled < 4 {
        return Ok(None);
    }
    result?;
    if filled < CHUNK_PREFIX_LEN {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
    }

    let block_size = u32::from_be_bytes(buf[4..8].try_into().unwrap());
    let chunk_header_size = u16::from_be_bytes(buf[8..10].try_into().unwrap());
    let chunk_footer_size = u16::from_be_bytes(buf[10..12].try_into().unwrap());
    let data_type = (buf[15] as i8 & 0b11) as u8;
    Ok(Some(ChunkHeader {
        sig: buf[0..4].try_into().unwrap(),
        next_offset: chunk_start + 8 + block_size as u64,
        block_size,
        chunk_header_size,
        chunk_footer_size,
        data_type,
        contents_end: &buf[0x20..] == b"#CONTENTS END",
        head: buf[0x20..].try_into().unwrap(),
    }))
}

/// Extract USM chunks
fn extract_usm_chunks<R: Read + Seek, W: Write>(
    reader: &mut Reader<R>,
    video_file: &mut W,
    mut audio_file: Option<&mut W>,
    vmask: Option<&VideoMask>,
    amask: Option<&AudioMask>,
) -> Result<(), UsmError> {
    let mut chunk_start = reader.stream_position()?;
    while let Some(chunk) = read_chunk_header(reader, chunk_start)? {
        // Each stream emits its own #CONTENTS END; skip it and keep reading to
        // EOF. Breaking here truncates the longer stream (PyCriCodecs usm.py).
        if !chunk.contents_end {
            reader.seek(SeekFrom::Start(chunk_start + 0x20))?;
            process_chunk(
                reader,
                &chunk.sig,
                chunk.read_data_len(),
                chunk.data_type,
                video_file,
                &mut audio_file,
                vmask,
                amask,
            )?;
        }
        chunk_start = reader.seek(SeekFrom::Start(chunk.next_offset))?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extract_usm_chunks_to_memory<R: Read + Seek>(
    reader: &mut Reader<R>,
    base_name: String,
    export_audio: bool,
    vmask: Option<&VideoMask>,
    amask: Option<&AudioMask>,
    mpeg_codec: Option<u32>,
    audio_codec: Option<u32>,
) -> Result<Vec<ExtractedUsmStream>, UsmError> {
    // Pre-reserve using the remaining stream length: payload is the file
    // minus headers/footers, so this slightly over-reserves but avoids every
    // growth realloc (the payload is tens of MB).
    let here = reader.stream_position()?;
    let total = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(here))?;
    let remaining = (total - here) as usize;

    let mut video = Vec::with_capacity(remaining);
    let mut audio = if export_audio { Some(Vec::new()) } else { None };

    let mut chunk_start = here;
    // The next chunk's prefix, when the previous payload read already took it.
    let mut read_ahead: Option<ChunkPrefix> = None;
    loop {
        let prefix = match read_ahead.take() {
            Some(prefix) => prefix,
            None => ChunkPrefix::read(reader),
        };
        let Some(chunk) = parse_chunk_header(prefix, chunk_start)? else {
            break;
        };
        // Each stream emits its own #CONTENTS END; skip it and keep reading to
        // EOF. Breaking here truncates the longer stream (PyCriCodecs usm.py).
        if !chunk.contents_end {
            if &chunk.sig == b"@SFV" {
                read_ahead = read_usm_chunk_into(reader, &chunk, vmask, None, &mut video)?;
            } else if &chunk.sig == b"@SFA" {
                if let Some(audio) = audio.as_mut() {
                    read_ahead = read_usm_chunk_into(reader, &chunk, None, amask, audio)?;
                }
            }
        }
        if read_ahead.is_none() {
            reader.seek(SeekFrom::Start(chunk.next_offset))?;
        }
        chunk_start = chunk.next_offset;
    }

    let mut streams = vec![ExtractedUsmStream {
        name: base_name.clone(),
        extension: video_ext(mpeg_codec).to_string(),
        data: video,
    }];
    if let Some(audio) = audio {
        streams.push(ExtractedUsmStream {
            name: base_name,
            extension: audio_ext(audio_codec).to_string(),
            data: audio,
        });
    }

    Ok(streams)
}

/// Footer bytes a payload read may run through to reach the next chunk.
/// Footers are padding (well under this); anything longer is skipped by a seek.
const MAX_READ_THROUGH: usize = 0x1000;

/// Read one chunk payload straight into the tail of `out` (single copy from
/// the source, no intermediate buffer), de-masking in place when needed.
///
/// The reader sits just past the chunk prefix, which already holds the first
/// 13 payload bytes (`chunk.head`), so those are copied rather than re-read.
///
/// When the next chunk follows within [`MAX_READ_THROUGH`] bytes, the same
/// read call also takes the footer and the next chunk's prefix, which is
/// returned: the stream then costs one read per chunk and no seeks. The
/// reader is left where reading that prefix would have left it. Otherwise
/// returns `None` with the reader just past the payload.
fn read_usm_chunk_into<R: Read + Seek>(
    reader: &mut Reader<R>,
    chunk: &ChunkHeader,
    vmask: Option<&VideoMask>,
    amask: Option<&AudioMask>,
    out: &mut Vec<u8>,
) -> Result<Option<ChunkPrefix>, UsmError> {
    let start = out.len();
    let len = chunk.read_data_len();
    let from_head = len.min(chunk.head.len());
    out.extend_from_slice(&chunk.head[..from_head]);
    let rest = len - from_head;

    // Distance from the end of the payload (chunk offset 0x20 + len) to the
    // next chunk (offset 8 + block size). `None` for a header that puts the
    // next chunk inside this payload, and for a payload that ends inside the
    // prefix already read.
    let footer = len
        .checked_add(0x18)
        .and_then(|end| (chunk.block_size as usize).checked_sub(end))
        .filter(|&footer| from_head == chunk.head.len() && footer <= MAX_READ_THROUGH);

    let read_ahead = match footer {
        Some(footer) => {
            let base = out.len();
            out.resize(base + rest + footer + CHUNK_PREFIX_LEN, 0);
            let (filled, result) = reader.read_up_to(&mut out[base..]);
            if filled < rest {
                out.truncate(start);
                // The payload itself is cut short: what `read_exact` reports.
                let error = result.err().unwrap_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer")
                });
                return Err(error.into());
            }
            let mut prefix = ChunkPrefix {
                buf: [0u8; CHUNK_PREFIX_LEN],
                filled: filled.saturating_sub(rest + footer),
                result,
            };
            prefix.buf[..prefix.filled]
                .copy_from_slice(&out[base + filled - prefix.filled..base + filled]);
            out.truncate(start + len);
            Some(prefix)
        }
        None => {
            if let Err(e) = reader.read_into_vec(rest, out) {
                out.truncate(start);
                return Err(e.into());
            }
            None
        }
    };

    if chunk.data_type == 0 {
        if let Some(vmask) = vmask {
            mask_video(&mut out[start..], vmask);
        } else if let Some(amask) = amask {
            mask_audio(&mut out[start..], amask);
        }
    }
    Ok(read_ahead)
}

/// Process a chunk
#[allow(clippy::too_many_arguments)]
fn process_chunk<R: Read + Seek, W: Write>(
    reader: &mut Reader<R>,
    sig: &[u8],
    read_data_len: usize,
    data_type: u8,
    video_file: &mut W,
    audio_file: &mut Option<&mut W>,
    vmask: Option<&VideoMask>,
    amask: Option<&AudioMask>,
) -> Result<(), UsmError> {
    match sig {
        b"@SFV" => write_video_chunk(reader, read_data_len, data_type, video_file, vmask)?,
        b"@SFA" => {
            if let Some(audio_file) = audio_file {
                write_audio_chunk(reader, read_data_len, data_type, audio_file, amask)?;
            }
        }
        _ => {}
    }

    Ok(())
}

fn write_video_chunk<R: Read + Seek, W: Write>(
    reader: &mut Reader<R>,
    length: usize,
    data_type: u8,
    writer: &mut W,
    mask: Option<&VideoMask>,
) -> Result<(), UsmError> {
    match (data_type, mask) {
        (0, Some(mask)) => {
            let mut content = reader.read_bytes(length)?;
            mask_video(&mut content, mask);
            writer.write_all(&content)?;
        }
        _ => {
            reader.copy_to_writer(length as u64, writer)?;
        }
    }
    Ok(())
}

fn write_audio_chunk<R: Read + Seek, W: Write>(
    reader: &mut Reader<R>,
    length: usize,
    data_type: u8,
    writer: &mut W,
    mask: Option<&AudioMask>,
) -> Result<(), UsmError> {
    match (data_type, mask) {
        (0, Some(mask)) => {
            let mut content = reader.read_bytes(length)?;
            mask_audio(&mut content, mask);
            writer.write_all(&content)?;
        }
        _ => {
            reader.copy_to_writer(length as u64, writer)?;
        }
    }
    Ok(())
}

/// Extract USM from a file path
pub fn extract_usm_file(
    usm_path: &Path,
    target_dir: &Path,
    key: Option<u64>,
    export_audio: bool,
) -> Result<Vec<PathBuf>, UsmError> {
    let file = File::open(usm_path)?;
    let fallback_name = usm_path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .map(|s| s.as_bytes().to_vec())
        .unwrap_or_default();
    extract_usm(file, target_dir, &fallback_name, key, export_audio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codec_extension_mapping() {
        // Audio: 2=ADX, 4=HCA (PyCriCodecs usm.py:168); default adx.
        assert_eq!(audio_ext(Some(2)), "adx");
        assert_eq!(audio_ext(Some(4)), "hca");
        assert_eq!(audio_ext(None), "adx");
        // Video: 9=VP9 -> ivf (pjsk); default m2v.
        assert_eq!(video_ext(Some(9)), "ivf");
        assert_eq!(video_ext(Some(1)), "m2v");
        assert_eq!(video_ext(None), "m2v");
    }

    #[test]
    fn test_utf_first_u32_reads_codec_column() {
        let mut row = std::collections::HashMap::new();
        row.insert("audio_codec".to_string(), UtfValue::Byte(4));
        row.insert("mpeg_codec".to_string(), UtfValue::UInt(9));
        let table: UtfTable = vec![row];
        assert_eq!(utf_first_u32(&table, "audio_codec"), Some(4));
        assert_eq!(utf_first_u32(&table, "mpeg_codec"), Some(9));
        assert_eq!(utf_first_u32(&table, "missing"), None);

        // Non-integer columns and empty tables yield None.
        let mut row2 = std::collections::HashMap::new();
        row2.insert("name".to_string(), UtfValue::String(b"x".to_vec()));
        assert_eq!(utf_first_u32(&vec![row2], "name"), None);
        assert_eq!(utf_first_u32(&Vec::new(), "audio_codec"), None);
    }

    // --- mask de-XOR microbench + golden regression guard ---

    // Arbitrary synthetic mask key — only needs to exercise the de-mask paths;
    // not tied to any real content.
    const TEST_KEY: u64 = 0x0011_2233_4455_6677;

    fn lcg_fill(n: usize) -> Vec<u8> {
        // deterministic pseudo-random payload (content-independent XOR, but
        // realistic byte distribution; reproducible across runs)
        let mut v = Vec::with_capacity(n);
        let mut s: u64 = 0x243f6a8885a308d3;
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            v.push((s >> 33) as u8);
        }
        v
    }

    fn fnv(data: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in data {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    // Original scalar algorithm, kept verbatim as the reference oracle.
    fn ref_video(content: &[u8], vmask: &VideoMask) -> Vec<u8> {
        let mut result = content.to_vec();
        let size = result.len().saturating_sub(0x40);
        let base = 0x40;
        if size >= 0x200 {
            let mut mask = vmask.1;
            for i in 0x100..size {
                result[base + i] ^= mask[i & 0x1F];
                mask[i & 0x1F] = result[base + i] ^ vmask.1[i & 0x1F];
            }
            mask.copy_from_slice(&vmask.0);
            for i in 0..0x100 {
                mask[i & 0x1F] ^= result[0x100 + base + i];
                result[base + i] ^= mask[i & 0x1F];
            }
        }
        result
    }
    fn ref_audio(content: &[u8], amask: &AudioMask) -> Vec<u8> {
        let mut result = content.to_vec();
        let size = result.len().saturating_sub(0x140);
        let base = 0x140;
        for i in 0..size {
            result[base + i] ^= amask[i & 0x1F];
        }
        result
    }

    #[test]
    fn mask_matches_reference() {
        // Differential test: the vectorized in-place fns must be byte-identical
        // to the original scalar oracle across boundary sizes (0x40/0x140/0x200
        // thresholds, 32-byte remainders, tiny/empty buffers).
        let (vmask, amask) = get_mask(TEST_KEY);
        let sizes = [
            0,
            1,
            0x3f,
            0x40,
            0x41,
            0x13f,
            0x140,
            0x141,
            0x1ff,
            0x200,
            0x23e,
            0x23f,
            0x240,
            0x241,
            0x25f,
            0x260,
            0x261,
            0x300,
            1000,
            4096,
            4097,
            0x40 + 0x200,
            0x40 + 0x201,
            0x40 + 0x21f,
            0x40 + 0x220,
            100_000,
            100_003,
        ];
        for &n in &sizes {
            let content = lcg_fill(n);
            let mut v = content.clone();
            mask_video(&mut v, &vmask);
            assert_eq!(
                v,
                ref_video(&content, &vmask),
                "mask_video mismatch at size {n}"
            );
            let mut a = content.clone();
            mask_audio(&mut a, &amask);
            assert_eq!(
                a,
                ref_audio(&content, &amask),
                "mask_audio mismatch at size {n}"
            );
        }
    }

    #[test]
    fn process_chunk_routes_and_masks_payloads() {
        let content = lcg_fill(0x300);
        let (video_mask, audio_mask) = get_mask(TEST_KEY);

        let mut video = Vec::new();
        process_chunk(
            &mut Reader::new(std::io::Cursor::new(content.clone())),
            b"@SFV",
            content.len(),
            0,
            &mut video,
            &mut None,
            Some(&video_mask),
            None,
        )
        .unwrap();
        assert_eq!(video, ref_video(&content, &video_mask));

        let mut audio = Vec::new();
        let mut audio_target = Some(&mut audio);
        process_chunk(
            &mut Reader::new(std::io::Cursor::new(content.clone())),
            b"@SFA",
            content.len(),
            0,
            &mut Vec::new(),
            &mut audio_target,
            None,
            Some(&audio_mask),
        )
        .unwrap();
        assert_eq!(audio, ref_audio(&content, &audio_mask));

        let mut plain_video = Vec::new();
        process_chunk(
            &mut Reader::new(std::io::Cursor::new(content.clone())),
            b"@SFV",
            content.len(),
            1,
            &mut plain_video,
            &mut None,
            Some(&video_mask),
            None,
        )
        .unwrap();
        assert_eq!(plain_video, content);

        let mut untouched = Vec::new();
        process_chunk(
            &mut Reader::new(std::io::Cursor::new(content.clone())),
            b"OTHER",
            content.len(),
            0,
            &mut untouched,
            &mut None,
            None,
            None,
        )
        .unwrap();
        assert!(untouched.is_empty());

        process_chunk(
            &mut Reader::new(std::io::Cursor::new(content.clone())),
            b"@SFA",
            content.len(),
            1,
            &mut Vec::new(),
            &mut None,
            None,
            Some(&audio_mask),
        )
        .unwrap();
    }

    #[test]
    fn mask_golden() {
        // Locks the exact byte output of mask_video/mask_audio so the SIMD/
        // auto-vectorization refactor stays bit-identical. Uses a synthetic key (TEST_KEY).
        let (vmask, amask) = get_mask(TEST_KEY);
        let content = lcg_fill(0x40 + 1_000_000); // > 0x200 so both passes run
        let mut v = content.clone();
        mask_video(&mut v, &vmask);
        let mut a = content.clone();
        mask_audio(&mut a, &amask);
        let (cv, ca) = (fnv(&v), fnv(&a));
        eprintln!("GOLDEN video={:#018x} audio={:#018x}", cv, ca);
        assert_eq!(cv, 0x01cb2bb02df7f48c, "mask_video output changed");
        assert_eq!(ca, 0x3b4a709ace2862ed, "mask_audio output changed");
    }

    #[test]
    fn bench_mask() {
        if std::env::var("USM_BENCH").is_err() {
            return;
        }
        let (vmask, amask) = get_mask(TEST_KEY);
        let n = std::env::var("USM_BENCH_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(48);
        let iters = std::env::var("USM_BENCH_ITERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(50);
        let content = lcg_fill(0x40 + n * 1024 * 1024);
        let mb = content.len() as f64 / 1e6;
        // In-place on owned buffers (no per-iter copy): this is exactly what the
        // caller now pays, since read_bytes already owns the buffer. Running the
        // same buffer repeatedly is fine for timing — the XOR work is constant.
        let mut vbuf = content.clone();
        let mut abuf = content.clone();

        // warm
        mask_video(&mut vbuf, &vmask);
        mask_audio(&mut abuf, &amask);
        std::hint::black_box((&vbuf, &abuf));

        let t = std::time::Instant::now();
        for _ in 0..iters {
            mask_video(&mut vbuf, &vmask);
            std::hint::black_box(&vbuf);
        }
        let ev = t.elapsed();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            mask_audio(&mut abuf, &amask);
            std::hint::black_box(&abuf);
        }
        let ea = t.elapsed();
        eprintln!(
            "mask_video: {:.3} ms/call, {:.0} MB/s  ({} MB x {} iters)",
            ev.as_secs_f64() * 1000.0 / iters as f64,
            mb * iters as f64 / ev.as_secs_f64(),
            n,
            iters
        );
        eprintln!(
            "mask_audio: {:.3} ms/call, {:.0} MB/s  ({} MB x {} iters)",
            ea.as_secs_f64() * 1000.0 / iters as f64,
            mb * iters as f64 / ea.as_secs_f64(),
            n,
            iters
        );
    }

    /// One raw stream chunk: header size 0x18, so the payload starts at 0x20.
    fn raw_chunk(sig: &[u8; 4], payload: &[u8], footer: usize, data_type: u8) -> Vec<u8> {
        let mut c = Vec::new();
        c.extend_from_slice(sig);
        c.extend_from_slice(&((0x18 + payload.len() + footer) as u32).to_be_bytes());
        c.extend_from_slice(&0x18u16.to_be_bytes());
        c.extend_from_slice(&(footer as u16).to_be_bytes());
        c.extend_from_slice(&[0, 0, 0, data_type]);
        c.extend_from_slice(&[0u8; 16]);
        c.extend_from_slice(payload);
        c.extend(std::iter::repeat_n(0xEEu8, footer));
        c
    }

    /// The chunk loop as it was before chunk headers were read in one call:
    /// a dozen small reads/seeks per chunk. Kept as the differential oracle.
    fn reference_chunks(
        data: &[u8],
        vmask: Option<&VideoMask>,
        amask: Option<&AudioMask>,
    ) -> Result<(Vec<u8>, Vec<u8>), UsmError> {
        let mut reader = Reader::new(std::io::Cursor::new(data));
        let (mut video, mut audio) = (Vec::new(), Vec::new());
        while let Ok(next_sig) = reader.read_bytes(4) {
            let block_size = reader.read_u32()?;
            let current_pos = reader.stream_position()?;
            let next_offset = current_pos + block_size as u64;
            let chunk_header_size = reader.read_u16()?;
            let chunk_footer_size = reader.read_u16()?;
            let _ = reader.read_bytes(3)?;
            let data_type = (reader.read_i8()? & 0b11) as u8;
            reader.seek(SeekFrom::Current(16))?;
            if &reader.read_bytes(13)? == b"#CONTENTS END" {
                reader.seek(SeekFrom::Start(next_offset))?;
                continue;
            }
            reader.seek(SeekFrom::Current(-13))?;
            let len = block_size as usize - chunk_header_size as usize - chunk_footer_size as usize;
            let mut content = reader.read_bytes(len)?;
            if &next_sig == b"@SFV" {
                if let (0, Some(m)) = (data_type, vmask) {
                    mask_video(&mut content, m);
                }
                video.extend_from_slice(&content);
            } else if &next_sig == b"@SFA" {
                if let (0, Some(m)) = (data_type, amask) {
                    mask_audio(&mut content, m);
                }
                audio.extend_from_slice(&content);
            }
            reader.seek(SeekFrom::Start(next_offset))?;
        }
        Ok((video, audio))
    }

    fn new_chunks_memory(
        data: &[u8],
        vmask: Option<&VideoMask>,
        amask: Option<&AudioMask>,
    ) -> Result<(Vec<u8>, Vec<u8>), UsmError> {
        let mut reader = Reader::new(std::io::Cursor::new(data));
        let streams =
            extract_usm_chunks_to_memory(&mut reader, "t".into(), true, vmask, amask, None, None)?;
        Ok((streams[0].data.clone(), streams[1].data.clone()))
    }

    /// The in-memory loop as it was before a payload read also took the next
    /// chunk's prefix: one read for the prefix, one for the payload, one seek.
    fn seeking_chunks_memory(
        data: &[u8],
        vmask: Option<&VideoMask>,
        amask: Option<&AudioMask>,
    ) -> Result<(Vec<u8>, Vec<u8>), UsmError> {
        let mut reader = Reader::new(std::io::Cursor::new(data));
        let (mut video, mut audio) = (Vec::new(), Vec::new());
        let mut chunk_start = 0;
        while let Some(chunk) = read_chunk_header(&mut reader, chunk_start)? {
            let out = match &chunk.sig {
                b"@SFV" => Some(&mut video),
                b"@SFA" => Some(&mut audio),
                _ => None,
            };
            if let (false, Some(out)) = (chunk.contents_end, out) {
                let start = out.len();
                let len = chunk.read_data_len();
                let from_head = len.min(chunk.head.len());
                out.extend_from_slice(&chunk.head[..from_head]);
                reader.read_into_vec(len - from_head, out)?;
                if chunk.data_type == 0 {
                    if let (b"@SFV", Some(m)) = (&chunk.sig, vmask) {
                        mask_video(&mut out[start..], m);
                    } else if let (b"@SFA", Some(m)) = (&chunk.sig, amask) {
                        mask_audio(&mut out[start..], m);
                    }
                }
            }
            chunk_start = reader.seek(SeekFrom::Start(chunk.next_offset))?;
        }
        Ok((video, audio))
    }

    fn new_chunks_writer(
        data: &[u8],
        vmask: Option<&VideoMask>,
        amask: Option<&AudioMask>,
    ) -> Result<(Vec<u8>, Vec<u8>), UsmError> {
        let mut reader = Reader::new(std::io::Cursor::new(data));
        let (mut video, mut audio) = (Vec::new(), Vec::new());
        extract_usm_chunks(&mut reader, &mut video, Some(&mut audio), vmask, amask)?;
        Ok((video, audio))
    }

    #[test]
    fn chunk_loop_matches_reference() {
        let (vmask, amask) = get_mask(TEST_KEY);
        let mut stream = Vec::new();
        stream.extend(raw_chunk(b"@SFV", &lcg_fill(0x400), 4, 0)); // masked size
        stream.extend(raw_chunk(b"@SFA", &lcg_fill(0x180), 0, 0)); // no footer
        stream.extend(raw_chunk(b"@SFA", b"tiny!", 3, 0)); // payload < 13 bytes
        stream.extend(raw_chunk(b"@SFV", &[], 0, 0)); // empty payload
        stream.extend(raw_chunk(b"@SFV", &lcg_fill(0x300), 8, 1)); // metadata
        stream.extend(raw_chunk(b"@CUE", &lcg_fill(0x40), 0, 0)); // ignored
        stream.extend(raw_chunk(b"@SFV", b"#CONTENTS END===", 0, 2));
        stream.extend(raw_chunk(b"@SFA", &lcg_fill(0x250), 2, 0)); // after one end
        stream.extend(raw_chunk(b"@SFV", &lcg_fill(0x60), MAX_READ_THROUGH, 0)); // longest footer read through
        stream.extend(raw_chunk(b"@SFV", &lcg_fill(0x60), MAX_READ_THROUGH + 1, 0)); // footer skipped by seek
        stream.extend(raw_chunk(b"@SFV", &lcg_fill(13), 0, 0)); // payload ends with the prefix
        stream.extend(raw_chunk(b"@SFA", &lcg_fill(14), 1, 0));
        stream.extend(raw_chunk(b"@SFA", b"#CONTENTS END===", 0, 2));

        let masks: [(Option<&VideoMask>, Option<&AudioMask>); 2] =
            [(None, None), (Some(&vmask), Some(&amask))];
        for (vm, am) in masks {
            // Clean end, and trailing bytes too short for a signature.
            for tail in [&[][..], &[1, 2, 3][..]] {
                let mut data = stream.clone();
                data.extend_from_slice(tail);
                let want = reference_chunks(&data, vm, am).unwrap();
                assert!(!want.0.is_empty() && !want.1.is_empty());
                assert_eq!(new_chunks_memory(&data, vm, am).unwrap(), want);
                assert_eq!(new_chunks_writer(&data, vm, am).unwrap(), want);
            }
        }

        // A chunk cut off anywhere after its signature is an error for both.
        let last = raw_chunk(b"@SFV", &lcg_fill(0x40), 4, 0);
        for cut in [4, 10, 0x20, 0x2C, 0x2D, 0x40, last.len() - 5] {
            let mut data = stream.clone();
            data.extend_from_slice(&last[..cut]);
            assert!(reference_chunks(&data, None, None).is_err(), "cut {cut}");
            assert!(new_chunks_memory(&data, None, None).is_err(), "cut {cut}");
            assert!(new_chunks_writer(&data, None, None).is_err(), "cut {cut}");
        }

        // The in-memory path reads each payload together with the next chunk's
        // prefix: wherever the stream ends, it must agree with the seeking
        // loop on the output, or on the error.
        for (vm, am) in masks {
            for cut in 0..=stream.len() {
                let want = seeking_chunks_memory(&stream[..cut], vm, am);
                let got = new_chunks_memory(&stream[..cut], vm, am);
                match (want, got) {
                    (Ok(want), Ok(got)) => assert!(want == got, "cut {cut}"),
                    (Err(want), Err(got)) => {
                        assert_eq!(want.to_string(), got.to_string(), "cut {cut}")
                    }
                    (want, got) => panic!(
                        "cut {cut}: reference ok={}, in-memory ok={}",
                        want.is_ok(),
                        got.is_ok()
                    ),
                }
            }
        }
    }

    #[test]
    fn chunk_loop_handles_headers_that_overlap_the_payload() {
        // Header + footer sizes below 0x18 put the next chunk inside this
        // payload; the reader must go back to it rather than read through.
        let mut overlapping = raw_chunk(b"@SFV", &lcg_fill(0x80), 0, 0);
        overlapping[8..10].copy_from_slice(&0x10u16.to_be_bytes());
        let mut stream = overlapping.clone();
        stream.truncate(8 + 0x18 + 0x80 - 8); // next chunk starts 8 bytes early
        stream.extend(raw_chunk(b"@SFA", &lcg_fill(0x30), 0, 0));
        stream.extend(raw_chunk(b"@SFV", &lcg_fill(0x30), 4, 0));

        // The 8-byte-longer payload of the first chunk overlaps the second.
        stream[4..8].copy_from_slice(&((0x18 + 0x80 - 8) as u32).to_be_bytes());
        let want = reference_chunks(&stream, None, None).unwrap();
        assert_eq!(want.0.len(), 0x80 + 0x30);
        assert_eq!(new_chunks_memory(&stream, None, None).unwrap(), want);
        assert_eq!(new_chunks_writer(&stream, None, None).unwrap(), want);
    }
}
