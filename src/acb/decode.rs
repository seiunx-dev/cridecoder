//! High-level ACB → WAV decoding.
//!
//! Composes ACB extraction with the HCA decoder so callers can go straight from
//! an ACB to decoded audio without managing the intermediate HCA bytes
//! themselves. The per-AWB AFS2 subkey is applied automatically.

use std::collections::VecDeque;
use std::fs;
use std::io::{Cursor, Read, Seek};
use std::path::Path;
use std::sync::Mutex;

use thiserror::Error;

use crate::acb::extractor::{
    extract_acb_shared_to_memory, read_validated_acb, AcbCueWaveform, AcbWaveform, ExtractError,
};
use crate::hca::{HcaDecoder, HcaDecoderError};

/// A decoded ACB track held in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAcbTrack {
    /// Cue name of the track (also the output file stem).
    pub name: String,
    /// Cue id of the track (cue-table index).
    pub cue_id: i32,
    /// Output extension: `"wav"` for a decoded HCA track, otherwise the
    /// original waveform extension (non-HCA tracks are passed through raw).
    pub extension: String,
    /// Decoded WAV bytes (HCA), or the raw waveform bytes (non-HCA).
    pub data: Vec<u8>,
}

#[derive(Error, Debug)]
pub enum DecodeAcbError {
    #[error("ACB extraction failed: {0}")]
    Extract(#[from] ExtractError),
    #[error("HCA decode failed: {0}")]
    Hca(#[from] HcaDecoderError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// Extract an ACB and decode its HCA tracks to WAV, returning everything in
/// memory. The per-AWB AFS2 subkey is applied automatically, so encrypted
/// (type-56) ACBs only need the global `key`. Non-HCA tracks are returned
/// verbatim with their original extension.
pub fn decode_acb_to_wav_to_memory<R: Read + Seek>(
    acb_file: R,
    acb_file_path: Option<&Path>,
    key: Option<u64>,
) -> Result<Vec<DecodedAcbTrack>, DecodeAcbError> {
    decode_acb_to_wav_to_memory_parallel(acb_file, acb_file_path, key, 1)
}

/// Multithreaded [`decode_acb_to_wav_to_memory`]: waveforms are decoded
/// concurrently by up to `threads` workers, and when there are fewer HCA
/// waveforms than threads each one additionally uses block-parallel HCA
/// decoding ([`HcaDecoder::decode_to_wav_parallel`]) with the remaining
/// budget. Output is identical to the serial version. `threads <= 1` decodes
/// serially.
///
/// A waveform shared by several cues is decoded once and the result handed to
/// each of them.
pub fn decode_acb_to_wav_to_memory_parallel<R: Read + Seek>(
    acb_file: R,
    acb_file_path: Option<&Path>,
    key: Option<u64>,
    threads: usize,
) -> Result<Vec<DecodedAcbTrack>, DecodeAcbError> {
    let (decoded, cues) = decode_acb_waveforms_to_memory(acb_file, acb_file_path, key, threads)?;
    Ok(expand_to_cues(decoded, cues, threads))
}

/// The work of [`decode_acb_to_wav_to_memory_parallel`] before each cue gets
/// its own copy: every distinct waveform decoded once, plus the cues in track
/// order, each naming its waveform by index. For callers that can share one
/// buffer between the cues of a waveform.
pub(crate) fn decode_acb_waveforms_to_memory<R: Read + Seek>(
    acb_file: R,
    acb_file_path: Option<&Path>,
    key: Option<u64>,
    threads: usize,
) -> Result<(Vec<DecodedWaveform>, Vec<AcbCueWaveform>), DecodeAcbError> {
    let (waveforms, cues) = extract_acb_shared_to_memory(acb_file, acb_file_path)?;

    let hca_count = waveforms.iter().filter(|w| w.extension == "hca").count();
    if threads <= 1 || hca_count == 0 {
        let mut decoded = Vec::with_capacity(waveforms.len());
        for waveform in waveforms {
            decoded.push(decode_one_waveform(waveform, key, 1)?);
        }
        return Ok((decoded, cues));
    }

    // Split the thread budget: one worker per HCA waveform (capped at
    // `threads`), and whatever is left over goes into block-parallel decoding
    // inside each one, so a single-waveform ACB still uses the full budget.
    let workers = threads.min(hca_count);
    // Round up so e.g. 10 threads / 6 waveforms gives each 2 block-threads
    // instead of leaving cores idle; the mild oversubscription is cheaper.
    let per_waveform_threads = threads.div_ceil(workers);

    let count = waveforms.len();
    let queue: Mutex<VecDeque<(usize, AcbWaveform)>> =
        Mutex::new(waveforms.into_iter().enumerate().collect());
    let mut slots: Vec<Option<Result<DecodedWaveform, DecodeAcbError>>> =
        (0..count).map(|_| None).collect();
    let slot_results: Vec<Mutex<&mut Option<_>>> = slots.iter_mut().map(Mutex::new).collect();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let queue = &queue;
            let slot_results = &slot_results;
            // Explicit stack size: workers clone ClHca (~170 KiB) and
            // spawn nested block-decode workers; the 2 MiB spawn default
            // (absent RUST_MIN_STACK) overflows on some targets in debug.
            std::thread::Builder::new()
                .name("acb-decode".into())
                .stack_size(8 << 20)
                .spawn_scoped(scope, move || loop {
                    let Some((idx, waveform)) = queue.lock().unwrap().pop_front() else {
                        break;
                    };
                    let result = decode_one_waveform(waveform, key, per_waveform_threads);
                    **slot_results[idx].lock().unwrap() = Some(result);
                })
                .expect("spawn ACB decode worker");
        }
    });
    drop(slot_results);

    // Propagate the first failure in track order (matching serial behavior):
    // waveforms are listed in order of the first cue that plays them.
    let mut decoded = Vec::with_capacity(count);
    for slot in slots {
        decoded.push(slot.expect("worker filled every slot")?);
    }
    Ok((decoded, cues))
}

/// A waveform after decoding, before it is handed to the cues that play it.
pub(crate) struct DecodedWaveform {
    /// `"wav"` for a decoded HCA waveform, otherwise the original extension.
    pub extension: String,
    /// Decoded WAV bytes (HCA), or the raw waveform bytes (non-HCA).
    pub data: Vec<u8>,
}

/// Decode a single waveform: HCA -> WAV (block-parallel when
/// `hca_threads > 1`), anything else passed through verbatim.
fn decode_one_waveform(
    waveform: AcbWaveform,
    key: Option<u64>,
    hca_threads: usize,
) -> Result<DecodedWaveform, DecodeAcbError> {
    if waveform.extension != "hca" {
        return Ok(DecodedWaveform {
            extension: waveform.extension,
            data: waveform.data,
        });
    }

    let input_len = waveform.data.len() as u64;
    let mut decoder = HcaDecoder::from_reader(Cursor::new(waveform.data))?;
    if let Some(k) = key {
        decoder.set_encryption_key(k, waveform.subkey as u64);
    }
    // The WAV size is known up front; reserving it spares the growth copies.
    let mut wav = Vec::with_capacity(decoder.wav_len(input_len).unwrap_or(0));
    decoder.decode_to_wav_parallel(&mut wav, hca_threads)?;
    Ok(DecodedWaveform {
        extension: "wav".to_string(),
        data: wav,
    })
}

/// One output track per cue, in cue order. The last cue of each waveform
/// takes its buffer; earlier ones get a copy, made by up to `threads` workers
/// since copying a shared waveform to many cues can outweigh decoding it.
fn expand_to_cues(
    decoded: Vec<DecodedWaveform>,
    cues: Vec<AcbCueWaveform>,
    threads: usize,
) -> Vec<DecodedAcbTrack> {
    /// Copy work below this per worker is not worth a thread.
    const MIN_COPY_BYTES_PER_WORKER: usize = 1 << 20;

    let mut last_cue = vec![usize::MAX; decoded.len()];
    for (index, cue) in cues.iter().enumerate() {
        last_cue[cue.waveform] = index;
    }
    let needs_copy: Vec<usize> = (0..cues.len())
        .filter(|&index| last_cue[cues[index].waveform] != index)
        .collect();
    let copy_bytes: usize = needs_copy
        .iter()
        .map(|&index| decoded[cues[index].waveform].data.len())
        .sum();
    let copy_of = |index: usize| decoded[cues[index].waveform].data.clone();

    let mut copies: Vec<Option<Vec<u8>>> = (0..cues.len()).map(|_| None).collect();
    let workers = threads
        .min(needs_copy.len())
        .min(copy_bytes / MIN_COPY_BYTES_PER_WORKER);
    if workers <= 1 {
        for &index in &needs_copy {
            copies[index] = Some(copy_of(index));
        }
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = needs_copy
                .chunks(needs_copy.len().div_ceil(workers))
                .map(|chunk| {
                    let copy_of = &copy_of;
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&index| (index, copy_of(index)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for handle in handles {
                for (index, data) in handle.join().expect("ACB copy worker panicked") {
                    copies[index] = Some(data);
                }
            }
        });
    }

    let mut decoded: Vec<Option<DecodedWaveform>> = decoded.into_iter().map(Some).collect();
    cues.into_iter()
        .zip(copies)
        .map(|(cue, copy)| {
            let slot = &mut decoded[cue.waveform];
            let (extension, data) = match copy {
                Some(data) => {
                    let waveform = slot.as_ref().expect("waveform outlives its cues");
                    (waveform.extension.clone(), data)
                }
                None => {
                    let waveform = slot.take().expect("waveform outlives its cues");
                    (waveform.extension, waveform.data)
                }
            };
            DecodedAcbTrack {
                name: cue.name,
                cue_id: cue.cue_id,
                extension,
                data,
            }
        })
        .collect()
}

/// Like [`decode_acb_to_wav_to_memory`], but writes each decoded track to
/// `target_dir` and returns the written paths.
pub fn decode_acb_to_wav<R: Read + Seek>(
    acb_file: R,
    target_dir: &Path,
    acb_file_path: Option<&Path>,
    key: Option<u64>,
) -> Result<Vec<String>, DecodeAcbError> {
    decode_acb_to_wav_parallel(acb_file, target_dir, acb_file_path, key, 1)
}

/// Multithreaded [`decode_acb_to_wav`]; see
/// [`decode_acb_to_wav_to_memory_parallel`] for the threading model.
pub fn decode_acb_to_wav_parallel<R: Read + Seek>(
    acb_file: R,
    target_dir: &Path,
    acb_file_path: Option<&Path>,
    key: Option<u64>,
    threads: usize,
) -> Result<Vec<String>, DecodeAcbError> {
    let tracks = decode_acb_to_wav_to_memory_parallel(acb_file, acb_file_path, key, threads)?;

    fs::create_dir_all(target_dir)?;
    let mut outputs = Vec::with_capacity(tracks.len());
    for track in tracks {
        let path = target_dir.join(format!("{}.{}", track.name, track.extension));
        fs::write(&path, &track.data)?;
        outputs.push(path.to_string_lossy().into_owned());
    }
    Ok(outputs)
}

/// Convenience wrapper over [`decode_acb_to_wav`] that reads from a file path
/// (also used to resolve sibling external streaming `.awb` archives).
pub fn decode_acb_to_wav_from_file(
    acb_path: &Path,
    target_dir: &Path,
    key: Option<u64>,
) -> Result<Vec<String>, DecodeAcbError> {
    decode_acb_to_wav_from_file_parallel(acb_path, target_dir, key, 1)
}

/// Multithreaded [`decode_acb_to_wav_from_file`]; see
/// [`decode_acb_to_wav_to_memory_parallel`] for the threading model.
pub fn decode_acb_to_wav_from_file_parallel(
    acb_path: &Path,
    target_dir: &Path,
    key: Option<u64>,
    threads: usize,
) -> Result<Vec<String>, DecodeAcbError> {
    // Slurp once so the parser reads from memory instead of issuing many small
    // syscalls against the file handle.
    let data = match read_validated_acb(acb_path)? {
        Some(d) => d,
        None => return Ok(Vec::new()),
    };
    decode_acb_to_wav_parallel(Cursor::new(data), target_dir, Some(acb_path), key, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_to_cues_shares_one_decode_between_cues() {
        let decoded = vec![
            DecodedWaveform {
                extension: "wav".to_string(),
                data: vec![1, 2, 3],
            },
            DecodedWaveform {
                extension: "adx".to_string(),
                data: vec![9],
            },
        ];
        let cue = |name: &str, cue_id: i32, waveform: usize| AcbCueWaveform {
            name: name.to_string(),
            cue_id,
            waveform,
        };
        let tracks = expand_to_cues(
            decoded,
            vec![cue("a", 0, 0), cue("b", 1, 1), cue("a_again", 2, 0)],
            4,
        );

        let expected = |name: &str, cue_id: i32, extension: &str, data: &[u8]| DecodedAcbTrack {
            name: name.to_string(),
            cue_id,
            extension: extension.to_string(),
            data: data.to_vec(),
        };
        assert_eq!(
            tracks,
            [
                expected("a", 0, "wav", &[1, 2, 3]),
                expected("b", 1, "adx", &[9]),
                expected("a_again", 2, "wav", &[1, 2, 3]),
            ]
        );
        assert!(expand_to_cues(Vec::new(), Vec::new(), 4).is_empty());
    }

    #[test]
    fn expand_to_cues_copies_large_waveforms_on_several_threads() {
        // Big enough that the copies are split between workers.
        let big: Vec<u8> = (0..3 << 20).map(|i| (i % 251) as u8).collect();
        let small = vec![7u8; 16];
        let waveform = |data: &Vec<u8>| DecodedWaveform {
            extension: "wav".to_string(),
            data: data.clone(),
        };
        let cues: Vec<AcbCueWaveform> = [0, 1, 0, 0, 1, 0, 0]
            .into_iter()
            .enumerate()
            .map(|(i, waveform)| AcbCueWaveform {
                name: format!("cue_{i}"),
                cue_id: i as i32,
                waveform,
            })
            .collect();

        for threads in [1, 3, 16] {
            let tracks = expand_to_cues(
                vec![waveform(&big), waveform(&small)],
                cues.clone(),
                threads,
            );
            assert_eq!(tracks.len(), cues.len());
            for (track, cue) in tracks.iter().zip(&cues) {
                assert_eq!(track.name, cue.name);
                assert_eq!(track.cue_id, cue.cue_id);
                assert_eq!(track.extension, "wav");
                let expected = if cue.waveform == 0 { &big } else { &small };
                assert!(
                    track.data == *expected,
                    "{} with {threads} threads",
                    cue.name
                );
            }
        }
    }
}
