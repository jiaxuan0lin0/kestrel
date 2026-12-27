//! A file of named arrays, compressed (zstd, the fastest level) and decompressed by several threads: compressed chunks of
//! 4 MiB one after the other, then the index, its length and MAGIC. A file appears under its name when it is complete.
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

const MAGIC: &[u8; 8] = b"DXARRAY1";
const CHUNK: usize = 4 << 20;
/// Bytes per write(): one page. With larger writes Linux asks for large page-cache folios, and on a node with fragmented
/// memory every one of them waits for compaction (measured on XFS: 16 MB/s).
const PAGE: usize = 4096;

pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: usize,
    chunks: Vec<u64>,
}

fn put(index: &mut Vec<u8>, value: usize) {
    index.extend((value as u64).to_le_bytes());
}

fn put_text(index: &mut Vec<u8>, text: &str) {
    put(index, text.len());
    index.extend(text.as_bytes());
}

fn pages(file: &mut File, data: &[u8]) -> Result<()> {
    data.chunks(PAGE).try_for_each(|page| file.write_all(page))
}

pub fn write(path: &Path, arrays: &[(String, String, Vec<usize>, &[u8])]) -> Result<()> {
    let name = path.file_name().ok_or(ErrorKind::InvalidInput)?.to_string_lossy();
    let temporary = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let result = (|| {
        let mut file = File::create(&temporary)?;
        let mut index = Vec::new();
        put(&mut index, arrays.len());
        for (name, dtype, shape, data) in arrays {
            put_text(&mut index, name);
            put_text(&mut index, dtype);
            put(&mut index, shape.len());
            shape.iter().for_each(|&n| put(&mut index, n));
            put(&mut index, data.len());
            // A few chunks per thread at a time: the memory stays small and the file is written in order.
            for group in data.chunks(CHUNK * 4 * rayon::current_num_threads()) {
                let packed: Vec<Vec<u8>> =
                    group.par_chunks(CHUNK).map(|chunk| zstd::bulk::compress(chunk, 1)).collect::<Result<_>>()?;
                for chunk in packed {
                    put(&mut index, chunk.len());
                    pages(&mut file, &chunk)?;
                }
            }
        }
        let length = index.len();
        put(&mut index, length);
        index.extend(MAGIC);
        pages(&mut file, &index)?;
        file.sync_all()?;
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

struct Cursor<'a>(&'a [u8]);

impl Cursor<'_> {
    fn number(&mut self) -> Result<usize> {
        let (head, tail) = self.0.split_first_chunk::<8>().ok_or(ErrorKind::UnexpectedEof)?;
        self.0 = tail;
        Ok(u64::from_le_bytes(*head) as usize)
    }

    fn text(&mut self) -> Result<String> {
        let length = self.number()?;
        let (head, tail) = self.0.split_at_checked(length).ok_or(ErrorKind::UnexpectedEof)?;
        self.0 = tail;
        String::from_utf8(head.to_vec()).map_err(|error| Error::new(ErrorKind::InvalidData, error))
    }
}

pub fn index(file: &mut File) -> Result<Vec<Entry>> {
    let mut end = [0u8; 16];
    file.seek(SeekFrom::End(-16))?;
    file.read_exact(&mut end)?;
    if &end[8..] != MAGIC {
        return Err(Error::new(ErrorKind::InvalidData, "not a file of arrays"));
    }
    let length = i64::from_le_bytes(end[..8].try_into().unwrap());
    let mut bytes = vec![0u8; length as usize];
    file.seek(SeekFrom::End(-16 - length))?;
    file.read_exact(&mut bytes)?;
    let mut cursor = Cursor(&bytes);
    (0..cursor.number()?)
        .map(|_| {
            let (name, dtype) = (cursor.text()?, cursor.text()?);
            let dimensions = cursor.number()?;
            let shape = (0..dimensions).map(|_| cursor.number()).collect::<Result<_>>()?;
            let bytes = cursor.number()?;
            let chunks = (0..bytes.div_ceil(CHUNK)).map(|_| cursor.number().map(|n| n as u64)).collect::<Result<_>>()?;
            Ok(Entry { name, dtype, shape, bytes, chunks })
        })
        .collect()
}

/// Reads every array into its buffer of ``entry.bytes`` bytes.
pub fn read(file: &File, entries: &[Entry], buffers: Vec<&mut [u8]>) -> Result<()> {
    let mut offset = 0;
    let mut work = Vec::new();
    for (entry, buffer) in entries.iter().zip(buffers) {
        for (&length, target) in entry.chunks.iter().zip(buffer.chunks_mut(CHUNK)) {
            work.push((offset, length as usize, target));
            offset += length;
        }
    }
    work.into_par_iter().try_for_each(|(offset, length, target)| {
        let mut packed = vec![0u8; length];
        file.read_exact_at(&mut packed, offset)?;
        zstd::bulk::decompress_to_buffer(&packed, target).map(|_| ())
    })
}
