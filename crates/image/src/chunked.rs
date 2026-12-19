use std::borrow::Cow;
use std::ops::Range;

pub struct ChunkedData {
    chunks: Vec<Vec<u8>>,
    chunk_size: usize,
    len: usize,
}

impl ChunkedData {
    pub fn from_chunks(chunks: Vec<Vec<u8>>) -> Self {
        let chunk_size = chunks.first().map_or(1, |chunk| chunk.len().max(1));
        assert!(
            chunks.iter().rev().skip(1).all(|chunk| chunk.len() == chunk_size),
            "all chunks except the last must be {chunk_size} bytes"
        );
        assert!(
            chunks.last().is_none_or(|chunk| chunk.len() <= chunk_size),
            "the last chunk must be at most {chunk_size} bytes"
        );

        let len = chunks.iter().map(Vec::len).sum();
        Self {
            chunks,
            chunk_size,
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn starts_with(&self, prefix: &[u8]) -> bool {
        self.len >= prefix.len() && *self.slice(0..prefix.len()) == *prefix
    }

    pub fn slice(&self, range: Range<usize>) -> Cow<'_, [u8]> {
        let len = range.end.saturating_sub(range.start);
        let chunk = range.start / self.chunk_size;
        let start = range.start % self.chunk_size;

        if range.end <= self.len
            && self.chunks.get(chunk).is_some_and(|chunk| {
                start
                    .checked_add(len)
                    .is_some_and(|end| end <= self.chunk_size && end <= chunk.len())
            })
        {
            return Cow::Borrowed(&self.chunks[chunk][start..start + len]);
        }

        let mut buf = vec![0; len];
        self.read(range.start, &mut buf);
        Cow::Owned(buf)
    }

    pub fn read(&self, offset: usize, buf: &mut [u8]) {
        let mut done = 0;

        while done < buf.len() {
            let Some(position) = offset.checked_add(done) else {
                break;
            };
            if position >= self.len {
                break;
            }
            let Some(chunk) = self.chunks.get(position / self.chunk_size) else {
                break;
            };
            let start = position % self.chunk_size;
            let count = (chunk.len() - start).min(buf.len() - done);

            buf[done..done + count].copy_from_slice(&chunk[start..start + count]);
            done += count;
        }

        buf[done..].fill(0);
    }

    pub fn into_vec(mut self) -> Vec<u8> {
        if self.chunks.len() == 1 {
            return self.chunks.pop().unwrap();
        }

        self.chunks.concat()
    }
}

impl From<Vec<u8>> for ChunkedData {
    fn from(data: Vec<u8>) -> Self {
        Self::from_chunks(vec![data])
    }
}
