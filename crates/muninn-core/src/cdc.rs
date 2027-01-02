//! Content-defined chunking (FastCDC / Gear hash) for edit-resilient prefix fingerprinting.

use std::sync::OnceLock;

use xxhash_rust::xxh3::xxh3_64;

use crate::request::Request;

fn gear_table() -> &'static [u64; 256] {
    static TABLE: OnceLock<[u64; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u64; 256];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for slot in &mut table {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = z ^ (z >> 31);
        }
        table
    })
}

/// Compute chunk end offsets for `bytes` using a rolling Gear hash.
/// Each emitted chunk has length in `[min_chunk, max_chunk]` (except possibly the trailing chunk).
pub fn cdc_boundaries(
    bytes: &[u8],
    min_chunk: usize,
    avg_chunk: usize,
    max_chunk: usize,
) -> Vec<usize> {
    assert!(min_chunk > 0, "min_chunk must be positive");
    assert!(avg_chunk >= min_chunk, "avg_chunk must be >= min_chunk");
    assert!(max_chunk >= avg_chunk, "max_chunk must be >= avg_chunk");

    let table = gear_table();
    let mask = avg_chunk.next_power_of_two().saturating_sub(1) as u64;
    let mut ends = Vec::new();
    let mut start = 0usize;

    while start < bytes.len() {
        let remaining = bytes.len() - start;
        if remaining <= min_chunk {
            ends.push(bytes.len());
            break;
        }
        let limit = start + remaining.min(max_chunk);
        let mut hash = 0u64;
        let mut cut = limit;

        for (offset, &b) in bytes[(start + min_chunk)..limit].iter().enumerate() {
            hash = (hash << 1).wrapping_add(table[b as usize]);
            if (hash & mask) == 0 {
                cut = start + min_chunk + offset + 1;
                break;
            }
        }
        ends.push(cut);
        start = cut;
    }

    ends
}

/// Hash a request into independent content-defined chunks (`xxh3_64` per chunk).
///
/// Unlike fixed-size chained hashing, inserting bytes near the start only shifts the edited
/// chunk; subsequent chunks re-synchronize at the same content-defined boundaries.
/// *(Experimental: vLLM uses fixed token blocks, so test in `huginn` before enabling.)*
pub fn cdc_fingerprint(
    req: &Request,
    min_chunk: usize,
    avg_chunk: usize,
    max_chunk: usize,
) -> Vec<u64> {
    let bytes = req.render();
    let mut start = 0usize;
    cdc_boundaries(&bytes, min_chunk, avg_chunk, max_chunk)
        .into_iter()
        .map(|end| {
            let h = xxh3_64(&bytes[start..end]);
            start = end;
            h
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resynchronizes_chunks_after_prefix_insertion() {
        let base_body: String = (0..120)
            .map(|i| format!("segment-{i:03}-content "))
            .collect();
        let edited_body = format!("TIMESTAMP=2027-01-02 {base_body}");

        let base = cdc_fingerprint(&Request::from_prompt("m", base_body), 32, 64, 256);
        let edited = cdc_fingerprint(&Request::from_prompt("m", edited_body), 32, 64, 256);

        let shared_tail = base.iter().filter(|h| edited.contains(h)).count();
        assert!(
            shared_tail >= base.len() / 2,
            "expected resynchronized chunks: shared={shared_tail}, base_len={}",
            base.len()
        );
    }

    #[test]
    fn respects_chunk_size_bounds() {
        let data = vec![b'a'; 1000];
        let ends = cdc_boundaries(&data, 32, 64, 128);
        let mut prev = 0;
        for (i, &end) in ends.iter().enumerate() {
            let len = end - prev;
            assert!(len <= 128);
            if i + 1 < ends.len() {
                assert!(len >= 32);
            }
            prev = end;
        }
        assert_eq!(prev, data.len());
    }
}
