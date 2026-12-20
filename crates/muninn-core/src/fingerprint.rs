use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::request::Request;

pub const DEFAULT_CHUNK_BYTES: usize = 128;

/// Hash the rendered request in `chunk_bytes`-sized chunks.
/// - Only FULL chunks count; a partial tail is ignored (it can't be a stable prefix yet).
/// - hash[i] = xxh3_64_with_seed(chunk_i, hash[i-1]), with a seed of 0 for the first.
/// - Panics if chunk_bytes == 0.
pub fn fingerprint(req: &Request, chunk_bytes: usize) -> Vec<u64> {
    assert!(chunk_bytes > 0, "chunk_bytes must be positive");
    let bytes = req.render();
    let mut seed = 0u64;
    bytes
        .chunks_exact(chunk_bytes)
        .map(|chunk| {
            seed = xxh3_64_with_seed(chunk, seed);
            seed
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Message;

    fn req(text: &str) -> Request {
        Request::from_prompt("m", text)
    }

    fn msg(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn deterministic() {
        let r = req(&"x".repeat(100));
        assert_eq!(fingerprint(&r, 16), fingerprint(&r, 16));
    }

    #[test]
    fn short_prompt_has_no_full_chunk() {
        assert!(fingerprint(&req("hi"), 16).is_empty());
    }

    #[test]
    fn chunk_count_is_floor_of_length_over_chunk_size() {
        let r = req(&"x".repeat(100));
        assert_eq!(fingerprint(&r, 16).len(), r.render().len() / 16);
    }

    #[test]
    fn shared_prefix_shares_leading_hashes() {
        // The rendered bytes share the first 69 bytes (5 header + 64 'S'),
        // so with 16-byte chunks the first 4 chunks are identical.
        let a = req(&format!("{}{}", "S".repeat(64), "A".repeat(64)));
        let b = req(&format!("{}{}", "S".repeat(64), "B".repeat(64)));
        let (fa, fb) = (fingerprint(&a, 16), fingerprint(&b, 16));
        assert!(fa.len() >= 5 && fb.len() >= 5);
        assert_eq!(fa[..4], fb[..4]);
        assert_ne!(fa[4], fb[4]);
    }

    #[test]
    fn hashes_are_chained_so_a_difference_poisons_everything_after_it() {
        // Differ only in the first content byte. From chunk 1 on, the raw
        // bytes are identical (all 'A'), yet every hash must differ.
        let a = req(&"A".repeat(64));
        let b = req(&format!("B{}", "A".repeat(63)));
        let (fa, fb) = (fingerprint(&a, 4), fingerprint(&b, 4));
        assert_eq!(fa.len(), fb.len());
        assert_eq!(fa[0], fb[0]); // "user" is the same
        for i in 1..fa.len() {
            assert_ne!(fa[i], fb[i], "chunk {i} should differ");
        }
    }

    #[test]
    fn extending_a_conversation_keeps_the_earlier_hashes() {
        let base = Request::new(
            "m",
            vec![msg("system", &"S".repeat(100)), msg("user", "hello there")],
        );
        let extended = Request::new(
            "m",
            vec![
                msg("system", &"S".repeat(100)),
                msg("user", "hello there"),
                msg("assistant", "general kenobi, you are a bold one"),
            ],
        );
        let (fa, fb) = (fingerprint(&base, 16), fingerprint(&extended, 16));
        assert!(!fa.is_empty());
        assert_eq!(fa[..], fb[..fa.len()]);
    }

    #[test]
    #[should_panic(expected = "chunk_bytes must be positive")]
    fn zero_chunk_bytes_panics() {
        let _ = fingerprint(&req("hello"), 0);
    }
}
