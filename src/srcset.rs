//! Shared parsing for image candidate selection and URL rewriting.

use parse_srcset::{parse_srcset, ImageCandidate};

pub(crate) fn candidates(input: &str) -> impl Iterator<Item = ImageCandidate> {
    // An overflowing exponent can parse as infinity, which cannot be written as a density.
    parse_srcset(input)
        .into_iter()
        .filter(|candidate| candidate.density.is_none_or(f64::is_finite))
}
