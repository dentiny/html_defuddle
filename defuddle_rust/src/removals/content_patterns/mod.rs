//! Port of `src/removals/content-patterns.ts`.
//!
//! Split across two files because upstream is one 1,300-line module whose second half is a
//! single 958-line function: [`helpers`] holds the shared predicates plus the small exported
//! passes (`removeEyebrowLabel` among them), and [`by_pattern`] holds `removeByContentPattern`.

pub mod by_pattern;
pub mod helpers;
