//! A Rust port of Defuddle's HTML content extraction.
//!
//! [`parse`] extracts simplified HTML. [`core::parse_reported`] also returns the selected
//! root and retry information. Use [`core::parse_with`] to enable optional extraction rules.
//!
//! ```
//! let html = "<html><body><article><p>Example article text.</p></article></body></html>";
//! let content = defuddle_rust::parse(html, Some("https://example.com/article"));
//! assert!(content.contains("Example article text."));
//! ```

pub mod constants;
pub mod core;
pub mod depth_guard;
pub mod dom;
pub mod elements;
pub mod find_content;
pub mod metadata;
pub mod removals;
pub mod schema_rung;
mod srcset;
pub mod standardize;
pub mod streamed;
mod text;
pub(crate) mod tree_index;
pub mod urls;

pub use crate::core::parse;
