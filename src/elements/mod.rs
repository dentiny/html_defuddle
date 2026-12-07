//! Ports of `src/elements/*.ts` -- transformations applied to particular kinds of element
//! (footnotes, callouts, code blocks, maths) rather than to the document as a whole.
//!
//! `math.full.ts` needs two libraries no crate offers -- `mathml-to-latex` and `temml` (the one
//! bidirectional candidate is v0.0.3 with a fifth of its surface documented). The first is
//! transcribed directly in [`mathml_to_latex`] and reached from [`math`], which is now the
//! full-bundle port rather than the core one: `data-latex` no longer carries only LaTeX the
//! page already had, but a conversion of the MathML when the page had none. That is what pages
//! shipping bare MathML need -- MathJax assistive markup above all, where the core path leaves
//! `data-latex` empty. The `temml` direction (LaTeX -> MathML, for a page with LaTeX and no
//! MathML) is not ported; see [`math`].
//!
//! `headings.ts` lives in `standardize::permalinks` rather than here, next to its one caller:
//! both `removePermalinkAnchors` and the heading rule group, which runs third of the four
//! ported groups in the `ELEMENT_STANDARDIZATION_RULES` sweep.

pub mod callouts;
pub mod code;
mod code_text;
pub mod footnotes;
pub mod images;
pub mod math;
pub mod math_renderings;
pub mod mathml_to_latex;
