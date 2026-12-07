//! A Rust port of defuddle's content extraction, exposed to Python.
//!
//! Defuddle is ~22k lines of TypeScript. This crate ports the extraction core and leaves out the
//! parts that are wrong for offline crawl data or have no Rust equivalent -- see the README for
//! what is and is not ported, and why.
//!
//! The port is deliberately shaped like the original: one module per upstream file, same names.
//! During a transcription this large, being able to put `standardize.ts` and `standardize.rs`
//! side by side is worth more than a tidier decomposition.
//!
//! The Python surface is one function, a variant that also says how the answer was reached, and the math rule:
//!
//! ```python
//! import defuddle_rust
//! simplified_html = defuddle_rust.parse(raw_html, url)
//! simplified_html, report = defuddle_rust.parse_reported(raw_html, url)  # {"rung", "root", "runs", ...}
//! # the crate's departures from upstream are keyword switches, off unless asked for (README, "Departures from
//! # upstream"); HarkParser turns them all on
//! simplified_html, report = defuddle_rust.parse_reported(
//!     raw_html, url, hidden_root_guard=True, keep_content_forms=True, convert_mathml=True, attach_sup_sub=True,
//!     formula_images=True,
//! )
//! # the math rule alone, one fragment a formula, on markup this crate did not produce (readability's parse of the
//! # page, a domain rule's); `math_selectors()` names the elements it reads
//! [standardized] = defuddle_rust.standardize_math(['<math><mi>x</mi></math>'], convert_mathml=True)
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
pub mod standardize;
pub mod streamed;
pub(crate) mod tree_index;
pub mod urls;

pub use crate::core::parse;

#[cfg(feature = "extension-module")]
mod python {
    use pyo3::prelude::*;
    use pyo3::types::PyAny;

    use crate::core::Divergences;

    /// Reduce a raw HTML document to simplified HTML.
    ///
    /// Mirrors `BaseParser.parse` on the Python side: HTML in, HTML out, and an empty string
    /// rather than an exception for input it cannot make sense of.
    ///
    /// The keyword-only switches are this crate's departures from upstream (`core::Divergences`);
    /// each defaults to upstream's behaviour.
    #[pyfunction]
    #[pyo3(signature = (html, url=None, *, hidden_root_guard=false, keep_content_forms=false, convert_mathml=false, attach_sup_sub=false, formula_images=false))]
    fn parse(
        py: Python<'_>,
        html: &str,
        url: Option<&str>,
        hidden_root_guard: bool,
        keep_content_forms: bool,
        convert_mathml: bool,
        attach_sup_sub: bool,
        formula_images: bool,
    ) -> String {
        let divergences = Divergences {
            hidden_root_guard,
            keep_content_forms,
            convert_mathml,
            attach_sup_sub,
            formula_images,
        };
        // Extraction touches no Python objects, so the GIL is released for its duration -- this
        // is the whole point of a native extension in a thread-pooled pipeline.
        py.detach(|| crate::core::parse_with(html, url, &divergences))
    }

    /// Reduce a document, and say which rung of the retry ladder produced the answer.
    ///
    /// Returns `(content, report)`: `content` is exactly what `parse` returns, and `report` is
    /// `{"rung": str, "root": str, "runs": int, "hidden_roots_refused": int, "content_forms_unwrapped": int}` -- see
    /// `core::Report` for the rung names. The report costs one structural path per pipeline run,
    /// and changes nothing about the answer.
    #[pyfunction]
    #[pyo3(signature = (html, url=None, *, hidden_root_guard=false, keep_content_forms=false, convert_mathml=false, attach_sup_sub=false, formula_images=false))]
    fn parse_reported(
        py: Python<'_>,
        html: &str,
        url: Option<&str>,
        hidden_root_guard: bool,
        keep_content_forms: bool,
        convert_mathml: bool,
        attach_sup_sub: bool,
        formula_images: bool,
    ) -> PyResult<(String, Py<PyAny>)> {
        let divergences = Divergences {
            hidden_root_guard,
            keep_content_forms,
            convert_mathml,
            attach_sup_sub,
            formula_images,
        };
        let (content, report) =
            py.detach(|| crate::core::parse_reported_with(html, url, &divergences));
        let d = pyo3::types::PyDict::new(py);
        d.set_item("rung", report.rung)?;
        d.set_item("root", report.root)?;
        d.set_item("runs", report.runs)?;
        d.set_item("hidden_roots_refused", report.hidden_roots_refused)?;
        d.set_item("content_forms_unwrapped", report.content_forms_unwrapped)?;
        Ok((content, d.into_any().unbind()))
    }

    /// Reduce a document *and* report what each pipeline stage did to the main-content element.
    ///
    /// Returns `(content, stages)`, where each stage is a dict matching the shape emitted by
    /// `tools/defuddle_stages.mjs` on the Node side so the two can be diffed directly.
    #[pyfunction]
    #[pyo3(signature = (html, url=None, *, hidden_root_guard=false, keep_content_forms=false, convert_mathml=false, attach_sup_sub=false, formula_images=false))]
    fn parse_traced(
        py: Python<'_>,
        html: &str,
        url: Option<&str>,
        hidden_root_guard: bool,
        keep_content_forms: bool,
        convert_mathml: bool,
        attach_sup_sub: bool,
        formula_images: bool,
    ) -> PyResult<(String, Vec<Py<PyAny>>)> {
        let divergences = Divergences {
            hidden_root_guard,
            keep_content_forms,
            convert_mathml,
            attach_sup_sub,
            formula_images,
        };
        let (content, stages) =
            py.detach(|| crate::core::parse_traced_with(html, url, &divergences));
        let rows = stages
            .into_iter()
            .map(|s| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("pass", s.pass)?;
                d.set_item("stage", s.stage)?;
                d.set_item("main", s.main)?;
                d.set_item("text_len", s.text_len)?;
                d.set_item("html_len", s.html_len)?;
                d.set_item("text_head", s.text_head)?;
                d.set_item("text_tail", s.text_tail)?;
                Ok(d.into_any().unbind())
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((content, rows))
    }

    /// Each fragment standardized as a page's math is, or `None` for one left as it came;
    /// `elements::math::standardize_math` says what a fragment holds and what comes back. Send all of one parse's
    /// fragments in one call: the `fastCheck` is made once over them. `convert_mathml` and `formula_images` are
    /// `Divergences::convert_mathml` and `Divergences::formula_images`, with `parse`'s defaults; the image step runs
    /// on a fragment's images first, as on a page.
    #[pyfunction]
    #[pyo3(signature = (fragments, *, convert_mathml=false, formula_images=false))]
    fn standardize_math(
        py: Python<'_>,
        fragments: Vec<String>,
        convert_mathml: bool,
        formula_images: bool,
    ) -> Vec<Option<String>> {
        py.detach(|| {
            crate::elements::math::standardize_math(&fragments, convert_mathml, formula_images)
        })
    }

    /// The CSS selectors of the elements the math rule standardizes under `convert_mathml` (`elements::math`'s
    /// `MATH_SELECTORS` and `HARK_MATH_SELECTORS`, `fragment_selectors`), joined by commas, so a caller finds in its
    /// own tree the elements `standardize_math` will read.
    #[pyfunction]
    fn math_selectors() -> String {
        crate::elements::math::fragment_selectors()
    }

    /// The CSS selectors of every image the image step can turn into a formula
    /// (`elements::math::formula_image_selectors`), joined by commas, so a caller finds in its own tree the images
    /// `standardize_math` may read: with `formula_image_src_pattern`, wider than what the step converts, never
    /// narrower, so `standardize_math` answers `None` for some of what they name.
    #[pyfunction]
    fn formula_image_selectors() -> String {
        crate::elements::math::formula_image_selectors()
    }

    /// The image step's renderer test as one regular expression Python's `re` compiles, its case-blind flag `(?i)`
    /// at its start (`elements::math::formula_image_src_pattern`): an image whose `src` it is found in
    /// (`re.search(pattern, src)`) names a TeX renderer (`latex`, `mimetex`, `mathtex`) before its query, in any case,
    /// or is Google's TeX chart (`cht=tx`), and is one the step may convert by its `src`, when the alt is the TeX the
    /// URL carries. `formula_image_selectors` name these only in the spellings pages write (lxml's CSS has no
    /// case-blind match), so a caller adds the images this finds (`MimeTex.cgi`, `MathTex.cgi`) to those.
    #[pyfunction]
    fn formula_image_src_pattern() -> String {
        crate::elements::math::formula_image_src_pattern()
    }

    /// The marks the image step reads a formula image by: a dict of `classes` (`elements::math`'s
    /// `FORMULA_IMAGE_CLASSES`, each a token of the class attribute) and `selectors`
    /// (`elements::math::formula_image_selector_list`, the list `formula_image_selectors` joins), which
    /// `tests/test_math_markup.py` holds `math_markup.formula_image_marked` to.
    #[pyfunction]
    fn formula_image_marks(py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        use crate::elements::math as m;
        let marks = pyo3::types::PyDict::new(py);
        marks.set_item("classes", m::FORMULA_IMAGE_CLASSES.to_vec())?;
        marks.set_item("selectors", m::formula_image_selector_list())?;
        Ok(marks.unbind())
    }

    /// The schema.org rung's comment cut (`metadata::SCHEMA_COMMENTS`), the pattern that strips comments from a
    /// JSON-LD block before it is parsed, in Rust `regex` syntax: `parsers/reparse.py`'s `_COMMENTS` is its Python
    /// form, which `tests/test_parsers_reparse.py` holds to it.
    #[pyfunction]
    fn schema_comments() -> &'static str {
        crate::metadata::schema_comments_pattern()
    }

    /// The defuddle release the selector tables were generated from.
    #[pyfunction]
    fn defuddle_version() -> &'static str {
        crate::constants::DEFUDDLE_VERSION
    }

    /// The source this binary was built from: the git tree hash of `defuddle_rust/` as it stood on
    /// disk, stamped in by `make rust-build` and `make rust-wheel-linux`
    /// (`tools/defuddle_rust_source.sh`). `None` for a build made any other way.
    ///
    /// The version never changes and the wheel's filename never does either, so without this
    /// nothing can tell a current build from one made before the last Rust fix.
    #[pyfunction]
    fn build_source() -> Option<&'static str> {
        option_env!("DEFUDDLE_RUST_SOURCE")
    }

    /// Panic with `message`. A test hook: no page is known to panic the port, and the Python side
    /// must recognise the exception PyO3 really raises for a panic, not an imitation of its name.
    #[pyfunction]
    fn _panic(message: &str) {
        panic!("{message}");
    }

    #[pymodule]
    fn defuddle_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(parse, m)?)?;
        m.add_function(wrap_pyfunction!(parse_reported, m)?)?;
        m.add_function(wrap_pyfunction!(parse_traced, m)?)?;
        m.add_function(wrap_pyfunction!(standardize_math, m)?)?;
        m.add_function(wrap_pyfunction!(math_selectors, m)?)?;
        m.add_function(wrap_pyfunction!(formula_image_selectors, m)?)?;
        m.add_function(wrap_pyfunction!(formula_image_src_pattern, m)?)?;
        m.add_function(wrap_pyfunction!(formula_image_marks, m)?)?;
        m.add_function(wrap_pyfunction!(schema_comments, m)?)?;
        m.add_function(wrap_pyfunction!(defuddle_version, m)?)?;
        m.add_function(wrap_pyfunction!(build_source, m)?)?;
        m.add_function(wrap_pyfunction!(_panic, m)?)?;
        Ok(())
    }
}

/// mimalloc for every allocation the parser makes: a page builds and drops its DOM several times over, one copy
/// per run of the ladder, and glibc's malloc and free were 15% of the parse's time. 6.18 -> 5.94 ms per parse
/// on 2,975 pages, with identical content and report on every one -- an allocator cannot change what is computed.
/// It holds more at its peak: the supervised child peaked at 214 MiB over 2,000 of those pages, against 158. Built
/// with `local_dynamic_tls`, since Python loads this library late, when the static TLS the default model needs may
/// be gone ("cannot allocate memory in static TLS block"); it cost nothing measurable (5.65 against 5.66 ms).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
