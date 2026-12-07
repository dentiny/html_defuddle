//! Port of `standardize.ts` -- standardizeElements, mergeAdjacentVersoCodeBlocks (lines 1289-1582).
//!
//! The pass that turns site-specific markup into standard HTML: LaTeX images into `<math>`, arXiv
//! LaTeXML equation tables and cross-reference links into plain content, layout tables into their
//! contents, `<lite-youtube>` into an iframe. Order matters throughout -- several steps depend on
//! an earlier one having already replaced the nodes they would otherwise match -- so the steps
//! below appear in upstream's order and the comments give the upstream line numbers.
//!
//! Two structural departures from the TypeScript, both forced and neither observable:
//!
//! * **No `Document` parameter.** Upstream needs `doc` for `createElement`/`createTextNode`;
//!   `dom_query` builds nodes by parsing an HTML fragment, so new markup is a string and the
//!   document is not needed. Text and attribute values are escaped on the way in ([`escape_text`],
//!   [`escape_attr`]) -- skipping that would turn `alt="a < b"` into a parse error.
//! * **Cross-file calls arrive as [`Externals`].** `standardizeElements` calls into
//!   `elements/math.base.ts` and the `ELEMENT_STANDARDIZATION_RULES` table, which are other
//!   modules of this port. They are passed in rather than imported so this file's own
//!   transcription -- the order of operations, which is the part that is easy to get wrong --
//!   does not wait on them.

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::dom::{class_name, compile, tag_name};

/// Compile a selector literal from this file. A failure is a bug here, not bad input.
fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("selector literal in elements.rs must compile")
}

static IMG_SRC: LazyLock<Matcher> = LazyLock::new(|| matcher("img[src]"));
static CODE_GT_PRE: LazyLock<Matcher> = LazyLock::new(|| matcher("code > pre"));
static EQUATION_TABLE: LazyLock<Matcher> =
    LazyLock::new(|| matcher("table.ltx_equation, table.ltx_eqn_table, table.ltx_equationgroup"));
static MATH: LazyLock<Matcher> = LazyLock::new(|| matcher("math"));
static TEX_ANNOTATION: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"annotation[encoding="application/x-tex"]"#));
static NOTE_OUTER: LazyLock<Matcher> = LazyLock::new(|| matcher("span.ltx_note_outer"));
static LTX_REF: LazyLock<Matcher> = LazyLock::new(|| matcher("a.ltx_ref"));
// `span.ltx_text.ltx_ref_tag` is a strict subset of `span.ltx_ref_tag`, so the second half of
// this selector can never match on its own. Upstream writes it that way; kept verbatim.
static REF_TAG: LazyLock<Matcher> =
    LazyLock::new(|| matcher("span.ltx_ref_tag, span.ltx_text.ltx_ref_tag"));
static TABLE: LazyLock<Matcher> = LazyLock::new(|| matcher("table"));
static CELL: LazyLock<Matcher> = LazyLock::new(|| matcher("td, th"));
static ROW: LazyLock<Matcher> = LazyLock::new(|| matcher("tr"));
static TABLE_MEDIA: LazyLock<Matcher> =
    LazyLock::new(|| matcher("img, picture, video, audio, iframe, svg, math"));
static VIDEO_NO_CONTROLS: LazyLock<Matcher> = LazyLock::new(|| matcher("video:not([controls])"));
static LITE_YOUTUBE: LazyLock<Matcher> = LazyLock::new(|| matcher("lite-youtube"));
static VERSO_PRE: LazyLock<Matcher> = LazyLock::new(|| matcher(r#"pre[data-verso-code="true"]"#));

/// `LOOKS_LIKE_LATEX_RE` from `elements/math.base.ts`, duplicated for the alt-text fallback.
static LOOKS_LIKE_LATEX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[a-zA-Z]{2,}").unwrap());
static BEGIN_ENVIRONMENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\begin\{").unwrap());
static LANGUAGE_CLASS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:^|\s)language-([a-z0-9_+-]+)(?:\s|$)").unwrap());
static TRAILING_NEWLINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\r?\n$").unwrap());
static BLANK_LINE_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

/// The signature of [`Externals::formula_image`].
pub type FormulaImage = fn(&NodeRef<'_>, Option<String>) -> Option<(String, bool)>;

/// The passes `standardizeElements` reaches into other upstream files for.
///
/// `None` means "this module is not wired up yet" and the step is skipped, which degrades the
/// pass exactly the way an empty rule table would: everything else still runs, in order.
#[derive(Default, Clone, Copy)]
pub struct Externals {
    /// `wrapRawLatexDelimiters` (`elements/math.base.ts`): wraps raw `$...$` runs in `<math>`.
    pub wrap_raw_latex_delimiters: Option<fn(&NodeRef<'_>)>,
    /// `extractLatexFromImageSrc` (`elements/math.base.ts`): LaTeX encoded in a rendering-service
    /// URL, or `None`. The alt-text fallback below is handled here, not by this hook.
    pub extract_latex_from_image_src: Option<fn(&str) -> Option<String>>,
    /// [`crate::core::Divergences::formula_images`] (`elements::math::formula_image`): given an image and what
    /// `standardize_elements`' `src` and alt tests read from it, the TeX to write and whether the image's own
    /// delimiters said display (`$$x$$`); `None` leaves the image. Unset, the tests' answer stands, as upstream's.
    pub formula_image: Option<FormulaImage>,
    /// The `ELEMENT_STANDARDIZATION_RULES` sweep (`standardize.ts` lines 1336-1357): for each
    /// rule, skip when `fastCheck` finds nothing, run `querySelectorAll(rule.selector)` inside a
    /// try/catch (upstream swallows selectors its engine cannot parse), and replace every hit
    /// with `rule.transform(el, doc)`. Returns the number of elements replaced.
    pub apply_standardization_rules: Option<fn(&NodeRef<'_>) -> usize>,
}

/// Convert embedded, site-specific and malformed markup inside `element` into standard HTML.
///
/// Mirrors `standardizeElements`, in place. Returns upstream's `processedCount`: the number of
/// elements replaced or removed by the conversion steps. Note that not every step counts -- the
/// `<video controls>` step does not, as upstream -- so the number is a debug signal, not a total.
pub fn standardize_elements(element: &NodeRef<'_>, ext: &Externals) -> usize {
    let mut processed = 0usize;

    // Only fires when MathJax/KaTeX are present but have not rendered (1300-1303).
    if let Some(wrap_raw_latex_delimiters) = ext.wrap_raw_latex_delimiters {
        wrap_raw_latex_delimiters(element);
    }

    // Images from LaTeX rendering services, by URL heuristic then by alt text (1305-1333).
    for img in select(element, &IMG_SRC) {
        if convert_formula_image(&img, ext) {
            processed += 1;
        }
    }

    if let Some(apply_standardization_rules) = ext.apply_standardization_rules {
        processed += apply_standardization_rules(element);
    }

    // Sites wrap a <pre> in an outer <code> as a highlight container; after the code-block rules
    // transform the inner <pre> that leaves <code><pre><code>...</code></pre></code> (1359-1367).
    for pre in select(element, &CODE_GT_PRE) {
        let Some(outer_code) = pre.parent() else {
            continue;
        };
        if tag_name(&outer_code) != "code" {
            continue;
        }
        // `outerCode.replaceWith(pre)`: anything else inside the outer <code> is discarded.
        outer_code.insert_before(&pre.id);
        outer_code.remove_from_parent();
    }

    // arXiv LaTeXML equation tables become <math>, before attribute stripping (1369-1398).
    for table in select(element, &EQUATION_TABLE) {
        let math_elements = select(&table, &MATH);
        if math_elements.is_empty() {
            continue;
        }

        let mut fragment = String::new();
        for math_el in &math_elements {
            let alttext = math_el
                .attr("alttext")
                .map(|a| a.to_string())
                .unwrap_or_default();
            let latex = if alttext.is_empty() {
                select(math_el, &TEX_ANNOTATION)
                    .first()
                    .map(|a| a.text().trim().to_string())
                    .unwrap_or_default()
            } else {
                alttext
            };
            if latex.is_empty() {
                continue;
            }

            // The table's class outranks the element's own `display` attribute, so an inline
            // <math> inside an .ltx_equation table is emitted as block.
            let is_block = math_el.attr("display").is_some_and(|d| &*d == "block")
                || table.has_class("ltx_equation")
                || table.has_class("ltx_equationgroup");

            fragment.push_str(&clean_math_html(&latex, is_block));
        }

        if !fragment.is_empty() {
            table.replace_with_html(fragment);
            processed += 1;
        }
    }

    // Hidden (display:none on arxiv.org) duplicate footnote marks (1400-1406).
    for outer in select(element, &NOTE_OUTER) {
        outer.remove_from_parent();
        processed += 1;
    }

    // Cross-reference numbers: the <span> survives attribute stripping but its parent <a> is
    // later removed by the exact selector `a[href^="#"][class*="ref" i]`, so the number is
    // flattened to text now (1408-1424).
    for link in select(element, &LTX_REF) {
        if select(&link, &REF_TAG).is_empty() {
            continue;
        }
        let text = link.text().to_string();
        if text.is_empty() {
            // `replace_with_html("")` parses to no nodes and is a no-op in dom_query, leaving
            // the link in place; upstream's empty text node does remove it. Remove it by hand.
            link.remove_from_parent();
        } else {
            link.replace_with_html(escape_text(&text));
        }
        processed += 1;
    }

    // Tables with no text and no media in any cell (1426-1436).
    for table in select(element, &TABLE) {
        if table.parent().is_none() {
            continue;
        }
        let cells = select(&table, &CELL);
        if !cells.is_empty()
            && cells.iter().all(|cell| cell.text().trim().is_empty())
            && select(&table, &TABLE_MEDIA).is_empty()
        {
            table.remove_from_parent();
            processed += 1;
        }
    }

    // Single-column layout tables -- styling, not data (1438-1467). Re-queried rather than
    // reusing the list above, as upstream: the tables just removed must not be revisited.
    for table in select(element, &TABLE) {
        if table.parent().is_none() {
            continue;
        }

        let direct_cells: Vec<NodeRef<'_>> = select(&table, &CELL)
            .into_iter()
            .filter(|cell| is_direct_table_child(cell, &table))
            .collect();

        if direct_cells.iter().any(|cell| tag_name(cell) == "th") {
            continue;
        }

        let direct_rows: Vec<NodeRef<'_>> = select(&table, &ROW)
            .into_iter()
            .filter(|row| is_direct_table_child(row, &table))
            .collect();
        if direct_rows.is_empty() {
            continue;
        }

        let is_single_column = direct_rows.iter().all(|tr| {
            direct_cells
                .iter()
                .filter(|cell| cell.parent().is_some_and(|p| p.id == tr.id))
                .count()
                <= 1
        });
        if !is_single_column {
            continue;
        }

        // Upstream fills a DocumentFragment and calls `table.replaceWith(fragment)`. There is no
        // fragment node here, so each child is moved to just before the table instead -- same
        // nodes, same order, same final position -- and the emptied table is then dropped.
        for cell in &direct_cells {
            for child in cell.children() {
                table.insert_before(&child.id);
            }
        }
        table.remove_from_parent();
        processed += 1;
    }

    // (1469-1472) -- deliberately not counted by upstream.
    for video in select(element, &VIDEO_NO_CONTROLS) {
        video.set_attr("controls", "");
    }

    // lite-youtube custom elements (1474-1491).
    for el in select(element, &LITE_YOUTUBE) {
        let Some(video_id) = el.attr("videoid") else {
            continue;
        };
        if video_id.is_empty() {
            continue;
        }
        let title = el
            .attr("videotitle")
            .map(|t| t.to_string())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| "YouTube video player".to_string());

        // Attribute order follows upstream's property assignments so the serialized output
        // matches the Node reference byte for byte.
        let iframe = format!(
            concat!(
                r#"<iframe width="560" height="315" src="https://www.youtube.com/embed/{}" "#,
                r#"title="{}" frameborder="0" allow="accelerometer; autoplay; clipboard-write; "#,
                r#"encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen="">"#,
                "</iframe>"
            ),
            escape_attr(&video_id),
            escape_attr(&title)
        );
        el.replace_with_html(iframe);
        processed += 1;
    }

    merge_adjacent_verso_code_blocks(element);

    processed
}

/// The image step of `standardizeElements` (lines 1305-1333) on one `<img>`: replaced by a `<math>` when it is a
/// formula, its TeX by the URL heuristic then by the alt text, or by [`Externals::formula_image`] when that is set.
/// Whether it was replaced; `standardize_elements` runs it over every `img[src]`, and
/// `elements::math::standardize_math` over a fragment's, so a formula image in another engine's parse of the page
/// becomes the formula a page's would.
///
/// Under `formula_image` an image that is the only element of a `<picture>` goes with the picture: the picture rule,
/// which runs after this step, would otherwise rebuild an image from the picture's `<source>`, deleting the `<math>`
/// (Doxygen's formulas, each a `<picture>` with a dark-mode source).
pub fn convert_formula_image(img: &NodeRef<'_>, ext: &Externals) -> bool {
    let Some(src) = img.attr("src") else {
        return false;
    };
    if src.is_empty() {
        return false;
    }

    let mut latex = ext
        .extract_latex_from_image_src
        .and_then(|extract| extract(&src))
        // JS `if (!latex)` treats "" as absent, so an empty result must fall through to alt.
        .filter(|l| !l.is_empty());

    if latex.is_none() {
        let alt = img.attr("alt").map(|a| a.to_string()).unwrap_or_default();
        if LOOKS_LIKE_LATEX.is_match(&alt) {
            latex = Some(alt);
        }
    }

    let found = match ext.formula_image {
        Some(formula_image) => formula_image(img, latex),
        None => latex.map(|latex| (latex, false)),
    };
    let Some((latex, displayed)) = found else {
        return false;
    };

    let target = match img.parent() {
        Some(picture)
            if ext.formula_image.is_some()
                && tag_name(&picture) == "picture"
                && picture
                    .element_children()
                    .iter()
                    .all(|child| child.id == img.id || tag_name(child) == "source") =>
        {
            picture
        }
        _ => *img,
    };

    // `childNodes.length === 1` counts text nodes, so `<p>\n  <img>\n</p>` is three children
    // and stays inline. Using element children here would wrongly promote it to display block.
    // `displayed` only adds blocks: an image without display delimiters (inline ones, or
    // none) is placed as upstream places it.
    let is_block = displayed
        || BEGIN_ENVIRONMENT.is_match(&latex)
        || target.parent().is_some_and(|p| {
            (tag_name(&p) == "p" || p.has_attr(crate::elements::math::FRAGMENT_SOLE_ATTR))
                && p.children().len() == 1
        });

    target.replace_with_html(clean_math_html(&latex, is_block));
    true
}

/// Merge runs of adjacent Verso (Lean docs) code blocks into one block each.
///
/// Mirrors `mergeAdjacentVersoCodeBlocks`, in place. Verso emits each command and its output as
/// its own `<pre>`; contiguous same-language blocks read as one listing.
pub fn merge_adjacent_verso_code_blocks(root: &NodeRef<'_>) {
    // Only the parents of verso blocks are visited, not the whole tree. A `HashSet` of ids
    // dedupes while the `Vec` keeps document order -- JS `Set` iterates in insertion order, and
    // the merge is order-sensitive once two containers nest.
    let mut seen = HashSet::new();
    let mut parents = Vec::new();
    for candidate in select(root, &VERSO_PRE) {
        if let Some(parent) = candidate.parent() {
            if seen.insert(parent.id) {
                parents.push(parent);
            }
        }
    }

    for container in parents {
        // Snapshot, as upstream's `Array.from`: nodes removed by a merge stay in the list and are
        // simply never revisited, because scanning resumes past them.
        let children = container.children();
        let mut i = 0;
        while i < children.len() {
            i = merge_run_at(&children, i);
        }
    }
}

/// Merge the run of Verso Lean blocks starting at `children[i]`, if there is one.
///
/// Returns the index to resume scanning from: `i + 1` when no run starts here, otherwise the
/// index of the node that ended the run. Upstream gets the latter by assigning `i = j - 1` and
/// letting the `for` loop's `i++` land on `j`, so the node that *broke* the run is re-examined as
/// the start of the next one -- two `lean` blocks followed by two `lean4` blocks merge into two
/// blocks, not one plus two singletons.
fn merge_run_at<'a>(children: &[NodeRef<'a>], i: usize) -> usize {
    let start_node = children[i];
    if !start_node.is_element() || tag_name(&start_node) != "pre" {
        return i + 1;
    }
    if !attr_eq(&start_node, "data-verso-code", "true") {
        return i + 1;
    }
    let Some(start_code) = single_code_child(&start_node) else {
        return i + 1;
    };
    let language = code_language(&start_code);
    if language != "lean" && language != "lean4" {
        return i + 1;
    }

    let mut run = vec![start_code];
    let mut merged_away = Vec::new();
    let mut between_whitespace = Vec::new();
    let mut j = i + 1;

    while j < children.len() {
        let node = children[j];
        if node.is_text() && node.text().trim().is_empty() {
            between_whitespace.push(node);
            j += 1;
            continue;
        }
        if !node.is_element() || tag_name(&node) != "pre" {
            break;
        }
        if !attr_eq(&node, "data-verso-code", "true") {
            break;
        }
        let Some(code) = single_code_child(&node) else {
            break;
        };
        if code_language(&code) != language {
            break;
        }
        run.push(code);
        merged_away.push(node);
        j += 1;
    }

    if run.len() <= 1 {
        // The whitespace gathered above is deliberately left alone: upstream `continue`s past
        // the removals too, so a lone verso block keeps the blank text nodes around it.
        return i + 1;
    }

    let blocks: Vec<String> = run
        .iter()
        .map(|code| TRAILING_NEWLINE.replace(&code.text(), "").into_owned())
        .collect();
    let joined = blocks.join("\n");
    let collapsed = BLANK_LINE_RUN.replace_all(&joined, "\n\n");
    // `replace(/^\n+|\n+$/g, '')` trims newlines only, not other whitespace.
    run[0].set_text(collapsed.trim_matches('\n'));

    for pre in merged_away {
        pre.remove_from_parent();
    }
    for node in between_whitespace {
        node.remove_from_parent();
    }

    j
}

/// The `<pre>`'s single `<code>` child, or `None` when it holds anything else.
///
/// `getCodeNode`. Note `pre.children` in the DOM is element children only -- `dom_query`'s
/// `children()` includes text nodes, so this uses `element_children()`; with `children()` any
/// indented `<pre>` would return `None` and no block would ever merge.
fn single_code_child<'a>(pre: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    let mut code = None;
    for child in pre.element_children() {
        if tag_name(&child) != "code" {
            return None;
        }
        if code.is_some() {
            return None;
        }
        code = Some(child);
    }
    code
}

/// The code block's language from `data-lang` or a `language-*` class, lowercased; else empty.
fn code_language(code: &NodeRef<'_>) -> String {
    let data_lang = code
        .attr("data-lang")
        .map(|l| l.to_lowercase())
        .unwrap_or_default();
    if !data_lang.is_empty() {
        return data_lang;
    }
    LANGUAGE_CLASS
        .captures(&class_name(code))
        .map(|c| c[1].to_lowercase())
        .unwrap_or_default()
}

/// True when `el` belongs to `ancestor` with no intervening `<table>`.
///
/// `isDirectTableChild` from `utils/dom.ts`, inlined: it is three lines and belongs to a file
/// this slice does not own. Keeps a data table nested inside a layout table from being counted
/// as the outer table's own cells.
fn is_direct_table_child(el: &NodeRef<'_>, ancestor: &NodeRef<'_>) -> bool {
    let mut parent = el.parent();
    while let Some(p) = parent {
        // The ancestor check comes first, as in upstream's loop condition, so an `ancestor` that
        // is itself a TABLE is reached rather than rejected.
        if p.id == ancestor.id {
            return true;
        }
        if tag_name(&p) == "table" {
            return false;
        }
        parent = p.parent();
    }
    false
}

/// `createCleanMathEl(null, latex, isBlock, doc)` as markup.
///
/// Only the `mathData === null` branch is needed here: both call sites in this pass have LaTeX
/// and no MathML, so the LaTeX becomes the element's text content.
fn clean_math_html(latex: &str, is_block: bool) -> String {
    format!(
        concat!(
            r#"<math xmlns="http://www.w3.org/1998/Math/MathML" display="{}" "#,
            r#"data-latex="{}">{}</math>"#
        ),
        if is_block { "block" } else { "inline" },
        escape_attr(latex),
        escape_text(latex)
    )
}

/// Escape `text` for use as element content in a parsed fragment.
fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Escape `value` for use inside a double-quoted attribute in a parsed fragment.
fn escape_attr(value: &str) -> String {
    escape_text(value).replace('"', "&quot;")
}

/// True when `node` carries `name` with exactly `value`.
fn attr_eq(node: &NodeRef<'_>, name: &str, value: &str) -> bool {
    node.attr(name).is_some_and(|v| &*v == value)
}

/// `element.querySelectorAll(selector)`: descendants of `root` only, as a snapshot.
fn select<'a>(root: &NodeRef<'a>, matcher: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*root)
        .select_matcher(matcher)
        .nodes()
        .to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Wrap `inner` in the content root the pass is handed.
    fn wrap(inner: &str) -> String {
        format!("<body><div id=\"root\">{inner}</div></body>")
    }

    #[test]
    fn latex_alt_text_becomes_math_and_a_lone_image_in_a_paragraph_is_block() {
        let doc = Document::from(wrap(r#"<p><img src="r.png" alt="\frac{1}{2}"></p>"#));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        assert_eq!(standardize_elements(&root, &Externals::default()), 1);
        let html = doc.html();
        assert!(html.contains(r#"display="block""#), "{html}");
        assert!(html.contains(r#"data-latex="\frac{1}{2}""#), "{html}");
        assert!(!html.contains("<img"), "{html}");
    }

    #[test]
    fn whitespace_around_the_image_keeps_it_inline() {
        // The case a naive port gets wrong: `childNodes.length === 1` counts the text nodes, so
        // an indented `<p>` has three children and the maths stays inline.
        let doc = Document::from(wrap(
            "<p>\n  <img src=\"r.png\" alt=\"\\frac{1}{2}\">\n</p>",
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(html.contains(r#"display="inline""#), "{html}");
    }

    #[test]
    fn a_begin_environment_is_block_wherever_it_sits() {
        let doc = Document::from(wrap(
            r#"<div><img src="r.png" alt="\begin{align}x\end{align}">"#,
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        assert!(doc.html().contains(r#"display="block""#));
    }

    #[test]
    fn images_without_latex_are_left_alone() {
        let doc = Document::from(wrap(r#"<p><img src="photo.jpg" alt="a cat"></p>"#));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        assert_eq!(standardize_elements(&root, &Externals::default()), 0);
        assert!(doc.html().contains("<img"));
    }

    #[test]
    fn the_url_hook_wins_over_alt_text() {
        fn extract(src: &str) -> Option<String> {
            src.contains("render").then(|| r"\sum_{i}".to_string())
        }
        let ext = Externals {
            extract_latex_from_image_src: Some(extract),
            ..Externals::default()
        };
        let doc = Document::from(wrap(r#"<p><img src="/render?x=1" alt="\frac{1}{2}"></p>"#));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &ext);
        assert!(
            doc.html().contains(r#"data-latex="\sum_{i}""#),
            "{}",
            doc.html()
        );
    }

    #[test]
    fn an_outer_highlight_code_around_a_pre_is_dropped() {
        let doc = Document::from(wrap(
            r#"<code class="hl"><pre><code>x = 1</code></pre></code>"#,
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(html.contains("<pre><code>x = 1</code></pre>"), "{html}");
        assert!(!html.contains("class=\"hl\""), "{html}");
    }

    #[test]
    fn equation_tables_become_math_with_the_table_class_deciding_block() {
        // `display="inline"` on the element loses to `.ltx_equation` on the table.
        let doc = Document::from(wrap(
            r#"<table class="ltx_equation"><tr><td>
               <math alttext="a^2+b^2" display="inline"><mi>a</mi></math></td></tr></table>"#,
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(!html.contains("<table"), "{html}");
        assert!(html.contains(r#"data-latex="a^2+b^2""#), "{html}");
        assert!(html.contains(r#"display="block""#), "{html}");
    }

    #[test]
    fn equation_tables_fall_back_to_the_tex_annotation() {
        let doc = Document::from(wrap(
            r#"<table class="ltx_eqn_table"><tr><td><math><semantics>
               <annotation encoding="application/x-tex">  x+y  </annotation>
               </semantics></math></td></tr></table>"#,
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(html.contains(r#"data-latex="x+y""#), "{html}");
        assert!(html.contains(r#"display="inline""#), "{html}");
    }

    #[test]
    fn hidden_note_outers_go_and_ref_links_flatten_to_their_number() {
        let doc = Document::from(wrap(concat!(
            r#"<span class="ltx_note_outer">footnotemark:</span>"#,
            r##"<a class="ltx_ref" href="#S1"><span class="ltx_text ltx_ref_tag">1</span></a>"##,
            r##"<a class="ltx_ref" href="#S2">plain</a>"##
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(!html.contains("footnotemark"), "{html}");
        assert!(
            !html.contains("#S1"),
            "the tagged link must be flattened: {html}"
        );
        assert!(
            html.contains("#S2"),
            "a ref link with no tag span stays: {html}"
        );
        assert!(html.contains(">1<"), "{html}");
    }

    #[test]
    fn empty_tables_go_but_not_ones_holding_media() {
        let doc = Document::from(wrap(concat!(
            r#"<table id="blank"><tr><td> </td><td></td></tr></table>"#,
            r#"<table id="media"><tr><td> </td><td><img src="a.png"></td></tr></table>"#
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(!html.contains("id=\"blank\""), "{html}");
        assert!(
            html.contains("id=\"media\""),
            "a cell with an image is not empty: {html}"
        );
    }

    #[test]
    fn single_column_layout_tables_are_unwrapped() {
        let doc = Document::from(wrap(
            "<table><tr><td><p>one</p></td></tr><tr><td><p>two</p></td></tr></table>",
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(!html.contains("<table"), "{html}");
        assert!(
            html.contains("<p>one</p><p>two</p>"),
            "order must survive: {html}"
        );
    }

    #[test]
    fn a_header_cell_marks_a_data_table_and_saves_it() {
        let doc = Document::from(wrap(
            "<table><tr><th>h</th></tr><tr><td>d</td></tr></table>",
        ));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        assert!(doc.html().contains("<table"));
    }

    #[test]
    fn a_nested_data_table_does_not_block_the_outer_layout_table() {
        // The naive version counts every descendant `td` as the outer table's own, sees the inner
        // row's two cells and keeps the layout table. `isDirectTableChild` stops at the inner
        // `<table>`, so the outer one unwraps and only the data table survives.
        let doc = Document::from(wrap(concat!(
            r#"<table id="outer"><tr><td><table id="inner"><tr>"#,
            r#"<td>a</td><td>b</td></tr></table></td></tr></table>"#
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert!(!html.contains("id=\"outer\""), "{html}");
        assert!(html.contains("id=\"inner\""), "{html}");
    }

    #[test]
    fn videos_gain_controls_and_lite_youtube_becomes_an_iframe() {
        let doc = Document::from(wrap(concat!(
            r#"<video src="v.mp4"></video>"#,
            r#"<lite-youtube videoid="dQw4w9WgXcQ" videotitle="A &amp; B"></lite-youtube>"#,
            r#"<lite-youtube></lite-youtube>"#
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        assert_eq!(standardize_elements(&root, &Externals::default()), 1);
        let html = doc.html();
        assert!(html.contains("controls"), "{html}");
        assert!(
            html.contains(r#"src="https://www.youtube.com/embed/dQw4w9WgXcQ""#),
            "{html}"
        );
        assert!(html.contains(r#"title="A &amp; B""#), "{html}");
        assert!(
            html.contains("<lite-youtube></lite-youtube>"),
            "no videoid, no iframe: {html}"
        );
    }

    #[test]
    fn adjacent_verso_lean_blocks_merge_and_the_whitespace_between_them_goes() {
        let doc = Document::from(wrap(concat!(
            "<pre data-verso-code=\"true\"><code data-lang=\"lean\">#eval 1\n</code></pre>\n  ",
            "<pre data-verso-code=\"true\"><code data-lang=\"lean\">#eval 2\n</code></pre>"
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert_eq!(html.matches("<pre").count(), 1, "{html}");
        assert!(html.contains("#eval 1\n#eval 2"), "{html}");
    }

    #[test]
    fn a_merged_run_collapses_blank_runs_and_trims_newlines() {
        let doc = Document::from(wrap(concat!(
            "<pre data-verso-code=\"true\"><code class=\"language-Lean4\">\na\n\n\n</code></pre>",
            "<pre data-verso-code=\"true\"><code class=\"language-lean4\">b\n</code></pre>"
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        // "\na\n\n" + "\n" + "b" -> "\na\n\n\nb" -> collapse -> "\na\n\nb" -> trim -> "a\n\nb".
        assert!(html.contains("a\n\nb"), "{html}");
        assert!(!html.contains("\na\n\n\nb"), "{html}");
    }

    #[test]
    fn the_block_that_breaks_a_run_starts_the_next_one() {
        // Upstream resumes at `j`, not past it. Two lean blocks then two lean4 blocks must end up
        // as two `<pre>`s; resuming at `j + 1` would leave the first lean4 block stranded.
        let verso = |lang: &str, body: &str| {
            format!("<pre data-verso-code=\"true\"><code data-lang=\"{lang}\">{body}</code></pre>")
        };
        let doc = Document::from(wrap(&format!(
            "{}{}{}{}",
            verso("lean", "a"),
            verso("lean", "b"),
            verso("lean4", "c"),
            verso("lean4", "d")
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        let html = doc.html();
        assert_eq!(html.matches("<pre").count(), 2, "{html}");
        assert!(html.contains("a\nb"), "{html}");
        assert!(html.contains("c\nd"), "{html}");
    }

    #[test]
    fn a_pre_holding_more_than_one_code_child_is_not_merged() {
        let doc = Document::from(wrap(concat!(
            "<pre data-verso-code=\"true\"><code data-lang=\"lean\">a</code>",
            "<code data-lang=\"lean\">b</code></pre>",
            "<pre data-verso-code=\"true\"><code data-lang=\"lean\">c</code></pre>"
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        assert_eq!(doc.html().matches("<pre").count(), 2);
    }

    #[test]
    fn non_lean_verso_blocks_are_left_alone() {
        let doc = Document::from(wrap(concat!(
            "<pre data-verso-code=\"true\"><code data-lang=\"rust\">a</code></pre>",
            "<pre data-verso-code=\"true\"><code data-lang=\"rust\">b</code></pre>"
        )));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        standardize_elements(&root, &Externals::default());
        assert_eq!(doc.html().matches("<pre").count(), 2);
    }

    #[test]
    fn the_rules_hook_is_run_between_the_image_and_code_passes() {
        // Stand-in for codeBlockRules, emitting the `<code><pre><code>` shape highlighters leave
        // behind. The step after the rules sweep exists to clean that up, so the two running in
        // the wrong order would leave the outer <code> in the output.
        fn rules(root: &NodeRef<'_>) -> usize {
            let hits = select(root, &matcher("div.highlight"));
            for hit in &hits {
                hit.replace_with_html("<code><pre><code>x = 1</code></pre></code>");
            }
            hits.len()
        }
        let ext = Externals {
            apply_standardization_rules: Some(rules),
            ..Externals::default()
        };
        let doc = Document::from(wrap(r#"<div class="highlight">x = 1</div>"#));
        let sel = doc.select("#root");
        let root = sel.nodes()[0];
        assert_eq!(standardize_elements(&root, &ext), 1);
        let html = doc.html();
        assert!(!html.contains("highlight"), "{html}");
        assert!(html.contains("<pre><code>x = 1</code></pre>"), "{html}");
        assert!(
            !html.contains("<code><pre>"),
            "the outer <code> must be gone: {html}"
        );
    }

    /// Under `formula_image` a formula image that is all a `<picture>` holds but its sources goes with the picture,
    /// which the picture rule would otherwise rebuild from its dark-mode source (Doxygen); without it the image alone
    /// is replaced, as upstream replaces it. The picture alone in its paragraph makes the formula a block, as the image
    /// would.
    #[test]
    fn a_formula_image_takes_its_picture_with_it_when_asked() {
        let picture = concat!(
            r#"<p>an input <picture><source srcset="form_0_dark.png" media="(prefers-color-scheme: dark)">"#,
            r#"<img class="formulaInl" alt="$\alpha$" src="form_0.png"></picture>-complex</p>"#,
            r#"<p><picture><source srcset="form_1_dark.png"><img class="formulaInl" alt="$x$" src="form_1.png"></picture></p>"#,
        );
        let ext = Externals {
            extract_latex_from_image_src: Some(crate::elements::math::extract_latex_from_image_src),
            formula_image: Some(crate::elements::math::formula_image),
            ..Externals::default()
        };
        let doc = Document::from(wrap(picture));
        let root = doc.select("#root").nodes()[0];
        assert_eq!(standardize_elements(&root, &ext), 2);
        let html = doc.select("#root").inner_html().to_string();
        assert!(
            !html.contains("<picture") && !html.contains("<source"),
            "{html}"
        );
        assert!(
            html.contains(r#"display="inline" data-latex="\alpha""#),
            "{html}"
        );
        assert!(html.contains(r#"<p><math xmlns="http://www.w3.org/1998/Math/MathML" display="block" data-latex="x">"#), "{html}");

        let upstream = Externals {
            formula_image: None,
            ..ext
        };
        let doc = Document::from(wrap(picture));
        let root = doc.select("#root").nodes()[0];
        standardize_elements(&root, &upstream);
        let html = doc.select("#root").inner_html().to_string();
        assert_eq!(html.matches("<picture").count(), 2, "{html}");
    }
}
