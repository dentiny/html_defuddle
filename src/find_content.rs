//! Port of `src/defuddle.ts` -- `findTableBasedContent` and `findContentByScoring`
//! (lines 1286-1337).
//!
//! The two fallbacks `find_main_content` reaches for when the entry-point selectors come up
//! empty-handed. [`find_content_by_scoring`] runs when no entry-point selector matched at all
//! (upstream line 1226); [`find_table_based_content`] runs when the *only* match was `<body>`
//! (line 1242) -- a page with no semantic content container, which may be a 1990s table layout
//! whose real article lives in a `<td>`.
//!
//! **`getComputedStyle` is inert here, as it is upstream off-browser.** One disjunct of the
//! layout test consults the table's computed width. Upstream's `getComputedStyle` helper returns
//! `null` whenever the document has no window -- which is how defuddle runs under JSDOM and
//! linkedom -- and there is no CSS engine behind `dom_query` either, so that disjunct is
//! unconditionally false and is not reproduced. Same reasoning as `removals/hidden.rs`: the
//! non-browser branch *is* the reference semantics, so this port is complete rather than
//! degraded. The `width` *attribute* is still honoured, and that is what old table layouts use.

use dom_query::{Document, Matcher, NodeRef, Selection};
use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

use crate::constants::BLOCK_ELEMENTS;
use crate::dom::{class_name, compile, count_words, tag_name};
use crate::removals::scoring::{find_best_element, ScoreIndex, DEFAULT_MIN_SCORE};

/// `BLOCK_ELEMENTS_SELECTOR` -- upstream's `BLOCK_ELEMENTS.join(',')`, compiled once per process.
static BLOCK_ELEMENTS_MATCHER: LazyLock<Option<Matcher>> =
    LazyLock::new(|| compile(&BLOCK_ELEMENTS.join(",")));

/// Compiled once: the row scan below runs inside a loop over every table in the document.
static TR: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("tr"));

/// Above this many pixels a table is laying out a page, not tabulating data.
const LAYOUT_TABLE_WIDTH: f64 = 400.0;

/// `parseInt(s)` with the radix left to the spec. `None` is JavaScript's `NaN`.
///
/// Needed because `str::parse` is far stricter than `parseInt`: `width="500px"` is 500 to
/// JavaScript and a parse error to Rust, and that attribute spelling is common in exactly the
/// hand-written markup this function exists to recognise.
///
/// Three spec behaviours matter and are reproduced:
///
/// * a `0x` prefix selects radix 16 (`width="0x200"` is 512, and so counts as a layout table);
/// * digits stop at the first character that is not one, the prefix parsed and the rest dropped;
/// * leading whitespace is *JavaScript's* whitespace set, which is not Rust's -- see
///   [`is_js_whitespace`].
fn js_parse_int(s: &str) -> Option<f64> {
    let rest = s.trim_start_matches(is_js_whitespace);
    let (negative, rest) = match rest.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, rest.strip_prefix('+').unwrap_or(rest)),
    };
    let (radix, digits) = match rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        Some(r) => (16u32, r),
        None => (10u32, rest),
    };

    let mut value = 0f64;
    let mut any = false;
    for ch in digits.chars() {
        match ch.to_digit(radix) {
            Some(d) => {
                // Accumulated in f64 because that is the type `parseInt` yields; beyond 2^53 both
                // languages lose the same low bits, and every use here is a comparison anyway.
                value = value * f64::from(radix) + f64::from(d);
                any = true;
            }
            None => break,
        }
    }

    if !any {
        return None;
    }
    Some(if negative { -value } else { value })
}

/// ECMA-262 `StrWhiteSpace`, which is *not* Rust's `char::is_whitespace`.
///
/// The difference that bites: U+0085 NEL has the Unicode `White_Space` property, so Rust trims
/// it, but it is a control character rather than a space separator, so JavaScript does not --
/// `parseInt("\u{85}500")` is `NaN`. U+FEFF goes the other way: JavaScript trims it, Rust does
/// not. Using the wrong set here silently turns a junk width attribute into a layout table.
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'      // TAB
            | '\u{a}'    // LF
            | '\u{b}'    // VT
            | '\u{c}'    // FF
            | '\u{d}'    // CR
            | '\u{20}'   // SP
            | '\u{a0}'   // NBSP
            | '\u{feff}' // ZWNBSP
            | '\u{2028}' // LS
            | '\u{2029}' // PS
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

/// True when a row of `table` has 2+ direct `<td>` children and at least one carries a width.
///
/// Two details that a looser reading would get wrong, both load-bearing:
///
/// * upstream filters `row.children` -- *direct* children -- to `TD`, so `<th>`s with widths do
///   not make a multi-column row, and neither do cells of a nested table;
/// * `getElementsByTagName('tr')` on the other hand *is* a descendant query, so a nested table's
///   row can still declare its ancestor a layout table. Surprising, kept.
///
/// `cells.some(c => c.getAttribute('width'))` is a truthiness test, so `width=""` -- an empty
/// string, which is falsy -- does not count. `is_some_and(non-empty)` rather than `is_some`.
fn has_multi_column_row(table: &NodeRef<'_>) -> bool {
    let Some(tr) = TR.as_ref() else {
        return false;
    };
    Selection::from(*table)
        .select_matcher(tr)
        .nodes()
        .iter()
        .any(|row| {
            let cells: Vec<NodeRef<'_>> = row
                .element_children()
                .into_iter()
                .filter(|c| tag_name(c) == "td")
                .collect();
            cells.len() >= 2
                && cells
                    .iter()
                    .any(|c| c.attr("width").is_some_and(|w| !w.is_empty()))
        })
}

/// True when any table in the document looks like a page-layout table rather than a data table.
fn has_table_layout(doc: &Document) -> bool {
    doc.select("table").nodes().iter().any(|table| {
        // `getAttribute('width') || '0'`: a *missing* attribute becomes "0", and so does an
        // empty one, since JavaScript's `||` treats "" as falsy. Both then parse to 0 rather
        // than NaN -- indistinguishable at this comparison, but reproduced so the helper stays
        // honest about what it models.
        let raw = table
            .attr("width")
            .map(|w| w.to_string())
            .filter(|w| !w.is_empty())
            .unwrap_or_else(|| "0".to_string());
        let wide = js_parse_int(&raw).is_some_and(|w| w > LAYOUT_TABLE_WIDTH);

        // The computed-width disjunct sits here upstream; see the module doc for why it is not
        // reproduced.

        let table_class = class_name(table).to_lowercase();

        wide
            // `=== 'center'` is exact and case-sensitive upstream: `align="CENTER"` misses.
            || table.attr("align").as_deref() == Some("center")
            || table_class.contains("content")
            || table_class.contains("article")
            || has_multi_column_row(table)
    })
}

/// Find the main content of an old-style table layout, or `None` if this is not one.
///
/// Returns the highest-scoring `<td>` in the document, provided (a) some table in the document
/// looks like a layout table, (b) that cell scores above 50, and (c) the cell holds at least half
/// the document's words. Condition (c) is the guard against modern pages that merely *contain* a
/// table -- a spec box, a table of contents, a comparison grid -- where the best cell is real
/// text but is nowhere near the article.
///
/// Arguments:
///   doc: The document to search.
///
/// Returns:
///   The winning cell, or `None` when the page is not table-laid-out, when no cell scores well
///   enough, or when the cell is peripheral to the page's text.
pub fn find_table_based_content<'a>(doc: &'a Document) -> Option<NodeRef<'a>> {
    if !has_table_layout(doc) {
        return None; // Don't try table-based extraction for modern layouts.
    }

    // Every `<td>` in the document, not only those in tables that passed the layout test.
    // `findBestElement`'s `minScore` is left at its default, as upstream leaves it here.
    let cells = doc.select("td");
    let best_cell = find_best_element(cells.nodes(), DEFAULT_MIN_SCORE)?;

    // If there's more text outside the best cell than inside it, tables are peripheral (TOC,
    // intro boxes, data tables) -- not the main content container. Fall back to body.
    let best_cell_words = count_words(&best_cell.text());
    // `doc.body || doc.documentElement`. `documentElement` is `<html>`; the final `root()` is
    // unreachable through html5ever, which always synthesises both, and exists so the expression
    // is total.
    let body = doc
        .body()
        .or_else(|| doc.select("html").nodes().first().copied())
        .unwrap_or_else(|| doc.root());
    let body_words = count_words(&body.text());
    if best_cell_words * 2 < body_words {
        return None;
    }

    Some(best_cell)
}

/// Find the main content by scoring every block-level element, ignoring semantics.
///
/// The last resort, for pages with no `<article>`, no `<main>`, no content-ish class or id: score
/// every `div`/`section`/`article`/`main`/`aside`/`header`/`footer`/`nav`/`content` and take the
/// best. Unlike [`find_table_based_content`] there is no minimum score -- any positive score wins,
/// so on a page with any text at all this returns *something*.
///
/// Arguments:
///   doc: The document to search.
///
/// Returns:
///   The highest-scoring block element, or `None` when none scored above zero.
pub fn find_content_by_scoring<'a>(doc: &'a Document) -> Option<NodeRef<'a>> {
    let matcher = BLOCK_ELEMENTS_MATCHER.as_ref()?;

    let mut candidates: Vec<(f64, NodeRef<'a>)> = Vec::new();
    let index = ScoreIndex::new(&doc.root());
    for element in doc.select_matcher(matcher).nodes() {
        let score = index.score(element);
        if score > 0.0 {
            candidates.push((score, *element));
        }
    }

    // Upstream sorts descending and takes `[0]`. V8's sort is stable, so among equal scores the
    // document-order first wins -- and equal scores are the *common* case here, since a wrapper
    // `<div>` holding one `<div>` scores identically to it. `sort_by` is stable too, so this
    // keeps that; `max_by` would not, it returns the last maximum and would descend into the
    // inner wrapper instead.
    //
    // `total_cmp` rather than `partial_cmp().unwrap()`: no NaN can reach here (`score > 0.0` is
    // false for NaN in Rust exactly as it is in JavaScript), and an inconsistent comparator can
    // make `sort_by` panic.
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    candidates.first().map(|(_, element)| *element)
}

// ---------------------------------------------------------------------------------------------
// schema.org articleBody
// ---------------------------------------------------------------------------------------------

/// Every element, for the schema-text scan. Compiled once per process.
static ALL_ELEMENTS: LazyLock<Option<Matcher>> = LazyLock::new(|| compile("*"));

/// `/\n\s*\n/` with JavaScript's whitespace set -- the blank line that ends the first paragraph.
static PARAGRAPH_BREAK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        "\\n[\\t\\x0B\\x0C \\u{A0}\\u{FEFF}\\n\\r\\u{2028}\\u{2029}",
        "\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]*\\n"
    ))
    .unwrap()
});

/// How much of the schema's own word count an element must carry to stand in for it.
const SCHEMA_COVERAGE: f64 = 0.8;

/// Narrow a `<body>` content root to the element that holds the schema.org article body.
///
/// Port of the `found.tagName === 'body'` branch of `findMainContent` (`defuddle.ts:910`). A page
/// whose markup carries no semantic container scores `<body>` as its own content element, which
/// drags every sidebar and footer into the output; when the page also ships an `articleBody` in
/// its JSON-LD, that text says where the article really is. Any other root is returned unchanged.
///
/// `schema` is the page's JSON-LD as the metadata read it, before the streamed swaps: upstream
/// reads it once from its live document, and a swap removes whatever a fallback held.
pub fn narrow_to_schema_content<'a>(schema: &Value, found: NodeRef<'a>) -> NodeRef<'a> {
    if tag_name(&found) != "body" {
        return found;
    }
    let schema_text = schema_text(schema);
    if schema_text.is_empty() {
        return found;
    }
    find_element_by_schema_text(&found, &schema_text).unwrap_or(found)
}

/// `_getSchemaText` (`defuddle.ts:198`): the first `text` or `articleBody` in the JSON-LD.
///
/// Depth-limited as upstream is, and it checks `text` before `articleBody` before descending
/// into `@graph` -- per item, not per key, so an item with only a `@graph` loses to a later
/// sibling that has an `articleBody` of its own.
fn schema_text(value: &Value) -> String {
    fn walk(value: &Value, depth: usize) -> String {
        if depth > 10 {
            return String::new();
        }
        let items: &[Value] = match value {
            Value::Array(a) => a,
            other => std::slice::from_ref(other),
        };
        for item in items {
            if item.is_array() {
                let found = walk(item, depth + 1);
                if !found.is_empty() {
                    return found;
                }
                continue;
            }
            for key in ["text", "articleBody"] {
                if let Some(Value::String(s)) = item.get(key) {
                    return s.clone();
                }
            }
            if let Some(graph @ Value::Array(_)) = item.get("@graph") {
                let found = walk(graph, depth + 1);
                if !found.is_empty() {
                    return found;
                }
            }
        }
        String::new()
    }
    walk(value, 0)
}

/// `_findElementBySchemaText` (`defuddle.ts:588`): the smallest descendant whose text opens with
/// the schema body and covers most of it.
///
/// "Smallest" is a strict improvement on the incumbent, so among nested elements with identical
/// text -- a `div` wrapping a `span` wrapping the prose -- the outermost wins.
fn find_element_by_schema_text<'a>(root: &NodeRef<'a>, schema_text: &str) -> Option<NodeRef<'a>> {
    let first_para = PARAGRAPH_BREAK
        .split(schema_text)
        .next()
        .map(js_trim)
        .unwrap_or_default();
    let search_phrase = js_trim(js_substring(first_para, 100));
    if search_phrase.is_empty() {
        return None;
    }

    let matcher = ALL_ELEMENTS.as_ref()?;
    let schema_words = count_words(schema_text) as f64;
    let mut best: Option<NodeRef<'a>> = None;
    let mut best_words = usize::MAX;

    for node in Selection::from(*root).select_matcher(matcher).nodes() {
        if node.id == root.id {
            continue;
        }
        let text = node.text();
        if !text.contains(search_phrase) {
            continue;
        }
        let words = count_words(&text);
        if words as f64 >= schema_words * SCHEMA_COVERAGE && words < best_words {
            best_words = words;
            best = Some(*node);
        }
    }

    best
}

/// `String.prototype.substring(0, len)`, which counts UTF-16 code units rather than bytes.
///
/// A split surrogate pair is not representable in a `&str`, so a character straddling the limit
/// is dropped rather than halved; upstream would keep its lone high surrogate, which cannot then
/// match any text on the page either way.
fn js_substring(s: &str, len: usize) -> &str {
    let mut units = 0usize;
    for (offset, ch) in s.char_indices() {
        units += ch.len_utf16();
        if units > len {
            return &s[..offset];
        }
    }
    s
}

/// `String.prototype.trim()`, which is not `str::trim()` -- see [`is_js_whitespace`].
fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_whitespace)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ~60 words of prose: enough for one `<td>` to clear the score-50 gate on word count alone.
    const PROSE: &str = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod \
        tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis \
        nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute \
        irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla \
        pariatur excepteur sint occaecat.";

    #[test]
    fn a_modern_layout_is_not_table_based() {
        let doc = Document::from(
            "<body><div><p>An article with no tables at all, just ordinary markup.</p>\
             </div></body>",
        );
        assert!(!has_table_layout(&doc));
        assert!(find_table_based_content(&doc).is_none());
    }

    #[test]
    fn a_plain_data_table_is_not_a_layout_table() {
        let doc = Document::from(
            "<body><table><tr><th>Year</th><th>Total</th></tr>\
             <tr><td>1999</td><td>12</td></tr></table></body>",
        );
        assert!(!has_table_layout(&doc));
    }

    #[test]
    fn width_attributes_are_parsed_the_way_javascript_parses_them() {
        // The naive-port trap: `"500px".parse::<i64>()` fails, `parseInt("500px")` is 500. A
        // width in pixels-with-unit is exactly the spelling old markup uses.
        let doc =
            Document::from(r#"<body><table width="500px"><tr><td>x</td></tr></table></body>"#);
        assert!(has_table_layout(&doc));

        // Radix 16 on an `0x` prefix is real `parseInt` behaviour: 0x200 == 512 > 400.
        let hex =
            Document::from(r#"<body><table width="0x200"><tr><td>x</td></tr></table></body>"#);
        assert!(has_table_layout(&hex));

        for narrow in [r#"width="400""#, r#"width="px500""#, r#"width="""#, ""] {
            let doc = Document::from(format!(
                "<body><table {narrow}><tr><td>x</td></tr></table></body>"
            ));
            assert!(!has_table_layout(&doc), "should not be a layout: {narrow}");
        }
    }

    #[test]
    fn a_width_behind_a_next_line_character_stays_nan() {
        // U+0085 NEL: Rust's `trim_start` eats it, JavaScript's `parseInt` does not, so this is
        // NaN upstream and must not read as a 500px layout table here.
        assert_eq!(js_parse_int("\u{85}500"), None);
        assert_eq!(js_parse_int("\u{a0}500"), Some(500.0)); // NBSP is whitespace to both
        let doc =
            Document::from("<body><table width=\"\u{85}500\"><tr><td>x</td></tr></table></body>");
        assert!(!has_table_layout(&doc));
    }

    #[test]
    fn align_center_and_content_classes_mark_a_layout_table() {
        let centered =
            Document::from(r#"<body><table align="center"><tr><td>x</td></tr></table></body>"#);
        assert!(has_table_layout(&centered));

        // Class matching is on the lowercased class attribute, so casing does not matter...
        let classed = Document::from(
            r#"<body><table class="ArticleWrap"><tr><td>x</td></tr></table></body>"#,
        );
        assert!(has_table_layout(&classed));

        // ...but the align comparison is a case-sensitive `===` upstream, so this one misses.
        let shouty =
            Document::from(r#"<body><table align="CENTER"><tr><td>x</td></tr></table></body>"#);
        assert!(!has_table_layout(&shouty));
    }

    #[test]
    fn multi_column_rows_need_two_real_td_children_with_a_non_empty_width() {
        let two_cells = Document::from(
            r#"<body><table><tr><td>nav</td><td width="600">body</td></tr></table></body>"#,
        );
        assert!(has_table_layout(&two_cells));

        // `<th>` is filtered out by upstream's `c.tagName === 'TD'`, so widths on header cells
        // never make a multi-column row.
        let headers = Document::from(
            r#"<body><table><tr><th width="100">a</th><th width="200">b</th></tr></table></body>"#,
        );
        assert!(!has_table_layout(&headers));

        // `width=""` is falsy in JavaScript, so it does not count as an explicit width.
        let empty = Document::from(
            r#"<body><table><tr><td width="">a</td><td width="">b</td></tr></table></body>"#,
        );
        assert!(!has_table_layout(&empty));

        // One cell, however wide, is not a multi-column layout.
        let single =
            Document::from(r#"<body><table><tr><td width="600">only</td></tr></table></body>"#);
        assert!(!has_table_layout(&single));
    }

    #[test]
    fn picks_the_prose_cell_of_a_layout_table() {
        let doc = Document::from(format!(
            r#"<body><table width="600"><tr><td id="nav">Home About</td>
               <td id="main"><p>{PROSE}</p></td></tr></table></body>"#
        ));
        let best = find_table_based_content(&doc).expect("a layout table with a prose cell");
        assert_eq!(best.attr("id").as_deref(), Some("main"));
    }

    #[test]
    fn a_peripheral_table_falls_back_to_body() {
        // The shape of `table-layout--peripheral-tables`: an article in plain divs, with a
        // contents table and a centred figure table beside it. `align="center"` makes this a
        // layout table and the figure caption scores above 50 (65.00 upstream), so only the
        // word-ratio rule rejects it. Upstream returns null and the caller keeps <body>.
        let doc = Document::from(format!(
            r##"<body><h3>Dr. A. Researcher, March 2015</h3><div><p>{PROSE}</p><p>{PROSE}</p>
                <p>{PROSE}</p></div>
                <table id="toc" class="toc"><tr><td><a href="#a">One</a></td></tr></table>
                <table align="center"><tr><td id="figure"><p>{PROSE}</p></td></tr></table>
                </body>"##
        ));
        assert!(has_table_layout(&doc));
        assert!(count_words(&doc.select("#figure").text()) > 50);
        assert!(find_table_based_content(&doc).is_none());
    }

    #[test]
    fn the_blogger_two_column_shape_finds_the_inner_post_cell() {
        // `table-layout--blogger-two-column`: the outer table carries no width, no align and no
        // class -- the *row* is what gives it away, two cells with widths on them. The post
        // lives in a table nested inside the wide cell.
        //
        // `width="*"` is the detail a naive port drops: `parseInt("*")` is NaN, but the
        // multi-column test is `cells.some(c => c.getAttribute('width'))`, a truthiness check on
        // the string, so the cell counts as carrying an explicit width.
        let markup = format!(
            r#"<body><table><tr>
                 <td id="wide" width="*" valign="top">
                   <table><tr><td id="essay"><h1>Thoughts on various topics</h1>
                     <p>{PROSE}</p></td></tr></table>
                 </td>
                 <td id="sidebar" width="150" valign="top">
                   <table><tr><td><a href="/a">Archive</a> <a href="/b">About</a></td></tr></table>
                 </td>
               </tr></table></body>"#
        );
        let doc = Document::from(markup.clone());
        assert!(has_table_layout(&doc));
        let best = find_table_based_content(&doc).expect("the nested post cell");
        assert_eq!(best.attr("id").as_deref(), Some("essay"));

        // Strip both widths and the same markup is no longer a layout table at all: one row of
        // plain cells is how a data table looks too.
        let no_widths = markup
            .replace(r#"width="*""#, "")
            .replace(r#"width="150""#, "");
        let doc = Document::from(no_widths);
        assert!(!has_table_layout(&doc));
        assert!(find_table_based_content(&doc).is_none());
    }

    #[test]
    fn the_paulgraham_shape_finds_the_nested_essay_cell() {
        // `table-layout--paulgraham.com-makersschedule`: a nav cell, a spacer cell and a column
        // cell, with the essay in a `width="435"` table nested inside the column. The nested
        // cell must win over the column cell that contains it -- both hold the same words, but
        // the outer one is diluted by the navigation links.
        let doc = Document::from(format!(
            r#"<body><table border="0" cellspacing="0"><tr valign="top">
                 <td id="nav"><a href="index.html">Index</a><a href="articles.html">Articles</a></td>
                 <td id="spacer"><img src="trans.gif" height="1" width="26"></td>
                 <td id="column">
                   <table width="435"><tr valign="top"><td id="essay" width="435">
                     <font size="2">July 2009<br><br>{PROSE}</font>
                   </td></tr></table>
                 </td>
               </tr></table></body>"#
        ));
        assert!(has_table_layout(&doc));
        let best = find_table_based_content(&doc).expect("the nested essay cell");
        assert_eq!(best.attr("id").as_deref(), Some("essay"));
    }

    #[test]
    fn the_single_column_shape_is_not_a_layout_table() {
        // `table-layout--single-column`: one table, one row, one cell with a percentage width.
        // No width *on the table*, no align, no content-ish class, and a single-cell row cannot
        // be multi-column -- so upstream never reaches the cell scoring and returns null.
        let doc = Document::from(
            r#"<body><table id="layout"><tr><td width="70%" style="vertical-align: top;">
               <h1>Welcome</h1><p>Hello, welcome to my website!</p><h2>Projects</h2>
               <ul><li><a href="https://example.com/one">Project One</a> - a cool project</li>
               <li><a href="https://example.com/two">Project Two</a> - another</li></ul>
               </td></tr></table></body>"#,
        );
        assert!(!has_table_layout(&doc));
        assert!(find_table_based_content(&doc).is_none());
    }

    #[test]
    fn a_layout_table_with_only_thin_cells_scores_below_the_gate() {
        let doc = Document::from(
            r#"<body><table width="600"><tr><td>Home</td><td>About</td></tr></table></body>"#,
        );
        assert!(has_table_layout(&doc));
        assert!(find_table_based_content(&doc).is_none());
    }

    #[test]
    fn scoring_keeps_the_outer_wrapper_when_scores_tie() {
        // The naive-port trap: a wrapper `<div>` and its lone child `<div>` have identical text,
        // paragraphs and classes, so they score identically. Upstream's stable sort keeps
        // document order and returns the outer one; `max_by` (last maximum wins) would return
        // the inner one, silently changing which element the rest of the pipeline cleans.
        let doc = Document::from(
            "<body><div id=\"outer\"><div id=\"inner\"><p>Alpha beta gamma delta epsilon zeta \
             eta theta iota kappa.</p></div></div></body>",
        );
        let best = find_content_by_scoring(&doc).expect("a positively scoring block element");
        assert_eq!(best.attr("id").as_deref(), Some("outer"));
    }

    #[test]
    fn scoring_prefers_the_denser_block() {
        let doc = Document::from(format!(
            r#"<body><nav id="nav">Home About Contact</nav><div id="prose"><p>{PROSE}</p></div>
               </body>"#
        ));
        let best = find_content_by_scoring(&doc).expect("a positively scoring block element");
        assert_eq!(best.attr("id").as_deref(), Some("prose"));
    }

    #[test]
    fn scoring_finds_nothing_without_block_elements() {
        // `<p>` is not in BLOCK_ELEMENTS, and neither is `<body>`, so there is no candidate at
        // all -- not merely no good one.
        let doc = Document::from("<body><p>Some text with no block wrapper around it.</p></body>");
        assert!(find_content_by_scoring(&doc).is_none());
    }

    /// The shape of upstream's `issues--span-with-block-children-and-schema`: a page whose only
    /// content candidate is `<body>`, with the article identified solely by its JSON-LD. The
    /// headline inside `#wrap` is what makes `#article` the *smallest* qualifying element.
    const SCHEMA_PAGE: &str = r#"<html><head>
        <script type="application/ld+json">{"@context":"https://schema.org/",
          "@type":"BlogPosting",
          "articleBody":"Systems come in many forms. Some are rigid, with fixed boundaries. Others are elastic, stretching under pressure."}
        </script></head><body>
        <div id="wrap"><h1>A Longer Headline About Several Kinds Of System</h1><div id="article"><p>Systems come in many forms. Some are rigid, with fixed boundaries. Others are elastic, stretching under pressure.</p></div></div>
        <div id="sidebar"><h3>Recent Posts</h3><p>Another post entirely.</p></div>
        </body></html>"#;

    #[test]
    fn schema_text_prefers_an_article_body_over_an_earlier_graph_only_item() {
        let value: Value = serde_json::from_str(
            r#"[[{"@graph":[{"@type":"SiteNavigationElement","name":"Home"}]},
                 {"articleBody":"The body."}]]"#,
        )
        .unwrap();
        assert_eq!(schema_text(&value), "The body.");
    }

    #[test]
    fn schema_text_is_empty_when_no_item_carries_prose() {
        let value: Value = serde_json::from_str(r#"[{"@type":"Person","name":"Author"}]"#).unwrap();
        assert_eq!(schema_text(&value), "");
    }

    #[test]
    fn a_body_root_narrows_to_the_element_holding_the_schema_article_body() {
        let doc = Document::from(SCHEMA_PAGE);
        let body = doc.body().expect("a body");
        let narrowed =
            narrow_to_schema_content(&crate::metadata::extract_schema_org_data(&doc), body);
        assert_eq!(narrowed.attr("id").as_deref(), Some("article"));
    }

    #[test]
    fn a_root_that_is_not_the_body_is_returned_untouched() {
        let doc = Document::from(SCHEMA_PAGE);
        let wrap = doc.select("#wrap").nodes()[0];
        let narrowed =
            narrow_to_schema_content(&crate::metadata::extract_schema_org_data(&doc), wrap);
        assert_eq!(narrowed.attr("id").as_deref(), Some("wrap"));
    }

    #[test]
    fn a_page_with_no_schema_prose_keeps_its_body_root() {
        let doc =
            Document::from("<html><body><div id=\"a\"><p>Some words here.</p></div></body></html>");
        let body = doc.body().expect("a body");
        let narrowed =
            narrow_to_schema_content(&crate::metadata::extract_schema_org_data(&doc), body);
        assert_eq!(crate::dom::tag_name(&narrowed), "body");
    }

    #[test]
    fn parse_int_edge_cases() {
        assert_eq!(js_parse_int(""), None);
        assert_eq!(js_parse_int("abc"), None);
        assert_eq!(js_parse_int("0"), Some(0.0));
        assert_eq!(js_parse_int("  42  "), Some(42.0));
        assert_eq!(js_parse_int("-7em"), Some(-7.0));
        assert_eq!(js_parse_int("+12"), Some(12.0));
        assert_eq!(js_parse_int("100%"), Some(100.0));
        assert_eq!(js_parse_int("0X1f"), Some(31.0));
        // A lone sign, or `0x` with no digits, is NaN.
        assert_eq!(js_parse_int("-"), None);
        assert_eq!(js_parse_int("0x"), None);
    }
}
