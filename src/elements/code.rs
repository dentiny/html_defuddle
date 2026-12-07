//! Port of `src/elements/code.ts` -- CODE_LANGUAGES, codeBlockRules (lines 1-514).
//!
//! One rule, one transform: every code block a site can emit -- Prism, Shiki, Chroma, Rouge,
//! Pygments, SyntaxHighlighter, CodeMirror, Writerside, Verso -- is rewritten to plain
//! `<pre><code data-lang="...">`, with line-number gutters, copy buttons and toolbars dropped and
//! the listing's own indentation preserved.
//!
//! Three structural departures from the TypeScript, none observable:
//!
//! * **The transform returns markup, not an element.** Upstream's signature is
//!   `(el, doc) => Element` and the caller does `el.replaceWith(...)`; `dom_query` has no
//!   detached-element constructor, so the transform returns the replacement HTML and the sweep
//!   parses it in. Text and the language value are escaped on the way in ([`escape_text`],
//!   [`escape_attr`]) -- the extracted code is arbitrary text and routinely contains `<`.
//!   Because the replacement is *parsed* rather than inserted as a node, html5ever applies the
//!   tree-construction rules to it: replacing a `<tr>` or `<td>` puts the new `<pre>` before the
//!   table, where linkedom would leave it inside. That needs a code block to be a direct child
//!   of a table row, which no highlighter emits; over 800 fuzzed documents it is the only
//!   difference from upstream that is not linkedom failing to parse HTML the way HTML parses.
//! * **JavaScript's character classes are ASCII; Rust's are Unicode.** `\w`, `\d` and `\s` all
//!   mean something wider here, so each is spelled out. The same goes for `trim`: JS does *not*
//!   trim U+0085 (NEL) and *does* trim U+FEFF, the exact inverse of `str::trim` on both counts,
//!   and the difference decides whether a header reading `"\u{85}bash"` is recognised as a
//!   language. [`js_trim`] is used wherever upstream trims.
//! * **The rule table is a slice of records rather than a JS array of object literals**, keyed by
//!   a pre-compiled [`Matcher`]. `None` there is where upstream's `try { querySelectorAll }
//!   catch { return }` lands: a selector this engine cannot parse skips the whole rule.
//!
//! Note what the sweep does *not* do: nested matches (a `.highlight` wrapper and the `<pre>`
//! inside it) are both in the snapshot, and the outer one is replaced first. The inner `<pre>` is
//! then transformed inside a subtree that is no longer in the document and its replacement is
//! never seen -- upstream behaves identically, because `replaceWith` on a node whose ancestor was
//! replaced writes into the same orphaned subtree, and it counts both.

use crate::dom::{parent_element, select_all as select, select_first};
use crate::text::{escape_attr, escape_text, js_trim, utf16_len};
use dom_query::{Matcher, NodeRef};
use regex::Regex;
use std::sync::LazyLock;

use crate::dom::{closest_match, compile, contains, count_words, tag_name};

use super::code_text::{
    append_line_break, language_from_classes, language_from_label, normalize_code,
};

pub use super::code_text::CODE_LANGUAGES;

/// Compile a selector literal from this file. A failure is a bug here, not bad input.
fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("selector literal in code.rs must compile")
}

/// The rule's `selector` list (lines 127-145), joined with `', '` as upstream does.
const CODE_BLOCK_SELECTOR: &str = concat!(
    // Basic code blocks
    "pre, ",
    // Common syntax highlighter containers
    r#"div[class*="prismjs"], "#,
    ".syntaxhighlighter, ",
    ".highlight, ",
    ".highlight-source, ",
    ".wp-block-syntaxhighlighter-code, ",
    ".wp-block-code, ",
    r#"div[class*="language-"], "#,
    // JetBrains Writerside documentation code blocks
    ".code-block[data-lang], ",
    // Verso/Lean docs style highlighted code blocks
    "code.hl.block"
);

// Selectors used inside the transform. Upstream runs these through `querySelector(All)` and
// `matches` on every hit; compiling them once per process is the only reason this file has
// statics at all.
static UI_BUTTON: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"button, [class*="codeblock-button"]"#));
static HEADER_CHROME: LazyLock<Matcher> = LazyLock::new(|| {
    matcher(r#"[class*="header"], [class*="toolbar"], [class*="titlebar"], [class*="title-bar"]"#)
});
static LINE_MARKER: LazyLock<Matcher> = LazyLock::new(|| matcher("[data-line], .line"));
static LINE_MARKER_OR_PRE: LazyLock<Matcher> = LazyLock::new(|| matcher("[data-line], .line, pre"));
static CODE_WITH_LANG: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"code[data-lang], code[class*="language-"]"#));
static CODE: LazyLock<Matcher> = LazyLock::new(|| matcher("code"));
static CM_CONTENT: LazyLock<Matcher> = LazyLock::new(|| matcher(".cm-content"));
static DIV: LazyLock<Matcher> = LazyLock::new(|| matcher("div"));
static WP_BLOCK: LazyLock<Matcher> =
    LazyLock::new(|| matcher(".syntaxhighlighter, .wp-block-syntaxhighlighter-code"));
static WP_TABLE_CONTAINER: LazyLock<Matcher> =
    LazyLock::new(|| matcher(".syntaxhighlighter table .code .container"));
static WP_CODE_LINE: LazyLock<Matcher> = LazyLock::new(|| matcher(".code .line"));
static HOVER_INFO: LazyLock<Matcher> = LazyLock::new(|| matcher(".hover-info, .hover-container"));
static LINE_LIKE: LazyLock<Matcher> = LazyLock::new(|| {
    matcher(r#"div[class*="line"], span[class*="line"], .ec-line, [data-line-number], [data-line]"#)
});
static SPAN_LNT: LazyLock<Matcher> = LazyLock::new(|| matcher("span.lnt"));
static SPAN_LINENO: LazyLock<Matcher> = LazyLock::new(|| matcher("span.lineno"));
static RSH_LINE_NUMBER: LazyLock<Matcher> =
    LazyLock::new(|| matcher(".react-syntax-highlighter-line-number"));
static ROUGE_GUTTER: LazyLock<Matcher> = LazyLock::new(|| matcher(".rouge-gutter"));
static LINE_CODE_CONTAINER: LazyLock<Matcher> = LazyLock::new(|| {
    matcher(r#".code:not(.token), .content:not(.token), [class*="code-"], [class*="content-"]"#)
});
static LINE_NUMBER_GUTTER: LazyLock<Matcher> = LazyLock::new(|| {
    matcher(r#".line-number, .gutter, [class*="line-number"], [class*="gutter"]"#)
});
static PRE: LazyLock<Matcher> = LazyLock::new(|| matcher("pre"));
static CODE_PRE_MARKER: LazyLock<Matcher> =
    LazyLock::new(|| matcher(r#"code[data-lang], code[class*="language-"], .line, [data-line]"#));
static SPAN_WITH_CLASS: LazyLock<Matcher> = LazyLock::new(|| matcher("span[class]"));
static DATA_CALLOUT: LazyLock<Matcher> = LazyLock::new(|| matcher("[data-callout]"));
static SEMANTIC_SIBLING_CONTENT: LazyLock<Matcher> = LazyLock::new(|| {
    matcher("pre, code, img, svg, table, h1, h2, h3, h4, h5, h6, p, blockquote, ul, ol, hr")
});
static VERSO_LEAN_BLOCK: LazyLock<Matcher> = LazyLock::new(|| matcher("code.hl.block"));
static VERSO_MARKED: LazyLock<Matcher> =
    LazyLock::new(|| matcher("code.hl.block, pre.hl.lean.lean-output"));

/// `/^\d+$/` with JavaScript's ASCII `\d`; Rust's would also match `٣` (Arabic-Indic three).
static DIGITS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9]+$").unwrap());

/// One `{selector, element, transform}` record from upstream's `codeBlockRules`.
pub struct CodeBlockRule {
    /// `selector`, compiled once. `None` is upstream's `catch`: a selector the engine cannot
    /// parse skips the rule instead of aborting the sweep.
    pub matcher: Option<Matcher>,
    /// `element`: the tag the rule produces. Upstream only reads it for rules that have no
    /// `transform`; kept so the record stays a transcription of the table.
    pub element: &'static str,
    /// `transform`, returning the replacement markup rather than a detached element.
    pub transform: fn(&NodeRef<'_>) -> String,
}

/// `codeBlockRules` (lines 125-514).
pub static CODE_BLOCK_RULES: LazyLock<Vec<CodeBlockRule>> = LazyLock::new(|| {
    vec![CodeBlockRule {
        matcher: compile(CODE_BLOCK_SELECTOR),
        element: "pre",
        transform: transform_code_block,
    }]
});

/// Rewrite every code block under `element` to plain `<pre><code>`.
///
/// Mirrors the `ELEMENT_STANDARDIZATION_RULES` sweep (`standardize.ts` lines 1336-1357) for the
/// code-block rules only: for each rule, every descendant matching its selector is handed to the
/// transform and replaced by what comes back. Descendants only -- `querySelectorAll` never
/// matches the root. Mutates the document in place and returns the number of elements replaced,
/// upstream's contribution to `processedCount`.
pub fn apply_code_block_rules(element: &NodeRef<'_>) -> usize {
    let mut processed = 0usize;

    for rule in CODE_BLOCK_RULES.iter() {
        // Upstream's try/catch around `querySelectorAll`: an unparseable selector skips the rule.
        let Some(rule_matcher) = rule.matcher.as_ref() else {
            continue;
        };

        // Snapshotted, as upstream's `NodeListOf` is: `querySelectorAll` is static, so an element
        // matched here is transformed even if an earlier replacement has since detached it.
        for el in select(element, rule_matcher) {
            let replacement = (rule.transform)(&el);
            el.replace_with_html(replacement);
            processed += 1;
        }
    }

    processed
}

/// The rule's `transform` (lines 147-512): clean the block up, then build its replacement.
///
/// The element is mutated in place along the way -- buttons, toolbars and neighbouring chrome are
/// removed from the live document before the replacement markup is returned, which is why this
/// cannot be a pure function of the element's text.
fn transform_code_block(el: &NodeRef<'_>) -> String {
    // (149-153) `hasHTMLElementProps` guards against a non-HTML element reaching the transform in
    // a partial DOM; everything the sweep yields here is an element, so the guard is dropped. Its
    // `return el` path would be `el.replaceWith(el)` -- a no-op that still counts.

    // (155-158) Copy/fullscreen buttons survive the ordinary button removal because everything
    // inside <pre>/<code> is protected from it.
    for btn in select(el, &UI_BUTTON) {
        btn.remove_from_parent();
    }

    // (160-173) Headers and toolbars, *after* the buttons so the text left behind is a bare label.
    for elem in select(el, &HEADER_CHROME) {
        let tag = tag_name(&elem);
        if tag != "div" && tag != "span" {
            continue;
        }
        // A `.line` ancestor means this is code, not chrome -- but only when that ancestor is
        // inside the block; `closest` may climb past `el` into the page around it.
        if let Some(line_ancestor) = closest_match(&elem, &LINE_MARKER) {
            if contains(el, &line_ancestor) {
                continue;
            }
        }
        if !select(&elem, &LINE_MARKER_OR_PRE).is_empty() {
            continue;
        }
        let text = elem.text();
        // `countWords("") == 0`, so an emptied header is removed too.
        if count_words(js_trim(&text)) <= 5 {
            elem.remove_from_parent();
        }
    }

    let cm_content = select_first(el, &CM_CONTENT);
    let language = read_language(el, cm_content);
    let content = read_code(el, cm_content);
    let code_content = normalize_code(&content, el.is_match(&VERSO_LEAN_BLOCK));

    // (465-494) Filename labels and copy bars that sit *beside* the block, up to three levels up,
    // removed before the replacement so they cannot leak in when wrappers are later flattened.
    let mut ancestor = Some(*el);
    for _ in 0..3 {
        let Some(anc) = ancestor else { break };
        let Some(container) = parent_element(&anc) else {
            break;
        };
        if tag_name(&container) == "body" {
            break;
        }
        // Many children means this is the article body, not a tight code-block wrapper.
        if container.element_children().len() > 5 {
            break;
        }
        // Inside a callout, the siblings are the callout's title and body, not chrome.
        if closest_match(&container, &DATA_CALLOUT).is_some() {
            break;
        }

        for sib in container.element_children() {
            if contains(&sib, el) {
                continue;
            }
            let sib_tag = tag_name(&sib);
            if sib_tag != "div" && sib_tag != "span" {
                continue;
            }
            let sib_text = sib.text();
            let sib_words = count_words(js_trim(&sib_text));
            if sib_words <= 5 && select_first(&sib, &SEMANTIC_SIBLING_CONTENT).is_none() {
                sib.remove_from_parent();
            }
        }

        ancestor = Some(container);
    }

    // (496-511) The replacement. Attribute order follows upstream's `setAttribute` calls, i.e.
    // DOM insertion order. linkedom serializes a constructed element's attributes in *reverse*
    // insertion order, so the Node reference prints `class` before `data-lang`; that is a quirk
    // of its serializer rather than of defuddle, and parity is measured on markdown, where
    // attribute order does not survive at all.
    let mut out = String::with_capacity(code_content.len() + 64);
    if el.is_match(&VERSO_MARKED) {
        out.push_str(r#"<pre data-verso-code="true">"#);
    } else {
        out.push_str("<pre>");
    }
    if let Some(language) = language {
        let lang = escape_attr(&language);
        out.push_str(&format!(
            r#"<code data-lang="{lang}" class="language-{lang}">"#
        ));
    } else {
        out.push_str("<code>");
    }
    out.push_str(&escape_text(&code_content));
    out.push_str("</code></pre>");
    out
}

/// Read language hints from the block, its code child, ancestors, then a CodeMirror label.
fn read_language(el: &NodeRef<'_>, cm_content: Option<NodeRef<'_>>) -> Option<String> {
    code_language(el)
        .or_else(|| {
            // In Chroma tables, a code element without a language may be the line-number column.
            let code = select_first(el, &CODE_WITH_LANG).or_else(|| select_first(el, &CODE))?;
            code_language(&code)
        })
        .or_else(|| {
            std::iter::successors(parent_element(el), parent_element)
                .find_map(|ancestor| code_language(&ancestor))
        })
        .or_else(|| {
            let cm = cm_content?;
            // Skip wrappers around the listing. The search can still see divs within the listing.
            select(el, &DIV)
                .into_iter()
                .filter(|div| !contains(div, &cm))
                .find_map(|div| language_from_label(&div.text()))
        })
}

fn code_language(element: &NodeRef<'_>) -> Option<String> {
    ["data-lang", "data-language", "language"]
        .into_iter()
        .find_map(|name| element.attr(name).filter(|value| !value.is_empty()))
        .map(|language| language.to_lowercase())
        .or_else(|| language_from_classes(&element.attr("class")?))
}

/// Read the listing from WordPress, CodeMirror or ordinary highlighted markup.
fn read_code(el: &NodeRef<'_>, cm_content: Option<NodeRef<'_>>) -> String {
    if el.is_match(&WP_BLOCK) {
        let wordpress = extract_wordpress_content(el);
        if !wordpress.is_empty() {
            return wordpress;
        }
    }
    if let Some(cm) = cm_content {
        return extract_structured_text(&cm);
    }
    if matches!(tag_name(el).as_str(), "pre" | "code") {
        return extract_structured_text(el);
    }

    // Select the code column before a line-number pre, while excluding wrapper indentation.
    let pres = select(el, &PRE);
    let code_pre = pres
        .iter()
        .find(|pre| select_first(pre, &CODE_PRE_MARKER).is_some())
        .or_else(|| {
            pres.iter().find(|pre| {
                !pre.has_class("lineno") && select_first(pre, &SPAN_WITH_CLASS).is_some()
            })
        });
    extract_structured_text(code_pre.unwrap_or(el))
}

/// SyntaxHighlighter's table and non-table WordPress layouts differ in how they mark spaces.
fn extract_wordpress_content(element: &NodeRef<'_>) -> String {
    let table = select_first(element, &WP_TABLE_CONTAINER);
    let lines = table
        .map(|container| container.element_children())
        .unwrap_or_else(|| select(element, &WP_CODE_LINE));
    lines
        .iter()
        .map(|line| {
            let code: String = select(line, &CODE)
                .into_iter()
                .map(|span| {
                    let text = span.text();
                    if table.is_some() && span.has_class("spaces") {
                        " ".repeat(utf16_len(&text))
                    } else {
                        text.to_string()
                    }
                })
                .collect();
            if code.is_empty() {
                line.text().to_string()
            } else {
                code
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `extractStructuredText` (lines 289-393): the node's text with line structure preserved.
///
/// Recursive, as upstream: the special cases return early and two of them recurse into a specific
/// child, which an explicit worklist could only reproduce by rebuilding the call stack by hand.
/// Depth is bounded by the nesting inside one code block.
fn extract_structured_text(node: &NodeRef<'_>) -> String {
    if node.is_text() {
        let text = node.text();
        // Whitespace between line spans (rehype-pretty-code, Shiki): the line handling below
        // already appended a newline for each line, so this one would double it. Note the query
        // is on the *parent*, so it sees this node's siblings.
        if parent_element(node).is_some_and(|p| select_first(&p, &LINE_MARKER).is_some())
            && js_trim(&text).is_empty()
        {
            return String::new();
        }
        return text.to_string();
    }

    // Comments are neither text nor element upstream and fall through to `''`.
    let mut text = String::new();
    if node.is_element() {
        // Verso hover tooltips duplicate inferred types; keep the visible token stream only.
        if node.is_match(&HOVER_INFO) {
            return String::new();
        }

        let tag = tag_name(node);
        // UI chrome injected into <code> (rehype-pretty-copy buttons, injected <style>).
        if tag == "button" || tag == "style" {
            return String::new();
        }

        if tag == "br" {
            // A <br> right after a line span (Hexo/Highlight.js) would double that line's break.
            if let Some(prev) = node.prev_element_sibling() {
                if prev.is_match(&LINE_LIKE) {
                    return String::new();
                }
            }
            return "\n".to_string();
        }

        // Hugo/Chroma line numbers live in their own table column.
        if node.is_match(&SPAN_LNT) {
            return String::new();
        }
        // Pygments line numbers are interspersed in the code itself.
        if node.is_match(&SPAN_LINENO) {
            return String::new();
        }
        if node.is_match(&RSH_LINE_NUMBER) {
            return String::new();
        }
        // Rouge's gutter is a separate table cell.
        if node.is_match(&ROUGE_GUTTER) {
            return String::new();
        }

        // A two-child row whose first child is all digits is a numbered line; without this the
        // gutter and the code are concatenated as "1AGENTS.md". Checked *before* the line-based
        // formats below, so it wins for a `<div class="line">` shaped this way.
        if tag == "div" || tag == "span" {
            let children = node.element_children();
            if children.len() == 2 {
                let gutter = children[0].text();
                if DIGITS.is_match(js_trim(&gutter)) {
                    return append_line_break(&extract_structured_text(&children[1]));
                }
            }
        }

        // Line-based formats: one div/span per line, across many highlighters.
        if node.is_match(&LINE_LIKE) {
            // 1. A dedicated code container.
            if let Some(code_container) = select_first(node, &LINE_CODE_CONTAINER) {
                return append_line_break(&code_container.text());
            }

            // 2. The line number is a separate element. `contains` is true for the element
            // itself, which is how the gutter child is the one that gets dropped; a gutter nested
            // deeper than a direct child filters nothing and its digits stay in the line.
            if let Some(line_number) = select_first(node, &LINE_NUMBER_GUTTER) {
                let without_line_num: String = node
                    .children()
                    .iter()
                    .filter(|child| !contains(&line_number, child))
                    .map(extract_structured_text)
                    .collect();
                return append_line_break(&without_line_num);
            }

            // 3. The whole line.
            return append_line_break(&node.text());
        }

        // `childNodes`, not `children`: the text is in the text nodes.
        for child in node.children() {
            text.push_str(&extract_structured_text(&child));
        }
    }

    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    /// Run the sweep over a content root holding `inner`; returns the document and the count.
    fn run(inner: &str) -> (String, usize) {
        let html = format!("<body><div id=\"root\">{inner}</div></body>");
        let doc = Document::from(html.as_str());
        let selection = doc.select("#root");
        let root = selection.nodes()[0];
        let n = apply_code_block_rules(&root);
        (doc.html().to_string(), n)
    }

    #[test]
    fn a_plain_highlighted_pre_keeps_its_code_and_gains_a_language_attribute() {
        let (html, n) = run(r#"<pre><code class="language-js">const a = 1;</code></pre>"#);
        assert_eq!(n, 1);
        assert!(
            html.contains(r#"<pre><code data-lang="js" class="language-js">const a = 1;"#),
            "{html}"
        );
    }

    #[test]
    fn the_language_is_taken_from_an_ancestor_when_the_block_itself_has_none() {
        // `lang-rust` is not matched by the rule's own selector, so only the <pre> is rewritten
        // and the wrapper survives -- the language can only come from the ancestor walk.
        let (html, n) = run(r#"<div class="lang-rust"><pre><code>let x;</code></pre></div>"#);
        assert_eq!(n, 1);
        assert!(html.contains(r#"data-lang="rust""#), "{html}");
        assert!(html.contains(r#"class="lang-rust""#), "{html}");
    }

    #[test]
    fn buttons_go_before_headers_are_measured() {
        // The ordering upstream calls out: with the copy button's text still in place the toolbar
        // is six words and survives the <= 5 test. Buttons are removed first, so it is one word.
        let (html, _) = run(concat!(
            r#"<pre><div class="toolbar">shell"#,
            "<button>Copy to clipboard right now please</button></div>",
            "<code>ls -la</code></pre>"
        ));
        assert!(
            !html.contains("toolbar"),
            "the toolbar must be gone: {html}"
        );
        assert!(!html.contains("shell"), "{html}");
        assert!(html.contains("<pre><code>ls -la</code></pre>"), "{html}");
    }

    #[test]
    fn a_chroma_table_drops_the_line_number_column() {
        let (html, n) = run(concat!(
            r#"<div class="highlight"><table><tr>"#,
            r#"<td class="lntd"><pre class="chroma"><code>"#,
            "<span class=\"lnt\">1\n</span><span class=\"lnt\">2\n</span>",
            "</code></pre></td>",
            r#"<td class="lntd"><pre class="chroma"><code class="language-python">"#,
            "<span class=\"line\"><span class=\"cl\">import os</span></span>\n",
            "<span class=\"line\"><span class=\"cl\">print(os)</span></span>",
            "</code></pre></td></tr></table></div>"
        ));
        // The wrapper and both <pre>s are in the snapshot; the two inner ones are transformed
        // inside the subtree the first replacement detached, and never reach the output.
        assert_eq!(n, 3, "{html}");
        // The language comes from the *second* <code>: the first is the line-number column and
        // carries no language class, which is what the `code[class*="language-"]` preference is
        // there for.
        assert!(
            html.contains(
                "<pre><code data-lang=\"python\" class=\"language-python\">\
                 import os\nprint(os)</code></pre>"
            ),
            "{html}"
        );
        assert!(!html.contains("lnt"), "no line numbers: {html}");
    }

    #[test]
    fn a_language_class_upstream_does_not_recognise_yields_no_language() {
        // CODE_LANGUAGES lists `golang`, not `go`, so Hugo's own `language-go` is not believed --
        // class names, unlike `data-lang`, are only accepted when they name a known language.
        // Confirmed by running upstream's `codeBlockRules` over this exact markup: it emits a
        // bare `<code>` too.
        let (html, n) = run(concat!(
            r#"<div class="highlight"><table><tr>"#,
            r#"<td class="lntd"><pre class="chroma"><code>"#,
            "<span class=\"lnt\">1\n</span><span class=\"lnt\">2\n</span>",
            "</code></pre></td>",
            r#"<td class="lntd"><pre class="chroma"><code class="language-go">"#,
            "<span class=\"line\"><span class=\"cl\">package main</span></span>\n",
            "<span class=\"line\"><span class=\"cl\">func main() {}</span></span>",
            "</code></pre></td></tr></table></div>"
        ));
        assert_eq!(n, 3, "{html}");
        assert!(
            html.contains("<pre><code>package main\nfunc main() {}</code></pre>"),
            "{html}"
        );
        assert!(!html.contains("data-lang"), "{html}");
    }

    #[test]
    fn a_numeric_gutter_in_a_two_child_row_is_not_glued_to_the_code() {
        // The naive walk concatenates every text node and produces "1AGENTS.md".
        let (html, _) = run(concat!(
            "<pre><div><span>1</span><span>AGENTS.md</span></div>",
            "<div><span>2</span><span>README</span></div></pre>"
        ));
        assert!(html.contains("AGENTS.md\nREADME"), "{html}");
        assert!(!html.contains("1AGENTS.md"), "{html}");
    }

    #[test]
    fn a_br_after_a_line_span_does_not_double_the_break() {
        let (html, _) = run(concat!(
            r#"<pre><span class="line">a</span><br>"#,
            r#"<span class="line">b</span><br></pre>"#
        ));
        assert!(html.contains("<pre><code>a\nb</code></pre>"), "{html}");
    }

    #[test]
    fn a_wrapper_is_dedented_before_it_is_trimmed() {
        // JetBrains Writerside: the listing carries the surrounding HTML's indentation, and only
        // removing the common prefix first keeps `pass` indented under `def`.
        let (html, _) = run(concat!(
            "<div class=\"code-block\" data-lang=\"python\">\n    <code>\n",
            "        def f():\n            pass\n    </code>\n</div>"
        ));
        assert!(
            html.contains(
                "<pre><code data-lang=\"python\" class=\"language-python\">\
                 def f():\n    pass</code></pre>"
            ),
            "{html}"
        );
    }

    #[test]
    fn a_wordpress_table_rebuilds_the_indentation_held_in_spaces_spans() {
        let (html, _) = run(concat!(
            r#"<div class="syntaxhighlighter bash nogutter"><table><tr>"#,
            r#"<td class="code"><div class="container">"#,
            r#"<div class="line number1"><code class="keyword">echo</code>"#,
            "<code class=\"spaces\">\u{a0}\u{a0}</code><code class=\"string\">hi</code></div>",
            "</div></td></tr></table></div>"
        ));
        assert!(
            html.contains(
                "<pre><code data-lang=\"bash\" class=\"language-bash\">echo  hi</code></pre>"
            ),
            "{html}"
        );
    }

    #[test]
    fn a_verso_block_keeps_its_trailing_newlines_and_drops_hover_tooltips() {
        let (html, _) = run(concat!(
            "<code class=\"hl block\">  theorem foo",
            r#"<span class="hover-info">Nat -> Nat</span>"#,
            "\n\n  </code>"
        ));
        assert!(
            html.contains("<pre data-verso-code=\"true\"><code>theorem foo\n\n</code></pre>"),
            "trailing newlines must survive for the later merge: {html}"
        );
        assert!(!html.contains("Nat -&gt; Nat"), "{html}");
    }

    #[test]
    fn chrome_beside_the_block_is_removed_but_real_neighbours_are_kept() {
        let (html, _) = run(concat!(
            r#"<div class="wrap"><div class="filename">main.rs</div>"#,
            "<pre><code>x</code></pre>",
            "<p>caption</p>",
            r#"<div class="desc">This sentence has clearly more than five words</div>"#,
            r#"<div class="thumb"><img src="a.png"></div></div>"#
        ));
        assert!(!html.contains("main.rs"), "the chip must go: {html}");
        assert!(html.contains("caption"), "a <p> is not chrome: {html}");
        assert!(html.contains("This sentence"), "over five words: {html}");
        assert!(html.contains("a.png"), "holds an image: {html}");
    }

    #[test]
    fn siblings_inside_a_callout_are_left_alone() {
        let (html, _) = run(concat!(
            r#"<div data-callout="note"><div class="callout-title">Note</div>"#,
            "<pre><code>x</code></pre></div>"
        ));
        assert!(
            html.contains("Note"),
            "callout structure is not chrome: {html}"
        );
    }

    #[test]
    fn a_codemirror_header_label_names_the_language_but_only_after_a_javascript_trim() {
        // The case a naive port gets wrong. `str::trim` strips U+0085 (NEL) and would leave
        // "bash"; JavaScript's trim does not, so upstream sees "\u{85}bash", finds it in no
        // language set, and emits a <code> with no language at all.
        let block = |label: &str| {
            format!(
                concat!(
                    r#"<pre class="cm"><div class="lang"><div>{}</div></div>"#,
                    r#"<div class="cm-content">echo hi</div></pre>"#
                ),
                label
            )
        };

        let (html, _) = run(&block("\u{85}bash"));
        assert!(
            !html.contains("data-lang"),
            "U+0085 is not trimmed by JavaScript: {html}"
        );
        assert!(html.contains("<code>echo hi</code>"), "{html}");

        let (html, _) = run(&block("bash"));
        assert!(html.contains(r#"data-lang="bash""#), "{html}");
        assert!(
            html.contains("<code data-lang=\"bash\" class=\"language-bash\">echo hi</code>"),
            "only .cm-content is extracted: {html}"
        );
    }

    #[test]
    fn code_that_looks_like_markup_survives_the_round_trip() {
        let (html, _) = run("<pre><code>if (a &lt; b &amp;&amp; c &gt; d) {}</code></pre>");
        assert!(
            html.contains("<pre><code>if (a &lt; b &amp;&amp; c &gt; d) {}</code></pre>"),
            "{html}"
        );
    }

    #[test]
    fn a_data_lang_attribute_is_believed_even_when_it_names_no_known_language() {
        // Upstream returns the attribute without consulting CODE_LANGUAGES; only class names are
        // checked against it.
        let (html, _) = run(r#"<pre data-lang="Brainfuck"><code>+[-]</code></pre>"#);
        assert!(html.contains(r#"data-lang="brainfuck""#), "{html}");
    }
}
