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

use dom_query::{Matcher, NodeRef, Selection};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

use crate::dom::{class_name, closest_match, compile, contains, count_words, tag_name};

/// Compile a selector literal from this file. A failure is a bug here, not bad input.
fn matcher(selector: &str) -> Matcher {
    compile(selector).expect("selector literal in code.rs must compile")
}

/// JavaScript's `\s` as a character-class body: WhiteSpace + LineTerminator.
///
/// Rust's `\s` is `\p{White_Space}`, which adds U+0085 and drops U+FEFF. Class tokens are split
/// on *ASCII* whitespace by the DOM's ordered-set parser, so a token can legitimately contain
/// U+00A0 and the distinction reaches the fallback pattern below.
const JS_WS_CLASS: &str =
    r"\t\n\x0B\f\r \x{A0}\x{1680}\x{2000}-\x{200A}\x{2028}\x{2029}\x{202F}\x{205F}\x{3000}\x{FEFF}";

/// `HIGHLIGHTER_PATTERNS` (lines 4-16), in upstream's order -- the first hit wins.
///
/// `(\w+)` is `[A-Za-z0-9_]+` here: JavaScript's `\w` is ASCII-only, while Rust's would also
/// match `language-日本`. Every pattern is applied to an already-lowercased class token, so the
/// last one's `i` flag is inert; it is kept so the table reads as the original.
static HIGHLIGHTER_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"^language-([A-Za-z0-9_]+)$").unwrap(),
        Regex::new(r"^lang-([A-Za-z0-9_]+)$").unwrap(),
        Regex::new(r"^([A-Za-z0-9_]+)-code$").unwrap(),
        Regex::new(r"^code-([A-Za-z0-9_]+)$").unwrap(),
        Regex::new(r"^syntax-([A-Za-z0-9_]+)$").unwrap(),
        Regex::new(r"^code-snippet__([A-Za-z0-9_]+)$").unwrap(),
        Regex::new(r"^highlight-([A-Za-z0-9_]+)$").unwrap(),
        Regex::new(r"^([A-Za-z0-9_]+)-snippet$").unwrap(),
        // fallback
        Regex::new(&format!(
            r"(?i)(?:^|[{ws}])(?:language|lang|brush|syntax)-([A-Za-z0-9_]+)(?:[{ws}]|$)",
            ws = JS_WS_CLASS
        ))
        .unwrap(),
    ]
});

/// `CODE_LANGUAGES` (lines 19-121): the languages a class name or header label may name.
///
/// Membership is case-sensitive, as upstream's `Set`; every caller lowercases first. Aliases are
/// listed alongside their language (`cpp`/`c++`, `haskell`/`hs`) exactly as upstream does.
#[rustfmt::skip] // packed so this table and upstream's can be compared by eye
pub static CODE_LANGUAGES: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "abap", "actionscript", "ada", "adoc", "agda", "antlr4", "applescript", "arduino",
        "armasm", "asciidoc", "aspnet", "atom", "bash", "batch", "c", "clojure", "cmake",
        "cobol", "coffeescript", "cpp", "c++", "crystal", "csharp", "cs", "dart", "django",
        "dockerfile", "dotnet", "elixir", "elm", "erlang", "fortran", "fsharp", "gdscript",
        "gitignore", "glsl", "golang", "gradle", "graphql", "groovy", "haskell", "hs", "haxe",
        "hlsl", "html", "idris", "java", "javascript", "js", "jsx", "jsdoc", "json", "jsonp",
        "julia", "kotlin", "latex", "lean", "lean4", "lisp", "elisp", "livescript", "lua",
        "makefile", "markdown", "md", "markup", "masm", "mathml", "matlab", "mongodb", "mysql",
        "nasm", "nginx", "nim", "nix", "objc", "ocaml", "pascal", "perl", "php", "postgresql",
        "powershell", "prolog", "puppet", "python", "regex", "rss", "ruby", "rb", "rust",
        "scala", "scheme", "shell", "sh", "solidity", "sparql", "sql", "ssml", "svg", "swift",
        "tcl", "terraform", "tex", "toml", "typescript", "ts", "tsx", "unrealscript", "verilog",
        "vhdl", "webassembly", "wasm", "xml", "yaml", "yml", "zig",
    ]
    .into_iter()
    .collect()
});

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
/// `/\n{3,}/g`.
static BLANK_LINE_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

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

    // (213-235) The element, then its ancestors, until a language turns up. Upstream's comment
    // here says ancestors are *not* searched; the code plainly walks them, and the comment is
    // about the `querySelector` below -- which looks inside `el` only, so a sibling code block
    // already rewritten cannot lend its language to this one.
    let mut language = String::new();
    let mut current = Some(*el);
    while let Some(cur) = current {
        if !language.is_empty() {
            break;
        }
        language = code_language(&cur);

        if language.is_empty() && cur.id == el.id {
            // Prefer a <code> that already advertises a language; in table-based layouts
            // (Hugo/Chroma) the first <code> is the line-number column and has none.
            let code_el = select_first(&cur, &CODE_WITH_LANG).or_else(|| select_first(&cur, &CODE));
            if let Some(code_el) = code_el {
                language = code_language(&code_el);
            }
        }

        current = parent_element(&cur);
    }

    // (237-250) CodeMirror blocks (ChatGPT's runnable snippets) name the language only in the
    // header text. Divs *inside* .cm-content are not skipped -- only those containing it are --
    // so a line of code reading exactly `python` would be taken as the label. Ported as-is.
    let cm_content = select_first(el, &CM_CONTENT);
    if let Some(cm) = cm_content {
        if language.is_empty() {
            for div in select(el, &DIV) {
                if contains(&div, &cm) {
                    continue;
                }
                let raw = div.text();
                let text = js_trim(&raw).to_lowercase();
                if !text.is_empty() && CODE_LANGUAGES.contains(text.as_str()) {
                    language = text;
                    break;
                }
            }
        }
    }

    // (395-426) Content extraction: WordPress first, then CodeMirror, then structured text.
    let mut code_content = String::new();
    if el.is_match(&WP_BLOCK) {
        code_content = extract_wordpress_content(el);
    }

    if code_content.is_empty() {
        if let Some(cm) = cm_content {
            // Only .cm-content, or the header and the copy/run buttons would be mixed into the
            // listing.
            code_content = extract_structured_text(&cm);
        } else {
            let mut extract_target = *el;
            let tag = tag_name(el);
            if tag != "pre" && tag != "code" {
                // A wrapper's own HTML-template indentation would otherwise leak into the code,
                // and in table-based layouts the first <pre> is the line-number column.
                let pres = select(el, &PRE);
                let code_pre = pres
                    .iter()
                    .find(|p| select_first(p, &CODE_PRE_MARKER).is_some())
                    .or_else(|| {
                        pres.iter().find(|p| {
                            select_first(p, &SPAN_WITH_CLASS).is_some() && !p.has_class("lineno")
                        })
                    });
                if let Some(code_pre) = code_pre {
                    extract_target = *code_pre;
                }
            }
            code_content = extract_structured_text(&extract_target);
        }
    }

    // (428-463) Clean-up. The Verso branch keeps trailing newlines so the section gaps survive
    // the later merge of adjacent blocks; every other block is trimmed hard.
    let is_verso_lean_block = el.is_match(&VERSO_LEAN_BLOCK);
    let code_content = if is_verso_lean_block {
        // `/^[ \t]+|[ \t]+$/g` has no `m` flag, so despite the `g` it only trims the two ends of
        // the whole string -- and it runs *before* tabs become spaces.
        let trimmed = code_content.trim_matches(|c| c == ' ' || c == '\t');
        let expanded = trimmed.replace('\t', "    ").replace('\u{a0}', " ");
        expanded.trim_start_matches('\n').to_string()
    } else {
        let expanded = code_content.replace('\t', "    ").replace('\u{a0}', " ");

        // Dedent before trimming, while the first line's indentation is still there.
        let lines: Vec<&str> = expanded.split('\n').collect();
        let mut min_indent = usize::MAX;
        for line in &lines {
            // `line.search(/\S/)`: the first character JavaScript would not call whitespace.
            if let Some(index) = line.chars().position(|c| !is_js_whitespace(c)) {
                min_indent = min_indent.min(index);
            }
        }
        if min_indent == usize::MAX {
            min_indent = 0;
        }
        // JS slices by UTF-16 code unit. Every character before `min_indent` on a line that has
        // content is whitespace, and all JS whitespace is BMP, so slicing by character agrees.
        let dedented = if min_indent > 0 {
            lines
                .iter()
                .map(|line| slice_from(line, min_indent))
                .collect::<Vec<&str>>()
                .join("\n")
        } else {
            expanded.clone()
        };

        let trimmed = js_trim(&dedented);
        let collapsed = BLANK_LINE_RUN.replace_all(trimmed, "\n\n");
        // The last two substitutions cannot fire -- `\s` already took every leading and trailing
        // newline -- but they are upstream's, and cheap.
        collapsed
            .trim_start_matches('\n')
            .trim_end_matches('\n')
            .to_string()
    };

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
    if language.is_empty() {
        out.push_str("<code>");
    } else {
        let lang = escape_attr(&language);
        out.push_str(&format!(
            r#"<code data-lang="{lang}" class="language-{lang}">"#
        ));
    }
    out.push_str(&escape_text(&code_content));
    out.push_str("</code></pre>");
    out
}

/// `getCodeLanguage` (lines 175-211): the block's language, lowercased, or an empty string.
///
/// A `data-lang`/`data-language`/`language` attribute wins outright and is *not* checked against
/// [`CODE_LANGUAGES`] -- whatever the site wrote is taken at its word. Class names are only
/// believed when they name a known language.
fn code_language(element: &NodeRef<'_>) -> String {
    // JS `a || b || c` treats an *empty* attribute as absent and falls through to the next one,
    // so the emptiness test belongs inside the search, not after it.
    let data_lang = ["data-lang", "data-language", "language"]
        .iter()
        .find_map(|name| {
            element
                .attr(name)
                .map(|v| v.to_string())
                .filter(|v| !v.is_empty())
        });
    if let Some(data_lang) = data_lang {
        return data_lang.to_lowercase();
    }

    // `classList` is the ordered-set parse of the attribute: split on ASCII whitespace, which is
    // narrower than `split_whitespace` and lets a token keep an embedded U+00A0.
    let class_attr = class_name(element);
    let class_names: Vec<&str> = class_attr.split_ascii_whitespace().collect();

    // SyntaxHighlighter writes `class="syntaxhighlighter bash nogutter"`.
    if class_names.contains(&"syntaxhighlighter") {
        let lang_class = class_names
            .iter()
            .find(|c| **c != "syntaxhighlighter" && **c != "nogutter");
        if let Some(lang_class) = lang_class {
            let lowered = lang_class.to_lowercase();
            if CODE_LANGUAGES.contains(lowered.as_str()) {
                return lowered;
            }
        }
    }

    // Class names outside, patterns inside: the first *class* with any match wins, not the first
    // pattern with any class.
    for class in &class_names {
        let lowered = class.to_lowercase();
        for pattern in HIGHLIGHTER_PATTERNS.iter() {
            // Upstream's `match[1]` truthiness check is dead -- group 1 is `+`-quantified and
            // never empty when the pattern matches.
            if let Some(captures) = pattern.captures(&lowered) {
                let lang = captures[1].to_lowercase();
                if CODE_LANGUAGES.contains(lang.as_str()) {
                    return lang;
                }
            }
        }
    }

    // Bare `class="rust"`.
    for class in &class_names {
        let lowered = class.to_lowercase();
        if CODE_LANGUAGES.contains(lowered.as_str()) {
            return lowered;
        }
    }

    String::new()
}

/// `extractWordPressContent` (lines 252-287): the two SyntaxHighlighter layouts, or `""`.
fn extract_wordpress_content(element: &NodeRef<'_>) -> String {
    // Table format: one child element per line, each a run of <code> spans.
    if let Some(code_container) = select_first(element, &WP_TABLE_CONTAINER) {
        let lines: Vec<String> = code_container
            .element_children()
            .iter()
            .map(|line| {
                let code_parts: String = select(line, &CODE)
                    .iter()
                    .map(|code| {
                        let text = code.text().to_string();
                        if code.has_class("spaces") {
                            // `' '.repeat(text.length)` counts UTF-16 code units.
                            " ".repeat(text.chars().map(char::len_utf16).sum())
                        } else {
                            text
                        }
                    })
                    .collect();
                if code_parts.is_empty() {
                    line.text().to_string()
                } else {
                    code_parts
                }
            })
            .collect();
        return lines.join("\n");
    }

    // Non-table format.
    let code_lines = select(element, &WP_CODE_LINE);
    if !code_lines.is_empty() {
        let lines: Vec<String> = code_lines
            .iter()
            .map(|line| {
                let code_parts: String = select(line, &CODE)
                    .iter()
                    .map(|code| code.text().to_string())
                    .collect();
                if code_parts.is_empty() {
                    line.text().to_string()
                } else {
                    code_parts
                }
            })
            .collect();
        return lines.join("\n");
    }

    String::new()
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
                    return with_trailing_newline(&extract_structured_text(&children[1]));
                }
            }
        }

        // Line-based formats: one div/span per line, across many highlighters.
        if node.is_match(&LINE_LIKE) {
            // 1. A dedicated code container.
            if let Some(code_container) = select_first(node, &LINE_CODE_CONTAINER) {
                return with_trailing_newline(&code_container.text());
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
                return with_trailing_newline(&without_line_num);
            }

            // 3. The whole line.
            return with_trailing_newline(&node.text());
        }

        // `childNodes`, not `children`: the text is in the text nodes.
        for child in node.children() {
            text.push_str(&extract_structured_text(&child));
        }
    }

    text
}

/// `text.replace(/\n$/, '') + '\n'`: exactly one trailing newline, at most one removed.
fn with_trailing_newline(text: &str) -> String {
    format!("{}\n", text.strip_suffix('\n').unwrap_or(text))
}

/// True for the characters JavaScript's `String.prototype.trim` and `\s` treat as whitespace.
///
/// WhiteSpace + LineTerminator from the spec. Differs from `char::is_whitespace` at exactly two
/// characters: U+0085 (NEL) is whitespace to Rust and not to JavaScript, and U+FEFF is the
/// reverse.
#[rustfmt::skip] // rustfmt splits the inclusive range across lines, which reads as two arms
fn is_js_whitespace(c: char) -> bool {
    matches!(c,
        '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | ' '
        | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}' | '\u{feff}')
}

/// `String.prototype.trim`. Use this, never `str::trim`, wherever upstream trims.
fn js_trim(text: &str) -> &str {
    text.trim_matches(is_js_whitespace)
}

/// `line.slice(n)`, counting characters.
fn slice_from(line: &str, n: usize) -> &str {
    line.char_indices().nth(n).map_or("", |(i, _)| &line[i..])
}

/// `element.querySelectorAll(selector)`: descendants of `root` only, as a snapshot.
fn select<'a>(root: &NodeRef<'a>, m: &Matcher) -> Vec<NodeRef<'a>> {
    Selection::from(*root).select_matcher(m).nodes().to_vec()
}

/// `element.querySelector(selector)`: the first descendant in document order.
fn select_first<'a>(root: &NodeRef<'a>, m: &Matcher) -> Option<NodeRef<'a>> {
    Selection::from(*root)
        .select_single_matcher(m)
        .nodes()
        .first()
        .copied()
}

/// `node.parentElement`: the parent, or `None` when it is not an element.
fn parent_element<'a>(node: &NodeRef<'a>) -> Option<NodeRef<'a>> {
    node.parent().filter(|p| p.is_element())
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
