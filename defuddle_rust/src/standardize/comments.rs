//! Port of `standardize.ts` -- removeHtmlComments and filterExtractorClasses (lines 441-463).
//!
//! `filterExtractorClasses` is a one-liner over `isExtractorClass`, which upstream keeps in
//! `utils/comments.ts`, next to the extractors that emit those classes so the two cannot drift.
//! The allowlist is ported here instead: the attribute strip is its only consumer in the ported
//! subset, because the site extractors that emit the classes are not ported at all. If a
//! `utils::comments` module ever appears, this belongs in it.

use dom_query::NodeRef;
use regex::Regex;
use std::sync::LazyLock;

/// Site identifiers the extractors use as a wrapper class alongside `post` / `comments`.
///
/// A closed set upstream -- a TypeScript union, so that adding an extractor without listing its
/// token is a compile error -- which is what makes "not in this list" mean "page markup".
const SITE_TOKENS: [&str; 11] = [
    "bluesky",
    "discourse",
    "github",
    "gmail",
    "hackernews",
    "linkedin",
    "lwn",
    "mastodon",
    "reddit",
    "threads",
    "twitter",
];

/// The rest of the vocabulary the extractors emit: the comment tree, the post wrappers,
/// `post-text` (hackernews), `quoted-post` and `x-article`.
///
/// `\w` is spelled out as ASCII deliberately. JavaScript's `\w` is `[A-Za-z0-9_]` without the `u`
/// flag, while Rust's is Unicode-aware and would additionally accept tokens like `post-café`.
static EXTRACTOR_CLASS_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:comments?|posts?|quoted-post|x-article)(?:-[0-9A-Za-z_-]+)?$").unwrap()
});

/// JavaScript's `\s`, the separator class upstream splits the attribute on.
///
/// Not `char::is_whitespace`, which is Unicode `White_Space`: that includes U+0085 (NEL), which
/// is not a JavaScript `\s`, and excludes U+FEFF, which is one. Neither belongs in a `class`
/// attribute, but guessing at that is how a transcription stops being one.
fn is_js_whitespace(c: char) -> bool {
    matches!(c,
        '\u{09}'..='\u{0d}' | '\u{20}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}' | '\u{feff}')
}

/// Reports whether a class token is extractor-authored markup rather than copied off the page.
///
/// Returns true for the enumerated site tokens and for the extractor's own class vocabulary.
/// Matching is exact and case-sensitive, as upstream: `post` and `comments` are ordinary CMS
/// class names, so a prefix test would let any page div keep its classes through the strip.
pub fn is_extractor_class(token: &str) -> bool {
    SITE_TOKENS.contains(&token) || EXTRACTOR_CLASS_TOKEN.is_match(token)
}

/// Keeps the extractor's own class tokens and drops the page's.
///
/// Returns the new `class` attribute value -- surviving tokens in their original order, joined by
/// single spaces -- or an empty string when nothing survives.
pub fn filter_extractor_classes(value: &str) -> String {
    // `str::split` with a char predicate breaks on *each* separator, where JavaScript's
    // `split(/\s+/)` treats a run as one; the difference is empty tokens between consecutive
    // spaces, and at either end of a padded value. JavaScript produces those leading and
    // trailing empties too, and `isExtractorClass("")` is false, so the filter below discards
    // every one of them and the two agree exactly.
    value
        .split(is_js_whitespace)
        .filter(|token| is_extractor_class(token))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Removes every HTML comment node inside `element`.
///
/// Returns the number removed, which upstream computes only to log. The element itself is never
/// examined: upstream's `TreeWalker` starts *after* its root, and so does `descendants()`.
pub fn remove_html_comments(element: &NodeRef<'_>) -> usize {
    // Collected before anything is removed. Upstream does this for its own reasons (it fills
    // `comments` from the walker, then empties it), but here it is also required: the iterator
    // form holds a borrow of the tree for its whole lifetime, and mutating mid-iteration panics.
    let comments: Vec<_> = element
        .descendants()
        .into_iter()
        .filter(|node| node.is_comment())
        .collect();

    let removed = comments.len();
    for node in comments {
        node.remove_from_parent();
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_query::Document;

    #[test]
    fn removes_comments_at_every_depth() {
        let doc = Document::from(
            r#"<body><div id="m"><!--a--><p>text<!--b--><span><!--c--></span></p></div></body>"#,
        );
        let main = doc.select("#m").nodes()[0];
        assert_eq!(remove_html_comments(&main), 3);
        let html = doc.html();
        assert!(!html.contains("<!--"), "no comment may survive: {html}");
        assert!(html.contains("text"));
    }

    #[test]
    fn leaves_comments_outside_the_element_alone() {
        // The walker is rooted at the element, not at the document -- a port that reached for
        // the whole tree would strip the page's comments before the content root is even chosen.
        let doc = Document::from(
            r#"<body><!--outer--><div id="m">x<!--inner--></div><!--tail--></body>"#,
        );
        let main = doc.select("#m").nodes()[0];
        assert_eq!(remove_html_comments(&main), 1);
        let html = doc.html();
        assert!(
            html.contains("<!--outer-->") && html.contains("<!--tail-->"),
            "{html}"
        );
        assert!(!html.contains("inner"));
    }

    #[test]
    fn takes_conditional_comment_markup_with_it() {
        // The `<p>` here is comment *text*, not an element, so it leaves with the comment. This
        // is the behaviour of a node-level strip and the reason upstream uses one.
        let doc = Document::from(
            r#"<body><div id="m"><!--[if lt IE 9]><p>legacy</p><![endif]-->
               <p>keep</p></div></body>"#,
        );
        let main = doc.select("#m").nodes()[0];
        assert_eq!(remove_html_comments(&main), 1);
        let html = doc.html();
        assert!(!html.contains("legacy"), "{html}");
        assert!(html.contains("keep"));
    }

    #[test]
    fn does_not_touch_comment_syntax_inside_script_text() {
        // Script bodies are raw text, so there is no comment node here at all. A string- or
        // regex-based strip -- the obvious shortcut -- would eat into the script instead.
        let doc = Document::from(
            r#"<body><div id="m"><script>var s = "<!-- hi -->";</script></div></body>"#,
        );
        let main = doc.select("#m").nodes()[0];
        assert_eq!(remove_html_comments(&main), 0);
        assert!(doc.html().contains("<!-- hi -->"));
    }

    #[test]
    fn accepts_every_class_the_extractors_emit() {
        for token in [
            "comment",
            "comments",
            "comment-author",
            "comment-content",
            "comment-date",
            "comment-link",
            "comment-metadata",
            "comment-points",
            "post",
            "post-content",
            "post-text",
            "quoted-post",
            "x-article",
        ]
        .iter()
        .chain(SITE_TOKENS.iter())
        {
            assert!(is_extractor_class(token), "{token} must survive the strip");
        }
    }

    #[test]
    fn rejects_page_markup_that_merely_starts_with_a_marker() {
        // The case a naive port fails: the allowlist is anchored and hyphen-delimited, so a page
        // class that happens to begin with `post` or `comment` is not extractor markup. A
        // `starts_with` test -- or a regex without the `$` -- keeps all three of the first here.
        for token in [
            "postscript",
            "commentary",
            "x-articles",
            "entry",
            "sponsored",
            "md",
            "richtext",
            "im",
            "adM",
            "CToWUd",
            "highlight",
            "Reddit",
            "",
        ] {
            assert!(!is_extractor_class(token), "{token} must be stripped");
        }
    }

    #[test]
    fn keeps_extractor_tokens_in_order_and_drops_the_page_s() {
        assert_eq!(
            filter_extractor_classes("sponsored comment entry comment-author"),
            "comment comment-author"
        );
        assert_eq!(filter_extractor_classes("reddit post"), "reddit post");
    }

    #[test]
    fn normalises_separators_and_returns_empty_when_nothing_survives() {
        // The empty tokens JavaScript's split produces at the ends and between runs are filtered
        // out rather than joined, so neither padding nor double spaces reach the output.
        assert_eq!(
            filter_extractor_classes("  post \n\t comment  "),
            "post comment"
        );
        assert_eq!(filter_extractor_classes("entry sponsored"), "");
        assert_eq!(filter_extractor_classes(""), "");
        assert_eq!(filter_extractor_classes("   "), "");
    }
}
