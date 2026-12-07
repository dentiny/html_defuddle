//! Code listing normalization over strings, independent of the page DOM.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::text::{is_js_whitespace, js_trim, JS_WHITESPACE_CLASS};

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
            ws = JS_WHITESPACE_CLASS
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

/// Normalizes a possible language label and accepts it only if it is a known language.
pub(super) fn language_from_label(label: &str) -> Option<String> {
    known_language(js_trim(label))
}

fn known_language(label: &str) -> Option<String> {
    let language = label.to_lowercase();
    CODE_LANGUAGES
        .contains(language.as_str())
        .then_some(language)
}

/// Reads language hints from highlighter classes in document order.
pub(super) fn language_from_classes(classes: &str) -> Option<String> {
    // HTML class tokens are split on ASCII whitespace, so NBSP can occur inside a token.
    let mut classes = classes.split_ascii_whitespace();
    if classes.clone().any(|class| class == "syntaxhighlighter") {
        let label = classes
            .clone()
            .find(|class| !matches!(*class, "syntaxhighlighter" | "nogutter"));
        if let Some(language) = label.and_then(known_language) {
            return Some(language);
        }
    }

    // The first class with a recognized prefixed language wins over every bare class.
    for class in classes.clone() {
        let lowered = class.to_lowercase();
        for pattern in HIGHLIGHTER_PATTERNS.iter() {
            if let Some(captures) = pattern.captures(&lowered) {
                let language = &captures[1];
                if CODE_LANGUAGES.contains(language) {
                    return Some(language.to_owned());
                }
            }
        }
    }
    classes.find_map(known_language)
}

static BLANK_LINE_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

/// Expand tabs and nonbreaking spaces. Verso keeps trailing line breaks for merging its blocks.
pub(super) fn normalize_code(text: &str, verso: bool) -> String {
    let text = if verso {
        text.trim_matches([' ', '\t'])
    } else {
        text
    };
    let expanded = text.replace('\t', "    ").replace('\u{a0}', " ");
    if verso {
        return expanded.trim_start_matches('\n').to_owned();
    }

    let lines = expanded.split('\n');
    let indent = lines
        .clone()
        .filter_map(|line| line.chars().position(|c| !is_js_whitespace(c)))
        .min()
        .unwrap_or_default();
    // Every JS whitespace character fits in one UTF-16 code unit, so character offsets agree
    // with the source implementation for these prefixes, including on whitespace-only lines.
    let dedented = if indent == 0 {
        expanded
    } else {
        lines
            .map(|line| {
                line.char_indices()
                    .nth(indent)
                    .map_or("", |(i, _)| &line[i..])
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    BLANK_LINE_RUN
        .replace_all(js_trim(&dedented), "\n\n")
        .into_owned()
}

/// Finish a line with a newline while preserving any line breaks already present.
pub(super) fn append_line_break(text: &str) -> String {
    format!("{}\n", text.strip_suffix('\n').unwrap_or(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedents_expanded_tabs_and_unicode_spaces_before_trimming() {
        let text = "\n\tlet x = 1;\n\u{2003}\u{2003}\u{2003}\u{2003}\u{a0}print(x);\n\n\n\tend\n";
        assert_eq!(normalize_code(text, false), "let x = 1;\n print(x);\n\nend");
    }

    #[test]
    fn verso_preserves_relative_indent_and_trailing_line_breaks() {
        assert_eq!(normalize_code("  \n\tcode\n\n  ", true), "    code\n\n");
        assert_eq!(append_line_break("code"), "code\n");
        assert_eq!(append_line_break("code\n\n"), "code\n\n");
    }

    #[test]
    fn language_hints_preserve_class_precedence_and_ascii_tokenization() {
        assert_eq!(
            language_from_classes("rust lang-PYTHON language-json").as_deref(),
            Some("python")
        );
        assert_eq!(
            language_from_classes("syntaxhighlighter nogutter BASH language-json").as_deref(),
            Some("bash")
        );
        assert_eq!(language_from_classes("rust\u{a0}json"), None);
        assert_eq!(
            language_from_classes("language-rust\u{a0}lang-json").as_deref(),
            Some("rust")
        );
        assert_eq!(
            language_from_label("\u{feff} TyPeScRiPt\u{a0}").as_deref(),
            Some("typescript")
        );
    }
}
