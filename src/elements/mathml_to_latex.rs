//! Convert MathML from extracted HTML to LaTeX with Mathema.

use std::borrow::Cow;

use dom_query::Document;
use mathema::{convert, Format};

use crate::text::js_trim;

/// Converts the MathML in a document or fragment to LaTeX.
///
/// Returns `None` when the input has no MathML or conversion fails. A formula that
/// produces no visible LaTeX can return an empty string.
pub fn mathml_to_latex(mathml: &str) -> Option<String> {
    // Word exports can use the prefix without declaring it on the formula.
    let mathml = if mathml.contains("mml:") {
        Cow::Owned(mathml.replace("mml:", ""))
    } else {
        Cow::Borrowed(mathml)
    };
    let input = js_trim(&mathml);
    if !input.contains("<mfrac")
        && input.strip_prefix("<math").is_some_and(|suffix| {
            suffix.starts_with(['>', '/']) || suffix.starts_with(char::is_whitespace)
        })
    {
        if let Ok(latex) = convert(input, Format::MathML, Format::LaTeX) {
            return Some(js_trim(&latex).to_owned());
        }
    }

    // The HTML parser recovers malformed markup and separates multiple formulas,
    // which Mathema expects to receive as individual XML documents.
    let document = Document::from(input);
    // Mathema fills missing fraction slots with empty groups. An incomplete fraction
    // should instead let the caller fall back to the page's text.
    if document
        .select("math mfrac")
        .nodes()
        .iter()
        .any(|fraction| fraction.element_children().len() != 2)
    {
        return None;
    }
    let formulas = document.select("math");
    if formulas.nodes().is_empty() {
        return None;
    }
    let mut latex = String::new();
    for formula in formulas.nodes() {
        let converted = convert(&formula.html(), Format::MathML, Format::LaTeX).ok()?;
        latex.push_str(&converted);
    }
    Some(js_trim(&latex).to_owned())
}

#[cfg(test)]
mod tests {
    use super::mathml_to_latex;

    #[test]
    fn converts_a_mathml_fraction() {
        let mathml = "<math><mfrac><mi>x</mi><mn>2</mn></mfrac></math>";
        assert_eq!(mathml_to_latex(mathml).as_deref(), Some(r"\frac{x}{2}"));
    }

    #[test]
    fn accepts_unbound_word_prefixes() {
        let mathml = "<math><mml:mi>x</mml:mi></math>";
        assert_eq!(mathml_to_latex(mathml).as_deref(), Some("x"));
    }

    #[test]
    fn converts_each_formula_in_an_html_fragment() {
        let mathml = "<p><math><mi>x</mi></math><math><mi>y</mi></math></p>";
        assert_eq!(mathml_to_latex(mathml).as_deref(), Some("xy"));
    }

    #[test]
    fn requires_a_math_element() {
        assert_eq!(mathml_to_latex("<p>x</p>"), None);
        assert_eq!(mathml_to_latex("<mi>x</mi>"), None);
    }
}
