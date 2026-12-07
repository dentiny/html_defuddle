# html_defuddle

A Rust port of [Defuddle](https://github.com/kepano/defuddle) for extracting the main content of an HTML document. It accepts decoded HTML and an optional page URL and returns simplified HTML.

## Use from Rust

Add the crate as a path dependency in a local checkout:

```toml
[dependencies]
defuddle_rust = { path = "../html_defuddle/defuddle_rust" }
```

```rust
let html = "<html><body><article><p>Example article text.</p></article></body></html>";
let url = Some("https://example.com/article");
let content = defuddle_rust::parse(html, url);
let (content, report) = defuddle_rust::core::parse_reported(html, url);
```

The optional URL is the base for resolving relative links. The reported variant also returns details about the extraction pass and the selected content root.

## Tests

```sh
cargo test --manifest-path defuddle_rust/Cargo.toml --locked
```

The checked-in HTML fixtures come from upstream Defuddle. Their notice and MIT license are in [tests/fixtures/defuddle](tests/fixtures/defuddle). The vendored html5ever patch and its notices are in [defuddle_rust/vendor](defuddle_rust/vendor).
