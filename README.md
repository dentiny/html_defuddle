# html_defuddle

A Rust port of [Defuddle](https://github.com/kepano/defuddle) for extracting the main content of an HTML document. It accepts decoded HTML and an optional page URL and returns simplified HTML.

## Python

Build and install the extension from a checkout with Python 3.10 or later and a Rust toolchain.

```sh
python -m pip install ./defuddle_rust
```

```python
import defuddle_rust

content = defuddle_rust.parse(raw_html, url="https://example.com/article")
content, report = defuddle_rust.parse_reported(raw_html, url="https://example.com/article")
```

The optional URL is the base for resolving relative links. The reported variant also returns details about the extraction pass and the selected content root. The Python module keeps the name `defuddle_rust` so existing callers can use the standalone build.

## Rust

The crate lives in `defuddle_rust/` and exposes both a Rust library and a PyO3 extension. Run the Rust tests with the extension-module feature disabled so the native test executable can link Python.

```sh
cargo test --manifest-path defuddle_rust/Cargo.toml --locked --no-default-features
```

The checked-in HTML fixtures come from upstream Defuddle. Their notice and MIT license are in [tests/fixtures/defuddle](tests/fixtures/defuddle). The vendored html5ever patch and its notices are in [defuddle_rust/vendor](defuddle_rust/vendor).
