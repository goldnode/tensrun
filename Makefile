# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt     the code is formatted with rustfmt
#   ascii    comments and Markdown hold ASCII characters only (COMMENTING.md)
#   readme   the README's install commands name this version
#   clippy  clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   doc     the API docs build, with no broken links and no missing docs
#   test    unit, integration and doc tests pass

.PHONY: check fmt ascii readme clippy doc test

check: fmt ascii readme clippy doc test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' '*.cu' '*.cuh' '*.js' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.py' '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

# The README's download links carry the version: every one must be Cargo.toml's.
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
readme:
	@! grep -noE '(download/v|tensrun-)[0-9]+\.[0-9]+\.[0-9]+' README.md | grep -vE '(v|-)$(subst .,\.,$(VERSION))$$'

# clippy and test run twice: as built by default (with NVIDIA GPU support) and without it; on a Mac a third time, as
# the macOS download is built: with Apple GPU support (Metal) and without NVIDIA's.
METAL := $(if $(filter Darwin,$(shell uname -s)),1,)

clippy:
	cargo clippy --all-targets -- -D warnings
	cargo clippy --all-targets --no-default-features -- -D warnings
	$(if $(METAL),cargo clippy --all-targets --no-default-features --features metal -- -D warnings)

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features

test:
	cargo test
	cargo test --no-default-features
	$(if $(METAL),cargo test --no-default-features --features metal)
