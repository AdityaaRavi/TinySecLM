# Add a dataset

## When and prerequisites

Use for a new public or internal dataset boundary. First obtain its schema, authoritative license/redistribution terms, version, URL, splits, IDs, labels, and duplicate risks. Stop and document uncertainty if licensing is unclear.

## Likely files

`packages/datasets/.../adapters/`, `registry.py`, `data/examples/`, adapter tests, and the README.

## Procedure

1. Verify license and redistribution rules; do not commit prohibited raw records.
2. Inspect source fields/splits and synthetic status.
3. Add a small adapter implementing the existing protocol.
4. Map every native label explicitly; reject unknowns.
5. Populate complete provenance and transformation history.
6. Generate deterministic canonical IDs from stable native identity.
7. Add a tiny license-safe fixture.
8. Test conversion, labels, invalid records, provenance, stable IDs, duplicates, and leakage.
9. Register the adapter explicitly; convert and validate it.
10. Update README commands/licensing and verify no test contamination.

## Commands

Run `uv run tinysec-data convert ...`, `validate`, and `stats`, then `make lint`, `make typecheck`, and the adapter tests.

## Common mistakes / done

Do not infer labels, invent provenance, reuse text across splits, hide skips, or require network in tests. Done means the fixture converts deterministically, validation passes, leakage tests fail when expected, and docs state redistribution limits.
