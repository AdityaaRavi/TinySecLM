UV := $(shell command -v uv 2>/dev/null || echo "$(CURDIR)/.tools/uv")
PNPM := corepack pnpm

.PHONY: bootstrap format lint typecheck test test-e2e validate demo ci clean

bootstrap:
	./scripts/bootstrap.sh

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .
	$(PNPM) format

lint:
	$(UV) run ruff format --check .
	$(UV) run ruff check .
	$(PNPM) format:check
	$(PNPM) lint

typecheck:
	$(UV) run mypy
	$(PNPM) typecheck

test:
	$(UV) run pytest
	$(PNPM) test

test-e2e:
	$(UV) run pytest tests/test_offline_e2e.py -v

validate:
	./scripts/verify_repo.sh

demo:
	./scripts/run_demo.sh

ci: lint typecheck test validate

clean:
	$(UV) cache clean

