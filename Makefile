.PHONY: setup register-data validate train evaluate build-bundle app test quality

setup:
	uv sync

register-data:
	uv run python scripts/register_raw_data.py

validate:
	uv run python -m financialguard.pipeline validate

train:
	uv run python -m financialguard.pipeline train

evaluate:
	uv run python -m financialguard.pipeline evaluate

build-bundle:
	uv run python scripts/build_demo_bundle.py

app:
	uv run streamlit run app/Home.py

test:
	uv run pytest -q

quality:
	uv run ruff check src app tests
