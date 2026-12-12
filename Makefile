.PHONY: up down db test lint check app

up:
	docker compose up -d

down:
	docker compose down

db:
	python scripts/bootstrap_db.py

test:
	pytest tests/

lint:
	ruff check src/ app/ tests/
	black --check src/ app/ tests/

check: lint test

app:
	streamlit run app/Home.py

