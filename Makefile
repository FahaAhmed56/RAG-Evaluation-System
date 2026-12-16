.PHONY: install test benchmark app check screenshots ablation

install:
	pip install -r requirements-dev.txt

test:
	python -m pytest

benchmark:
	python -m ragevals benchmark

app:
	python app/server.py

check:
	python -m ragevals check --min-ragas 0.85 --min-hit 0.95

ablation:
	python scripts/ablation_generator.py

screenshots:
	python scripts/screenshots.py --url http://127.0.0.1:5000
