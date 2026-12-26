.PHONY: crawl index evaluate benchmark test dev-backend dev-frontend build-frontend

crawl:
	python3 scripts/crawl.py --versions 3.11,3.12,3.13 --max-pages 55

index:
	python3 scripts/build_index.py

evaluate:
	python3 scripts/evaluate.py --k 5

benchmark:
	python3 scripts/benchmark.py

test:
	pytest -v

dev-backend:
	PYTHONPATH=src uvicorn docsearch.api.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

build-frontend:
	cd frontend && npm run build
