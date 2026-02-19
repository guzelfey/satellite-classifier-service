.PHONY: install test lint run docker-build

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/

lint:
	flake8 app/

run:
	uvicorn app.api:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -t planet-service .

docker-run:
	docker run -p 8000:8000 planet-service

dvc-pull:
	dvc pull