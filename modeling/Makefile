.PHONY: *

install:
	pip install -r requirements.txt

lint:
	flake8 src

format:
	black src

train:
	python -m src.train

convert:
	python -m src.convert

dvc-push:
	dvc push