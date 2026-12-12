.PHONY: up build test shell gpu

up:
	docker compose up --build

build:
	docker compose build

test:
	docker compose run --rm amta pytest

shell:
	docker compose run --rm amta bash

gpu:
	docker compose run --rm amta python -c "import torch; print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
