.PHONY: help setup train test test-unit test-integration lint build up down logs status smoke k8s-deploy clean

help:
	@echo "Adaptive Pricing System — Available Commands"
	@echo "============================================="
	@echo "  make setup          Create venv and install dependencies"
	@echo "  make train          Train all ML models locally"
	@echo "  make test           Run all tests with coverage"
	@echo "  make test-unit      Run unit tests only"
	@echo "  make test-integration Run integration tests"
	@echo "  make lint           Run flake8 linter"
	@echo "  make build          Build Docker images"
	@echo "  make up             Start all services (Docker Compose)"
	@echo "  make down           Stop all services"
	@echo "  make logs           Tail logs from all services"
	@echo "  make status         Show service status and health"
	@echo "  make smoke          Post-deployment smoke tests"
	@echo "  make validate       Validate trained model performance"
	@echo "  make k8s-deploy     Deploy to minikube"
	@echo "  make clean          Remove generated files"

VENV := .venv
PYTEST := $(VENV)/bin/pytest
DC := docker compose

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.backend.txt
	$(VENV)/bin/pip install -r requirements.frontend.txt
	$(VENV)/bin/pip install pytest pytest-cov flake8 black bandit
	@echo "Setup complete. Run: source $(VENV)/bin/activate"

train:
	$(VENV)/bin/python -m backend.ml.train

validate:
	$(VENV)/bin/python scripts/validate_model.py

test:
	$(PYTEST) tests/ --cov=backend --cov-report=html:htmlcov -v

test-unit:
	$(PYTEST) tests/unit/ -v --tb=short

test-integration:
	$(PYTEST) tests/integration/ -v --tb=short

smoke:
	$(VENV)/bin/python scripts/smoke_test.py

lint:
	$(VENV)/bin/flake8 backend/ frontend/ --max-line-length=120 --exclude=__pycache__,.venv

build:
	$(DC) build

up:
	$(DC) up -d --build
	@echo "Streamlit:  http://localhost:8501"
	@echo "API:        http://localhost:8000"
	@echo "API Docs:   http://localhost:8000/docs"
	@echo "Grafana:    http://localhost:3000"
	@echo "Prometheus: http://localhost:9090"

down:
	$(DC) down -v --remove-orphans

logs:
	$(DC) logs -f

status:
	$(DC) ps

k8s-deploy:
	./scripts/start.sh k8s

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf htmlcov/ .coverage coverage.xml .pytest_cache/
