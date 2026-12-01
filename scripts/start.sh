#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
# start.sh — Adaptive Pricing System Local Startup
# Usage:
#   ./scripts/start.sh              → Start all services (compose)
#   ./scripts/start.sh k8s          → Deploy to minikube
#   ./scripts/start.sh train        → Run model training then start
#   ./scripts/start.sh stop         → Stop all services
#   ./scripts/start.sh status       → Show service status
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

MODE="${1:-compose}"

print_banner() {
    echo -e "${CYAN}"
    echo "  ╔═══════════════════════════════════════════════════════════╗"
    echo "  ║         📱 Adaptive Pricing System v1.0.0                ║"
    echo "  ║         TFT · RL · Multi-Objective · XAI                 ║"
    echo "  ╚═══════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

check_deps() {
    echo -e "${BOLD}Checking dependencies...${NC}"
    local missing=()
    for cmd in docker python3 pip; do
        if ! command -v "$cmd" &>/dev/null; then
            missing+=("$cmd")
        else
            echo -e "  ${GREEN}✓${NC} $cmd $(${cmd} --version 2>&1 | head -1)"
        fi
    done
    if command -v docker compose &>/dev/null; then
        echo -e "  ${GREEN}✓${NC} docker compose"
    elif command -v docker-compose &>/dev/null; then
        echo -e "  ${GREEN}✓${NC} docker-compose"
    else
        missing+=("docker-compose")
    fi
    if [ ${#missing[@]} -gt 0 ]; then
        echo -e "${RED}❌ Missing: ${missing[*]}${NC}"
        exit 1
    fi
    echo -e "${GREEN}✅ All dependencies present${NC}\n"
}

setup_env() {
    if [ ! -f .env ]; then
        echo -e "${YELLOW}Creating .env from .env.example...${NC}"
        cat > .env << 'EOF'
DB_HOST=postgres
DB_PORT=5432
DB_NAME=adaptive_pricing
DB_USER=pricing_user
DB_PASSWORD=pricing_pass
REDIS_URL=redis://redis:6379/0
MODEL_DIR=/app/models
DATA_PATH=/app/data/iPhone14_256GB_DailyDataset.csv
API_BASE_URL=http://backend:8000
LOG_LEVEL=INFO
TRAIN_EPOCHS=50
EOF
        echo -e "${GREEN}✅ .env created${NC}"
    fi
    mkdir -p models data
    if [ ! -f "data/iPhone14_256GB_DailyDataset.csv" ]; then
        echo -e "${YELLOW}⚠️  Dataset not found at data/iPhone14_256GB_DailyDataset.csv${NC}"
        echo -e "   Please copy your dataset to the data/ directory"
    fi
}

compose_up() {
    echo -e "${BOLD}🐳 Starting Docker Compose stack...${NC}"
    COMPOSE_CMD="docker compose"
    command -v docker compose &>/dev/null || COMPOSE_CMD="docker-compose"

    $COMPOSE_CMD up -d --build postgres redis
    echo -e "${YELLOW}⏳ Waiting for PostgreSQL to be ready...${NC}"
    sleep 15

    $COMPOSE_CMD up -d --build backend
    echo -e "${YELLOW}⏳ Waiting for backend API...${NC}"
    sleep 20

    $COMPOSE_CMD up -d --build frontend prometheus grafana
    sleep 10

    echo -e "\n${GREEN}${BOLD}✅ All services started!${NC}"
    echo -e "\n${CYAN}══════════════════════════════════════${NC}"
    echo -e "${BOLD}  Service URLs:${NC}"
    echo -e "  📱 Streamlit UI:   ${CYAN}http://localhost:8501${NC}"
    echo -e "  🔌 FastAPI:        ${CYAN}http://localhost:8000${NC}"
    echo -e "  📖 API Docs:       ${CYAN}http://localhost:8000/docs${NC}"
    echo -e "  📊 Prometheus:     ${CYAN}http://localhost:9090${NC}"
    echo -e "  📈 Grafana:        ${CYAN}http://localhost:3000${NC} (admin/admin123)"
    echo -e "  🗄️  PostgreSQL:     ${CYAN}localhost:5432${NC}"
    echo -e "${CYAN}══════════════════════════════════════${NC}\n"

    echo -e "${BOLD}View logs:${NC}"
    echo -e "  docker compose logs -f backend"
    echo -e "  docker compose logs -f frontend"
}

train_models() {
    echo -e "${BOLD}🧠 Running ML model training...${NC}"
    COMPOSE_CMD="docker compose"
    command -v docker compose &>/dev/null || COMPOSE_CMD="docker-compose"
    $COMPOSE_CMD --profile training run --rm trainer
    echo -e "${GREEN}✅ Training complete${NC}"
}

deploy_k8s() {
    echo -e "${BOLD}☸️  Deploying to Kubernetes (minikube)...${NC}"
    if ! command -v kubectl &>/dev/null; then
        echo -e "${RED}❌ kubectl not found${NC}"; exit 1
    fi
    if ! command -v minikube &>/dev/null; then
        echo -e "${RED}❌ minikube not found${NC}"; exit 1
    fi

    echo -e "  Starting minikube..."
    minikube start --cpus=4 --memory=8192 --driver=docker 2>/dev/null || true

    echo -e "  Enabling ingress addon..."
    minikube addons enable ingress 2>/dev/null || true

    echo -e "  Building images inside minikube..."
    eval $(minikube docker-env)
    docker build -f infrastructure/docker/Dockerfile.backend \
        -t adaptive-pricing/backend:latest .
    docker build -f infrastructure/docker/Dockerfile.frontend \
        -t adaptive-pricing/frontend:latest .

    echo -e "  Applying manifests..."
    kubectl apply -f infrastructure/kubernetes/01-namespace-db.yaml
    sleep 5
    kubectl apply -f infrastructure/kubernetes/02-backend-frontend.yaml
    kubectl apply -f infrastructure/kubernetes/03-monitoring-jobs.yaml

    echo -e "  Waiting for rollout..."
    kubectl rollout status deployment/postgres  -n adaptive-pricing --timeout=120s || true
    kubectl rollout status deployment/backend   -n adaptive-pricing --timeout=180s || true
    kubectl rollout status deployment/frontend  -n adaptive-pricing --timeout=120s || true

    MINIKUBE_IP=$(minikube ip)
    echo -e "\n${GREEN}${BOLD}✅ Kubernetes deployment complete!${NC}"
    echo -e "\n${CYAN}══════════════════════════════════════${NC}"
    echo -e "${BOLD}  Access URLs (add to /etc/hosts):${NC}"
    echo -e "  ${MINIKUBE_IP}  pricing.local"
    echo -e "\n  📱 Streamlit:  ${CYAN}http://${MINIKUBE_IP}:30501${NC}"
    echo -e "  📊 Prometheus: ${CYAN}http://${MINIKUBE_IP}:30090${NC}"
    echo -e "  📈 Grafana:    ${CYAN}http://${MINIKUBE_IP}:30300${NC}"
    echo -e "${CYAN}══════════════════════════════════════${NC}\n"
}

compose_down() {
    echo -e "${BOLD}🛑 Stopping all services...${NC}"
    COMPOSE_CMD="docker compose"
    command -v docker compose &>/dev/null || COMPOSE_CMD="docker-compose"
    $COMPOSE_CMD down -v --remove-orphans
    echo -e "${GREEN}✅ All services stopped${NC}"
}

show_status() {
    echo -e "${BOLD}📊 Service Status${NC}"
    COMPOSE_CMD="docker compose"
    command -v docker compose &>/dev/null || COMPOSE_CMD="docker-compose"
    $COMPOSE_CMD ps
    echo -e "\n${BOLD}Health Checks:${NC}"
    for svc in "http://localhost:8000/health" "http://localhost:8501/_stcore/health" "http://localhost:9090/-/healthy"; do
        if curl -sf "$svc" &>/dev/null; then
            echo -e "  ${GREEN}✅${NC} $svc"
        else
            echo -e "  ${RED}❌${NC} $svc"
        fi
    done
}

# ── Main ──────────────────────────────────────────────────────────────────────
print_banner
check_deps
setup_env

case "$MODE" in
    compose)   compose_up ;;
    train)     train_models && compose_up ;;
    k8s)       deploy_k8s ;;
    stop|down) compose_down ;;
    status)    show_status ;;
    *)
        echo -e "${RED}Unknown mode: $MODE${NC}"
        echo "Usage: $0 [compose|train|k8s|stop|status]"
        exit 1
        ;;
esac
