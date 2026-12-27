.DEFAULT_GOAL := help
.PHONY: help run dev db env stop import backfill alpha test backup

PYTHON   ?= python3
BIN      := .venv/bin
APP_PORT ?= $(or $(shell sed -n 's/^APP_PORT=//p' .env 2>/dev/null),8000)
UVICORN  := $(BIN)/uvicorn tradingagents.api.main:app --host 127.0.0.1 --port $(APP_PORT)

IDEA       ?=
ITERATIONS ?= 3
export IDEA

help: ## Liệt kê các lệnh
	@grep -hE '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

run: db ## Chạy toàn bộ hệ thống (database + web app)
	@echo "→ http://localhost:$(APP_PORT)  (Ctrl+C để dừng)"
	@exec $(UVICORN)

dev: db ## Như run, tự nạp lại khi sửa code
	@exec $(UVICORN) --reload --reload-dir tradingagents

db: env .venv/.installed ## Chỉ bật database và đợi sẵn sàng
	@docker compose up -d --wait db
	@# Mật khẩu trong .env luôn là chuẩn, kể cả khi volume đã được tạo với mật khẩu khác
	@echo "ALTER ROLE :\"user\" PASSWORD :'pass'" | docker compose exec -T db sh -c \
	  'psql -qX -v ON_ERROR_STOP=1 -v user="$$POSTGRES_USER" -v pass="$$POSTGRES_PASSWORD" -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

stop: ## Dừng database (giữ nguyên dữ liệu)
	@docker compose stop

import: db ## Nạp dữ liệu từ data/ vào database
	@$(BIN)/python -m tradingagents.cli.import_data

backfill: db ## Nạp thêm lịch sử giá từ 2011 cho Alpha-GPT
	@$(BIN)/python -m tradingagents.cli.backfill_prices

alpha: db ## Chạy Alpha-GPT: make alpha IDEA="..." ITERATIONS=5
	@$(BIN)/python -m tradingagents.cli.run_alpha --idea "$$IDEA" --iterations $(ITERATIONS)

test: db ## Chạy test
	@$(BIN)/python -m pytest -q

backup: db ## Sao lưu database vào data/backups/
	@mkdir -p data/backups
	@f=data/backups/db_$$(date +%Y%m%d_%H%M%S).dump; \
	if docker compose exec -T db sh -c 'pg_dump -U "$$POSTGRES_USER" -Fc "$$POSTGRES_DB"' > $$f; \
	then echo "Đã lưu $$f"; else echo "Sao lưu thất bại, bỏ file $$f"; exit 1; fi

# Tạo .env nếu chưa có và tự sinh POSTGRES_PASSWORD nếu còn trống
env:
	@created=; \
	if [ ! -f .env ]; then cp .env.example .env && chmod 600 .env && created=1; fi; \
	if ! grep -q '^POSTGRES_PASSWORD=.' .env; then \
	  pass=$$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n'); \
	  if grep -q '^POSTGRES_PASSWORD=' .env; then sed -i "s/^POSTGRES_PASSWORD=.*/POSTGRES_PASSWORD=$$pass/" .env; \
	  else printf '\n# PostgreSQL (tự sinh)\nPOSTGRES_PASSWORD=%s\n' "$$pass" >> .env; fi; \
	  echo "Đã sinh mật khẩu PostgreSQL và lưu vào .env"; \
	fi; \
	if [ -n "$$created" ]; then echo "Đã tạo .env. Hãy điền ít nhất một API key LLM rồi chạy lại."; exit 1; fi

.venv/.installed: requirements.txt
	@test -x $(BIN)/python || $(PYTHON) -m venv .venv
	$(BIN)/python -m pip install -q -r requirements.txt
	@touch $@
