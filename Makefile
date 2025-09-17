# Makefile
.PHONY: setup data train run ui test clean

setup:
	python -m venv venv
	./venv/bin/pip install -r requirements.txt

data:
	./venv/bin/python -c "from src.data import download_data; download_data(['AAPL','MSFT','TSLA','^NSEI','TCS.NS','RELIANCE.NS'])"

train:
	./venv/bin/python src/train.py --horizons 1 3 5 7 14 30

run:
	./venv/bin/python -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

ui:
	cd ui && npm install && npm run dev

test:
	./venv/bin/pytest tests/

clean:
	rm -rf venv
	rm -rf __pycache__
	rm -rf .pytest_cache