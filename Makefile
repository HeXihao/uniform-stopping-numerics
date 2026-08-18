.PHONY: run check clean

run:
	python src/uniform_stopping_experiment.py

check:
	python -m py_compile src/uniform_stopping_experiment.py

clean:
	rm -rf outputs src/__pycache__
