PYTHON ?= python
CONFIG ?= configs/full.yaml

.PHONY: data train eval report all clean

data:
	$(PYTHON) -m so_duplicate_retrieval_lab.pipelines.data --config $(CONFIG)

train: data
	$(PYTHON) -m so_duplicate_retrieval_lab.pipelines.train --config $(CONFIG)

eval: train
	$(PYTHON) -m so_duplicate_retrieval_lab.pipelines.eval --config $(CONFIG)

report: eval
	$(PYTHON) -m so_duplicate_retrieval_lab.pipelines.report --config $(CONFIG)

all: report

clean:
	rm -rf artifacts data/processed .tmp
