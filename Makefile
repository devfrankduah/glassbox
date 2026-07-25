# One-command entry points for Glassbox.
#   make gradcheck   prove every hand-written gradient is correct
#   make demo        gradient-check + train + generate + write attention SVGs
#   make test        run the test suite
PY ?= python3

.PHONY: gradcheck demo test web
gradcheck:
	$(PY) -m glassbox.gradcheck
demo:
	$(PY) -m glassbox.demo
test:
	$(PY) -m pytest tests/ -q || $(PY) tests/test_glassbox.py
web:
	$(PY) -m glassbox.web
