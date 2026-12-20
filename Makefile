test:
	python -m pytest -m 'not gpu'
gpu:
	cmake --preset gpu
	cmake --build build/gpu
	ctest --test-dir build/gpu --output-on-failure
docs:
	mkdocs build --strict
.PHONY: test gpu docs
