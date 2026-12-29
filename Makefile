all: src/ringpt src/ringkmc
src/%: src/%.cpp
	g++ -O3 -march=native -ffast-math $< -o $@
test: all
	python3 tests/test_stage4.py
