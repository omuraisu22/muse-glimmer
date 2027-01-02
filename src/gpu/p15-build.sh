export PATH=/home/claude/nv/tk/bin:$PATH
nvcc -arch=sm_89 -O3 -std=c++17 -cubin -I/home/claude/nv/tr/stub -I/home/claude/tr3 -I/home/claude/tr3/src -I/home/claude/lc/ggml/include -I/home/claude/lc/ggml/src -I/home/claude/llama_cpp_python-0.3.38/vendor/llama.cpp/ggml/src "$@" 2>&1 | grep -v -i warning | head -20
