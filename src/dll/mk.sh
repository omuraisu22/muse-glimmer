set -e
cd /home/claude/lc/ggml/src
S=$(sed -n '/list (APPEND GGML_CPU_SOURCES/,/)/p' ggml-cpu/CMakeLists.txt | grep -oE 'ggml-cpu/[^ ]+\.(c|cpp)' | grep -v arch/; ls ggml-cpu/muse_kernel.c ggml-cpu/llamafile/sgemm.cpp ggml-cpu/arch/x86/*.c ggml-cpu/arch/x86/*.cpp)
F="-target x86_64-windows-gnu -O3 -DNDEBUG -fno-sanitize=all -msse4.2 -mavx -mf16c -mfma -mavx2 -mbmi2 -mavxvnni -DGGML_SSE42 -DGGML_AVX -DGGML_F16C -DGGML_FMA -DGGML_AVX2 -DGGML_BMI2 -DGGML_AVX_VNNI -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_LLAMAFILE -DGGML_USE_CPU_REPACK -DGGML_USE_OPENMP -fopenmp=libomp -D_WIN32_WINNT=0x0A00 -DGGML_VERSION=\"1.3.0\" -DGGML_COMMIT=\"b13565-muse\" -I. -I../include -Iggml-cpu -I/home/claude/k/inc -Wno-everything"
export F
echo $S | tr ' ' '\n' | sort -u | xargs -P2 -I{} sh -c 'f={}; o=/home/claude/k/o/$(echo $f|tr / _).o; [ $o -nt $f ] && [ $o -nt ggml-cpu/muse_gemm.h ] && [ $o -nt ggml-cpu/muse_iq2.h ] && [ $o -nt ggml-cpu/muse_ffn.h ] && exit 0; case $f in *.cpp) python3 -m ziglang c++ $F -std=c++17 -c $f -o $o;; *) python3 -m ziglang cc $F -std=gnu11 -c $f -o $o;; esac || echo FAIL $f'
python3 -m ziglang c++ -target x86_64-windows-gnu -shared -O3 -s -o /home/claude/k/ggml-cpu-alderlake.dll /home/claude/k/o/*.o /home/claude/k/libggml-base.dll.a /home/claude/k/liblibomp.dll.a -ladvapi32
ls -l /home/claude/k/*.dll
