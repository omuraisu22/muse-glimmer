@echo off
setlocal
set F=C:\MuseWorkspace\glimmer\llama-20
set T=C:\MuseWorkspace\glimmer\llama-tr
set GGML_CPU_TILED_MM=0
set MUSE_FFN=%F%\muse-ffn.bin
set MUSE_FFN_KEEP=4g1.0cr
set MUSE_FFN_FIX=%T%\v141.fix
set MUSE_TR=%T%\tr3-run.cubin
set MUSE_OUT=%F%\muse-out.bin
chcp 65001 >nul
echo Open http://127.0.0.1:8080  (close this window to stop)
start "" /min cmd /c "timeout /t 20 /nobreak >nul & start http://127.0.0.1:8080"
%T%\muse-server.exe -m C:\MuseWorkspace\glimmer\Muse-Glimmer-1.5-30B-TR-V141.gguf -c 16384 -np 1 -fa on --jinja --fit off -cram 256 --prio 2 -t 14 -ub 64 -lm mmap --log-file C:\MuseWorkspace\glimmer\use-v141-d2.log --host 127.0.0.1 --port 8080 --path C:\MuseWorkspace\glimmer\muse-ui --temp 1.0 --top-p 0.95 --top-k 64 --chat-template-kwargs "{\"reasoning_strength\": \"low\", \"reasoning_effort\": \"low\"}" -ctk q8_0 -ctv q8_0 -ngl 99 -ncffn 11 -ot \boutput\.weight=CPU --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 16 --spec-type ngram-mod,ngram-cache,draft-eagle3 --model-draft C:\MuseWorkspace\glimmer\draft-d2.gguf -ngld 0 --spec-draft-n-max 2 --spec-draft-p-min 0.5 -lcd %F%\phrases.bin --poll 100
pause
