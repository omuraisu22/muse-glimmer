@echo off
setlocal
set F=C:\MuseWorkspace\glimmer\llama-20
if not exist "%F%\tag.txt" for %%f in (C:\MuseWorkspace\glimmer\llama-fast\*) do if not exist "%F%\%%~nxf" (mklink /H "%F%\%%~nxf" "%%f" >nul || copy "%%f" "%F%\" >nul)
set GGML_CPU_TILED_MM=0
set MUSE_FFN=%F%\muse-ffn.bin
set MUSE_FFN_KEEP=4g1.0c
set MUSE_OUT=%F%\muse-out.bin
chcp 65001 >nul
echo Open http://127.0.0.1:8080  (close this window to stop)
start "" /min cmd /c "timeout /t 20 /nobreak >nul & start http://127.0.0.1:8080"
C:\MuseWorkspace\glimmer\llama-20\llama-server.exe -m D:\MuseWorkspace\glimmer-old\to-hdd-1229\glimmer\Muse-Glimmer-1.5-30B-MIX-V110.gguf -c 16384 -np 1 -fa on --jinja --fit off -cram 256 --prio 2 -t 14 -ub 64 -lm mmap --log-file C:\MuseWorkspace\glimmer\use-20.log --host 127.0.0.1 --port 8080 --temp 1.0 --top-p 0.95 --top-k 64 --chat-template-kwargs "{\"reasoning_strength\": \"low\", \"reasoning_effort\": \"low\"}" -ctk q8_0 -ctv q8_0 -ngl 99 -ncffn 11 -ot \boutput\.weight=CPU --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 16 --spec-type ngram-mod,ngram-cache -lcd C:\MuseWorkspace\glimmer\llama-20\phrases.bin --poll 100
pause
