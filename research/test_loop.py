# 測定係 v6 の動作確認: にせの llama-server で、ゲームで中断→やり直し、stop.txt で終わり、起動待ちの長さ、を確かめる
import os,sys,time,types,json,threading,shutil
from pathlib import Path
T=Path('/home/claude/v6/t/r');shutil.rmtree(T,ignore_errors=True);(T/'loop').mkdir(parents=True);F=T/'glimmer'/'llama-fast';F.mkdir(parents=True)
os.environ.update(GLIMMER_ROOT=str(T),RETUNE_ROOT=str(T),REST_FAKE=str(T/'game'),PATH=str(T)+':'+os.environ['PATH'])
srv=F/'llama-server';srv.write_text('''#!/usr/bin/env python3
import sys,time,json
from http.server import *
port=int(sys.argv[sys.argv.index('--port')+1])
class H(BaseHTTPRequestHandler):
  def log_message(s,*a):pass
  def do_GET(s):s.send_response(200);s.end_headers();s.wfile.write(b'{}')
  def do_POST(s):
    n=json.loads(s.rfile.read(int(s.headers['Content-Length'])));time.sleep(1.5 if n['max_tokens']>8 else .1)
    b=json.dumps({'timings':{'predicted_per_second':12.3},'choices':[{'message':{'content':'x'}}]}).encode();s.send_response(200);s.send_header('Content-Length',str(len(b)));s.end_headers();s.wfile.write(b)
time.sleep(.5);HTTPServer(('127.0.0.1',port),H).serve_forever()
''');srv.chmod(0o755);(T/'nvidia-smi').write_text('#!/bin/sh\necho 1\n');(T/'nvidia-smi').chmod(0o755)
sys.path.insert(0,'/home/claude/v6');import glimmer_fast as gf
k=types.ModuleType('glimmer_kernel');k.OFFICIAL=T;k.FAST=F;k.MODELS={'V110':T/'m.gguf'};k.B={'t':14,'gpu':41};k.NG={'ngram':[8,2,16]}
def post(base,prompt,n):
  import urllib.request
  q=urllib.request.Request(base+'/v1/chat/completions',json.dumps({'max_tokens':n}).encode(),{'Content-Type':'application/json'})
  with urllib.request.urlopen(q,timeout=20) as r:return json.load(r)['timings']
gf.post=post;sys.modules['glimmer_kernel']=k
import glimmer_rest as rest,glimmer_loop as gl
rest.wait.__defaults__=(2,.2);rest.watch.__defaults__=(.2,3)
W=[];_t=gf.trial;gf.trial=lambda c,l:(W.append(gf.WAIT),_t(c,l))[1]
J=lambda n,**k:(T/'loop'/f'job-{n}.json').write_text(json.dumps({'kind':'speed','name':f'測定{n}',**k}))
J(1);J(2,ask=['a','b','c']);J(3,model='IQ3');J(4)
G=T/'game';at=lambda s,f:threading.Timer(s,f).start()
at(2,lambda:G.write_text(''));at(3.5,G.unlink);at(18,lambda:rest.STOP.write_text(''))
t0=time.time();gl.main();print('終わり %.0f秒'%(time.time()-t0));print('起動を待つ秒数',W)
for i in range(1,5):
  r=T/'loop'/f'result-{i}.json';print(i,json.loads(r.read_text())['ok'] if r.exists() else '結果なし',len(json.loads(r.read_text())['answers']) if r.exists() else '')
