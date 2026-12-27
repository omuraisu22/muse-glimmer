import importlib.util,os
os.environ['GG']='/home/claude/dl/q8.gguf'
_s=importlib.util.spec_from_file_location('run8','/home/claude/sp/run.py');run8=importlib.util.module_from_spec(_s);_s.loader.exec_module(run8)
