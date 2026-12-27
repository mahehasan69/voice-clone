import sys
p = "/opt/conda/envs/indicf5/lib/python3.10/site-packages/f5_tts/infer/utils_infer.py"
s = open(p).read()

old = "        vocoder = Vocos.from_hparams(config_path)"
new = "        with torch.device(\"cpu\"):\n            vocoder = Vocos.from_hparams(config_path)"

if new in s:
    print("already patched")
elif old in s:
    open(p, "w").write(s.replace(old, new, 1))
    print("PATCHED OK")
else:
    print("PATTERN NOT FOUND", file=sys.stderr)
    sys.exit(1)
