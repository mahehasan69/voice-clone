import sys
p = "/opt/conda/envs/indicf5/lib/python3.10/site-packages/vocos/feature_extractors.py"
s = open(p).read()

old = """        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            center=padding == "center",
            power=1,
        )"""

new = """        with torch.device("cpu"):
            self.mel_spec = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                center=padding == "center",
                power=1,
            )"""

if new in s:
    print("already patched")
elif old in s:
    open(p, "w").write(s.replace(old, new))
    print("PATCHED OK")
else:
    print("PATTERN NOT FOUND", file=sys.stderr)
    sys.exit(1)
