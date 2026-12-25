#!/usr/bin/env python3
"""Build a conservative copy of the shareable archive (original is never modified).

    python3 -I scripts/build_clean_archive.py <original.zip> <new.zip>

Drops ``state/cache_language_core.json`` (redundant third-party SmolTalk text, part of it
Llama-generated), keeps everything else byte-for-byte, and adds SHARING_NOTES.md.
"""
import hashlib
import sys
import zipfile

src, dst = sys.argv[1], sys.argv[2]
DROP = {"state/cache_language_core.json"}
NOTES = """# Sharing notes for this archive (added by the audit; not part of the original run)

Status: PILOT, smoke scale. 24 dev questions, 1 epoch, 109 verified teacher trajectories, 0 Fino1 rows used.
Not a validated research result. The sealed FinQA test split was never evaluated.

Contents are free of gated Fino1 text (no Fino1 example entered training; the Fino1 ledger holds row indices
and reasons only; two files mention Fino1's column *names* as schema metadata).
Removed from the original archive: state/cache_language_core.json (third-party SmolTalk conversations).

Licensing before you redistribute the adapter (train/adapter_final):
- Base model Qwen/Qwen2.5-1.5B-Instruct: Apache-2.0.
- Training data included SmolTalk smol-magpie-ultra (generated with Llama-3.1-405B-Instruct); the Llama 3.1 licence
  may require a 'Llama' name prefix for models trained on its outputs. Verify before publishing.
- Teacher trajectories were produced by openai/gpt-oss-120b through a third-party API; check that provider's terms.
- FinQA data: CC-BY-4.0 (attribute Chen et al., 2021).
"""
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    kept = dropped = 0
    for info in zin.infolist():
        if info.is_dir():
            continue
        if info.filename in DROP:
            dropped += 1
            continue
        zout.writestr(info.filename, zin.read(info.filename))
        kept += 1
    zout.writestr("SHARING_NOTES.md", NOTES)
digest = hashlib.sha256(open(dst, "rb").read()).hexdigest()
print("kept", kept, "dropped", dropped, "sha256", digest)
