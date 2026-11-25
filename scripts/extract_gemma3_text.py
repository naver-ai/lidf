# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Extract the text-only Gemma3ForCausalLM teacher from multimodal google/gemma-3-4b-pt.

lidf.minitron_init / lidf.train expect config.num_hidden_layers and model.layers, which the
multimodal wrapper does not expose. Loading Gemma3ForCausalLM directly from the multimodal
checkpoint silently leaves the weights uninitialised (keys are prefixed), so the text-tower keys
are remapped explicitly and the result is verified by comparing logits with the multimodal model.

Usage:
    python scripts/extract_gemma3_text.py <OUTPUT_ROOT>/gemma3_4b_pt_text
"""
import os, sys, torch
from transformers import (AutoConfig, AutoTokenizer, AutoModelForCausalLM,
                          Gemma3ForCausalLM)

OUT = sys.argv[1]
SRC = "google/gemma-3-4b-pt"
dev = torch.device("cuda:0")

if os.path.exists(OUT):
    sys.exit(f"{OUT} already exists; remove it or choose another path")

tok = AutoTokenizer.from_pretrained(SRC)
ids = tok("The capital of France is Paris, and the capital of Germany is",
          return_tensors="pt")["input_ids"]

print("loading multimodal source...", flush=True)
mm = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.bfloat16, device_map={"": dev})
mm.eval()
print("  class:", type(mm).__name__, flush=True)
with torch.no_grad():
    ref = mm(input_ids=ids.to(dev)).logits[0, -1].float().cpu()
print("  ref top5:", tok.convert_ids_to_tokens(ref.topk(5).indices.tolist()), flush=True)

sd = mm.state_dict()
pref = None
for cand in ("model.language_model.", "language_model.model."):
    if any(k.startswith(cand) for k in sd):
        pref = cand
        break
assert pref, f"no text prefix found; sample keys: {list(sd)[:5]}"
print("  text prefix in state_dict:", pref, flush=True)

new = {}
for k, v in sd.items():
    if k.startswith(pref):
        new["model." + k[len(pref):]] = v
    elif k in ("lm_head.weight", "language_model.lm_head.weight"):
        new["lm_head.weight"] = v
print(f"  remapped {len(new)} tensors", flush=True)

cfg = AutoConfig.from_pretrained(SRC).text_config
del mm
torch.cuda.empty_cache()

txt = Gemma3ForCausalLM(cfg)
missing, unexpected = txt.load_state_dict(new, strict=False)
txt.tie_weights()
missing = [m for m in missing if m != "lm_head.weight"]
print(f"  load_state_dict -> missing(non-tied)={len(missing)} unexpected={len(unexpected)}", flush=True)
if missing[:5]:
    print("   missing sample:", missing[:5], flush=True)
if unexpected[:5]:
    print("   unexpected sample:", unexpected[:5], flush=True)
assert not missing and not unexpected, "key mismatch remains — aborting"

txt = txt.to(torch.bfloat16)
txt.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print("saved", flush=True)
del txt
torch.cuda.empty_cache()

# VERIFY: reload through the pipeline's own API and compare logits to the multimodal reference
r = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16, device_map={"": dev})
r.eval()
print("reload class:", type(r).__name__, "| layers:", len(r.model.layers),
      "| L:", r.config.num_hidden_layers, "| I:", r.config.intermediate_size, flush=True)
with torch.no_grad():
    got = r(input_ids=ids.to(dev)).logits[0, -1].float().cpu()
print("  got top5:", tok.convert_ids_to_tokens(got.topk(5).indices.tolist()), flush=True)
mad = (ref - got).abs().mean().item()
agree = (ref.topk(10).indices == got.topk(10).indices).all().item()
print(f"  mean |Δlogit| = {mad:.6f}   top10 identical = {agree}", flush=True)
assert mad < 0.05 and agree, f"VERIFICATION FAILED (mad={mad}, agree={agree})"
print("EXTRACT VERIFIED", flush=True)
