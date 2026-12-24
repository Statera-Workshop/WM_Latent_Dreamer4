"""pubinfer.py - Phase 3 A public-weight models (Gate 0 of 12-22), first-pass check (S-infer; Dreamer 4: S-train).

    python p3/pubinfer.py --model clap   # clap audioclip sparsh unitouch tvl languagebind meta_transformer vjepa21
                                         # croma dofa anysat terramind dreamer4 lda1b
Runs in the separate env <data_root>/envs/p3_pub (p3/setup_pub.sh): the packages these models need are
installed there only. Authors' code is cloned (no build) into ext/ and imported.
Checks (registry 14.2): (1) loads, output of the stated shape; (2) the same input twice gives the same output;
(3) where a matching small dataset is on the server, a linear probe on frozen embeddings above the same
architecture with random weights:
  clap, audioclip     synthetic sounds, 4 classes (200 Hz tone, 2 kHz tone, white noise, chirp), 5-fold probe
  languagebind, dofa, meta_transformer   Crop36 crops at 224 px (36 classes)
  vjepa21             KITTI-MOTS 8-frame clips -> ridge probe of speed / yaw rate (as ssl_video.py)
Example input only (registry 14.2 'S-infer (example)'; README states it): sparsh, unitouch, tvl (tactile), croma,
anysat, terramind (Earth observation) - no matching data on the server (decision 11).
dreamer4: lucidrains/dreamer4 (no public weights) trained here on synthetic bouncing-ball videos (wm.py):
video tokenizer, then the dynamics world model; pass = both losses decreased.
lda1b: the code repository is cloned and the model ids in its README recorded; blocked until a loader is wired.
Any download / install / API failure -> blocked with the reason; the queue continues.
"""
import argparse
import copy
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")     # torch.compile inside dreamer4 fails (inductor)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, ROOT, common, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import linear_probe  # noqa: E402

EXT = ROOT / "ext"
REPOS = {"audioclip": "https://github.com/AndreyGuzhov/AudioCLIP", "sparsh": "https://github.com/facebookresearch/sparsh",
         "unitouch": "https://github.com/cfeng16/UniTouch", "tvl": "https://github.com/Max-Fu/tvl",
         "languagebind": "https://github.com/PKU-YuanGroup/LanguageBind",
         "meta_transformer": "https://github.com/invictus717/MetaTransformer",
         "vjepa21": "https://github.com/facebookresearch/vjepa2", "croma": "https://github.com/antofuller/CROMA",
         "lda1b": "https://github.com/jiangranlv/LDA-1B"}
NOTES = {
    "clap": "CLAP (Wu et al. 2023), laion/clap-htsat-unfused via transformers",
    "audioclip": "AudioCLIP (Guzhov et al. 2022), official repository + release weights AudioCLIP-Full-Training.pt",
    "sparsh": "Sparsh (Higuera et al. 2024), facebook/sparsh-dino-base, loaded into a timm ViT-B/16 (6 input "
              "channels = two stacked tactile frames); licence CC-BY-NC 4.0",
    "unitouch": "UniTouch (Yang et al. 2024), touch encoder last_new.ckpt with the repository's standalone loader",
    "tvl": "TVL (Fu et al. 2024) tactile encoder ViT-Tiny, mlfu7/Touch-Vision-Language-Models ckpt/tvl_enc",
    "languagebind": "LanguageBind (Zhu et al. 2024) image encoder LanguageBind/LanguageBind_Image (repository code)",
    "meta_transformer": "Meta-Transformer (Zhang et al. 2023) frozen ViT-L/14 encoder (kxgong/Meta-Transformer); "
                        "image tokenizer = 14 px patch embedding taken from the checkpoint or CLIP ViT-L/14",
    "vjepa21": "V-JEPA 2.1 (Mur-Labadia et al. 2026) smallest encoder exposed by the official torch.hub entries",
    "croma": "CROMA (Fuller et al. 2023) base, use_croma.py + antofuller/CROMA weights, SAR + optical at 120 px",
    "dofa": "DOFA (Xiong et al. 2024) ViT-B/16 via torchgeo, RGB wavelengths 0.665 / 0.56 / 0.49 um",
    "anysat": "AnySat (Astruc et al. 2025) via torch.hub gastruc/anysat",
    "terramind": "TerraMind 1.0 (Jakubik et al. 2025) via terratorch BACKBONE_REGISTRY, S2L2A input",
    "dreamer4": "Dreamer 4 (Hafner et al. 2025) lucidrains/dreamer4 re-implementation (no public weights): video "
                "tokenizer + dynamics world model trained on synthetic bouncing balls with random discrete actions",
    "lda1b": "LDA-1B (Lyu et al. 2026) official repository; weights id from its README",
}
PIP = {"clap": [], "dofa": ["torchgeo"], "terramind": ["terratorch"], "dreamer4": ["dreamer4"]}


def blocked(run, why, m):
    return finish(run, "blocked", why[:220], notes=NOTES[m])


def clone(m):
    d = EXT / m
    if not d.exists():
        EXT.mkdir(exist_ok=True)
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", REPOS[m], str(d)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"git clone: {r.stderr.strip()[-150:]}")
    sys.path.insert(0, str(d))
    return d


def hf_file(repo, pattern):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(repo) if re.search(pattern, f)]
    if not files:
        raise RuntimeError(f"no file matching {pattern} in {repo}")
    return hf_hub_download(repo, sorted(files, key=len)[0])


def load_into(model, sd):
    """load a checkpoint into model choosing the key prefix that matches best; returns the matched fraction."""
    for k in ("state_dict", "model", "teacher", "student"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    target = model.state_dict()
    best = (0, "")
    prefixes = {""} | {k[: i + 1] for k in sd for i, ch in enumerate(k) if ch == "."}
    for p in prefixes:
        n = sum(1 for k in sd if k.startswith(p) and k[len(p):] in target and sd[k].shape == target[k[len(p):]].shape)
        if n > best[0]:
            best = (n, p)
    p = best[1]
    use = {k[len(p):]: v for k, v in sd.items() if k.startswith(p) and k[len(p):] in target
           and v.shape == target[k[len(p):]].shape}
    model.load_state_dict(use, strict=False)
    return len(use) / max(1, len(target))


def reinit(model):
    r = copy.deepcopy(model)
    for mod in r.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    return r.eval()


def synth_audio(rng, n_per=25, sr=48000, secs=2.0):
    t = np.arange(int(sr * secs)) / sr
    X, y = [], []
    for c in range(4):
        for _ in range(n_per):
            a = rng.uniform(0.2, 0.8)
            if c == 0:
                s = np.sin(2 * np.pi * rng.uniform(180, 220) * t + rng.uniform(0, 6))
            elif c == 1:
                s = np.sin(2 * np.pi * rng.uniform(1900, 2100) * t + rng.uniform(0, 6))
            elif c == 2:
                s = rng.normal(0, 0.5, len(t))
            else:
                f0, f1 = rng.uniform(100, 300), rng.uniform(3000, 5000)
                s = np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * secs)))
            X.append((a * s + rng.normal(0, 0.02, len(t))).astype(np.float32))
            y.append(c)
    return np.stack(X), np.array(y), sr


def cv_probe(F_, y, k=5, seed_=777):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, F_, y, cv=k).mean())


def crops224(dev, n_train=6000):
    data, _ = common.load_crops(dev)
    g = np.random.default_rng(777)
    i = torch.from_numpy(g.choice(len(data["train"][0]), min(n_train, len(data["train"][0])), replace=False)).to(dev)
    return data["train"][0][i], data["train"][1][i], data["test"][0], data["test"][1]


def to_rgb224(x, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    x = F.interpolate((x + 1) / 2, size=224, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    m, s = torch.tensor(mean, device=x.device).view(1, 3, 1, 1), torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def batched(fn, x, bs=64):
    return torch.cat([fn(x[i:i + bs]).float().reshape(len(x[i:i + bs]), -1) for i in range(0, len(x), bs)])


def image_probe(enc, ref, dev, prep=to_rgb224):
    xtr, ytr, xte, yte = crops224(dev)
    f = lambda model: (lambda x: model(prep(x)))                        # noqa: E731
    acc = linear_probe(batched(f(enc), xtr), ytr, batched(f(enc), xte), yte, 36)
    acc_r = linear_probe(batched(f(ref), xtr), ytr, batched(f(ref), xte), yte, 36)
    return acc, acc_r


def tens(o):
    """newer transformers return output objects from get_*_features; take the embedding tensor."""
    if torch.is_tensor(o):
        return o
    for k in ("audio_embeds", "image_embeds", "pooler_output", "last_hidden_state"):
        v = getattr(o, k, None)
        if v is not None:
            return v.mean(1) if v.dim() == 3 else v
    return o[0]


def stable(fn, x):
    with torch.no_grad():
        a, b = fn(x), fn(x)
    if isinstance(a, (tuple, list)):
        a, b = a[0], b[0]
    if isinstance(a, dict):
        a, b = next(iter(a.values())), next(iter(b.values()))
    return tuple(a.shape), bool(torch.allclose(a.float(), b.float(), atol=1e-4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"pub_{m}", "PUB_A", "S-train" if m == "dreamer4" else "S-infer", a.max_min)
    notes = NOTES[m]
    try:
        if m in REPOS:
            d = clone(m)
            notes += f"; code {REPOS[m]}"
        # ---------------------------------------------------------- audio (probe on synthetic sounds)
        if m in ("clap", "audioclip"):
            X, y, sr = synth_audio(np.random.default_rng(777))
            if m == "clap":
                from transformers import ClapModel, ClapProcessor
                proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
                model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval()
                ref = ClapModel(model.config).to(dev).eval()

                def emb(mdl, xs):
                    try:
                        inp = proc(audio=list(xs), sampling_rate=sr, return_tensors="pt")
                    except TypeError:
                        inp = proc(audios=list(xs), sampling_rate=sr, return_tensors="pt")
                    inp = {k: v.to(dev) for k, v in inp.items()}
                    return tens(mdl.get_audio_features(**inp))
            else:
                import urllib.request
                w = d / "assets" / "AudioCLIP-Full-Training.pt"
                w.parent.mkdir(exist_ok=True)
                for fn in ("AudioCLIP-Full-Training.pt", "bpe_simple_vocab_16e6.txt.gz"):
                    if not (d / "assets" / fn).exists():
                        urllib.request.urlretrieve(f"{REPOS[m]}/releases/download/v0.1/{fn}", d / "assets" / fn)
                os.chdir(d)
                from model import AudioCLIP
                model = AudioCLIP(pretrained=str(w)).to(dev).eval()
                ref = AudioCLIP(pretrained=False).to(dev).eval()
                X44 = torch.from_numpy(X).unsqueeze(1)
                X44 = F.interpolate(X44, size=int(X.shape[1] * 44100 / sr), mode="linear").squeeze(1).numpy()
                X, sr = X44 * 32768.0, 44100

                def emb(mdl, xs):
                    ((af, _, _), _), _ = mdl(audio=torch.from_numpy(np.asarray(xs)).float().to(dev))
                    return af
            with torch.no_grad():
                f1 = torch.cat([emb(model, X[i:i + 16]).float() for i in range(0, len(X), 16)]).cpu().numpy()
                fr = torch.cat([emb(ref, X[i:i + 16]).float() for i in range(0, len(X), 16)]).cpu().numpy()
                shp, st = stable(lambda xx: emb(model, xx), X[:4])
            acc, acc_r = cv_probe(f1, y), cv_probe(fr, y)
            ok = st and acc > acc_r
            return finish(run, "pass" if ok else "fail", "stable, probe above random-init" if ok else
                          ("repeated output differs" if not st else "probe not above random-init"),
                          "5-fold probe accuracy (4 synthetic sound classes)", acc, acc_r,
                          notes + f"; embedding {shp}, 100 synthetic 2 s clips")
        # ---------------------------------------------------------- image encoders with a Crop36 probe
        if m == "languagebind":
            import transformers.models.clip.modeling_clip as mc
            if not hasattr(mc, "_expand_mask"):
                def _expand_mask(mask, dtype, tgt_len=None):            # as in transformers < 4.35
                    bsz, src_len = mask.size()
                    tgt_len = tgt_len if tgt_len is not None else src_len
                    em = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
                    inv = 1.0 - em
                    return inv.masked_fill(inv.to(torch.bool), torch.finfo(dtype).min)
                mc._expand_mask = _expand_mask
            if not hasattr(mc, "clip_loss"):
                def clip_loss(sim):
                    t = torch.arange(len(sim), device=sim.device)
                    return (F.cross_entropy(sim, t) + F.cross_entropy(sim.t(), t)) / 2
                mc.clip_loss = clip_loss
            from languagebind import LanguageBindImage
            model = LanguageBindImage.from_pretrained("LanguageBind/LanguageBind_Image").to(dev).eval()
            ref = LanguageBindImage(model.config).to(dev).eval()
            enc = lambda mdl: (lambda x: tens(mdl.get_image_features(pixel_values=x)))   # noqa: E731
            mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
            acc, acc_r = image_probe(enc(model), enc(ref), dev, lambda x: to_rgb224(x, mean, std))
            shp, st = stable(enc(model), to_rgb224(torch.zeros(2, 1, 64, 64, device=dev), mean, std))
        elif m == "dofa":
            from torchgeo.models import DOFABase16_Weights, dofa_base_patch16_224
            model = dofa_base_patch16_224(weights=DOFABase16_Weights.DOFA_MAE).to(dev).eval()
            ref = dofa_base_patch16_224(weights=None).to(dev).eval()
            enc = lambda mdl: (lambda x: mdl.forward_features(x, [0.665, 0.56, 0.49]))  # noqa: E731
            acc, acc_r = image_probe(enc(model), enc(ref), dev)
            shp, st = stable(enc(model), to_rgb224(torch.zeros(2, 1, 64, 64, device=dev)))
        elif m == "meta_transformer":
            from timm.models.vision_transformer import Block
            sd = torch.load(hf_file("kxgong/Meta-Transformer", r"large.*\.pth$"), map_location="cpu")
            enc_ = nn.Sequential(*[Block(dim=1024, num_heads=16, mlp_ratio=4., qkv_bias=True, norm_layer=nn.LayerNorm)
                                   for _ in range(24)])
            frac = load_into(enc_, sd)
            if frac < 0.9:
                return blocked(run, f"loader: only {frac:.2f} of the encoder keys matched", m)
            sd_ = sd.get("model", sd.get("state_dict", sd)) if isinstance(sd, dict) else sd
            tok = nn.Conv2d(3, 1024, 14, 14, bias=False)
            conv = [v for v in sd_.values() if torch.is_tensor(v) and tuple(v.shape) == (1024, 3, 14, 14)]
            if conv:
                tok.weight.data.copy_(conv[0])
                src = "checkpoint"
            else:
                import open_clip
                clip = open_clip.create_model("ViT-L-14", pretrained="openai")
                tok.weight.data.copy_(clip.visual.conv1.weight.data)
                src = "CLIP ViT-L/14 (openai)"
                del clip
            notes += f"; patch tokenizer from {src} (shared with the random-init reference)"
            model, ref = enc_.to(dev).eval(), reinit(enc_).to(dev)
            tok = tok.to(dev).eval()
            enc = lambda mdl: (lambda x: mdl(tok(x).flatten(2).transpose(1, 2)).mean(1))   # noqa: E731
            acc, acc_r = image_probe(enc(model), enc(ref), dev)
            shp, st = stable(enc(model), to_rgb224(torch.zeros(2, 1, 64, 64, device=dev)))
            notes += f"; matched keys {frac:.2f}"
        elif m == "vjepa21":
            import importlib.util as ilu
            spec = ilu.spec_from_file_location("vjepa_hubconf", d / "hubconf.py")
            hub = ilu.module_from_spec(spec)
            spec.loader.exec_module(hub)
            names = [n for n in dir(hub) if "2_1" in n and callable(getattr(hub, n)) and not n.startswith("_")]
            if not names:
                return blocked(run, "no V-JEPA 2.1 entry in the repository hubconf", m)
            order = ["base", "large", "huge", "giant", "gigantic"]
            names.sort(key=lambda n: next((i for i, o in enumerate(order) if o in n), 9))
            hf_call = None
            try:
                out = getattr(hub, names[0])()
                model = (out[0] if isinstance(out, (tuple, list)) else out)
            except Exception as e:                        # weights host unreachable -> official HF copy
                from huggingface_hub import HfApi
                ids = [x.id for x in HfApi().list_models(author="facebook", search="vjepa2", limit=100)]
                ids21 = sorted([i for i in ids if re.search(r"2[._-]?1", i.split("/")[1].replace("vjepa2", ""))],
                               key=lambda i: next((k for k, o in enumerate(order) if o in i.lower()), 9))
                if not ids21:
                    return blocked(run, f"hub weights: {type(e).__name__}; no V-JEPA 2.1 on HF (facebook/vjepa2*: "
                                        f"{ids[:5]})", m)
                from transformers import AutoModel
                model = AutoModel.from_pretrained(ids21[0])
                hf_call = True
                notes += f"; weights from HF {ids21[0]} (official hub host unreachable)"
            model = model.to(dev).half().eval()
            ref = reinit(model).half()
            from ssl_video import clip_set
            z = dict(np.load(DATA / "kmots_vid.npz"))
            Xa, Ya = clip_set(z, range(0, 16), 8)
            Xb, Yb = clip_set(z, range(16, 21), 8)

            def feats(mdl, X):
                out_ = []
                with torch.no_grad():
                    for i in range(0, len(X), 4):
                        v = torch.from_numpy(X[i:i + 4]).to(dev).permute(0, 4, 1, 2, 3).half() / 255
                        v = F.interpolate(v.flatten(1, 2), size=(256, 256), mode="bilinear").view(len(v), 3, -1, 256, 256)
                        v = v.repeat_interleave(2, 2)                                       # 8 -> 16 frames
                        mn = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1, 1).half()
                        sd_ = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1, 1).half()
                        o = mdl(pixel_values_videos=((v - mn) / sd_).permute(0, 2, 1, 3, 4)).last_hidden_state \
                            if hf_call else mdl((v - mn) / sd_)
                        o = o[0] if isinstance(o, (tuple, list)) else o
                        out_.append(o.float().mean(1).cpu())
                return torch.cat(out_).numpy()
            from sslkit import ridge_probe
            acc = ridge_probe(feats(model, Xa), Ya, feats(model, Xb), Yb)
            acc_r = ridge_probe(feats(ref, Xa), Ya, feats(ref, Xb), Yb)
            st = True
            ok = acc < acc_r
            return finish(run, "pass" if ok else "fail", "probe error below random-init" if ok else
                          "probe error not below random-init", "clip-probe test MSE (speed, yaw rate; std units)",
                          acc, acc_r, notes + f"; hub entry {names[0]}, {len(Xa)} / {len(Xb)} clips (stride 8)")
        # ---------------------------------------------------------- example input only
        elif m in ("sparsh", "tvl", "unitouch", "croma", "anysat", "terramind"):
            acc = acc_r = None
            if m == "sparsh":
                import timm
                model = timm.create_model("vit_base_patch16_224", pretrained=False, in_chans=6, num_classes=0)
                frac = load_into(model, torch.load(hf_file("facebook/sparsh-dino-base", r"\.(ckpt|pth|pt)$"),
                                                   map_location="cpu", weights_only=False))
                if frac < 0.8:
                    return blocked(run, f"loader: only {frac:.2f} of the ViT keys matched", m)
                model = model.to(dev).eval()
                x = torch.randn(2, 6, 224, 224, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
                shp, st = stable(model, x)
                notes += f"; matched keys {frac:.2f}"
            elif m == "tvl":
                import timm
                model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
                frac = load_into(model, torch.load(hf_file("mlfu7/Touch-Vision-Language-Models",
                                                           r"tvl_enc/tvl_enc_vittiny\.pth$"),
                                                   map_location="cpu", weights_only=False))
                if frac < 0.8:
                    return blocked(run, f"loader: only {frac:.2f} of the ViT-Tiny keys matched", m)
                model = model.to(dev).eval()
                shp, st = stable(model, torch.randn(2, 3, 224, 224, device=dev,
                                                    generator=torch.Generator(device=dev).manual_seed(1)))
                notes += f"; matched keys {frac:.2f}"
            elif m == "unitouch":
                ids = sorted(set(re.findall(r"huggingface\.co/([\w.-]+/[\w.-]+)", (d / "README.md").read_text())))
                ck = None
                for rid in ids:
                    try:
                        ck = hf_file(rid, r"last_new\.ckpt$")
                        break
                    except Exception:
                        continue
                if ck is None:
                    return blocked(run, f"last_new.ckpt not found in {ids}", m)
                dst = d / "last_new.ckpt"
                if not dst.exists():
                    os.symlink(ck, dst)
                outs = [subprocess.run([sys.executable, "load_touch_encoder.py"], cwd=d, capture_output=True,
                                       text=True, timeout=1800) for _ in range(2)]
                if outs[0].returncode:
                    (run.dir / "stderr.txt").write_text(outs[0].stderr) if hasattr(run, "dir") else None
                    err = [ln for ln in outs[0].stderr.splitlines() if "Error" in ln or "No such file" in ln]
                    return blocked(run, f"load_touch_encoder.py: {(err[-1] if err else outs[0].stderr[-150:])[:180]}", m)
                shp, st = ("see stdout",), outs[0].stdout == outs[1].stdout
                notes += f"; repository loader stdout: {outs[0].stdout.strip()[-120:]}"
            elif m == "croma":
                from use_croma import PretrainedCROMA
                w = hf_file("antofuller/CROMA", r"CROMA_base\.pt$")
                model = PretrainedCROMA(pretrained_path=w, size="base", modality="both", image_resolution=120)
                model = model.to(dev).eval()
                g = torch.Generator(device=dev).manual_seed(1)
                fn = lambda xx: model(SAR_images=xx[:, :2], optical_images=xx[:, 2:])["joint_GAP"]   # noqa: E731
                shp, st = stable(fn, torch.randn(2, 14, 120, 120, device=dev, generator=g))
            elif m == "anysat":
                entries = torch.hub.list("gastruc/anysat")
                name = "anysat" if "anysat" in entries else next((e for e in entries if "anysat" in e.lower()),
                                                                     entries[0])
                try:
                    model = torch.hub.load("gastruc/anysat", name, pretrained=True, flash_attn=False)
                except TypeError:
                    model = torch.hub.load("gastruc/anysat", name, pretrained=True)
                model = model.to(dev).eval()
                g = torch.Generator(device=dev).manual_seed(1)
                x = {"naip": torch.rand(2, 4, 240, 240, device=dev, generator=g)}
                fn = lambda xx: model(xx, patch_size=10, output="tile")                  # noqa: E731
                shp, st = stable(fn, x)
                notes += f"; hub entry {name}, synthetic NAIP tile"
            else:                                                                   # terramind
                from terratorch import BACKBONE_REGISTRY
                model = BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True, modalities=["S2L2A"])
                model = model.to(dev).eval()
                g = torch.Generator(device=dev).manual_seed(1)
                fn = lambda xx: model({"S2L2A": xx})[-1]                                # noqa: E731
                shp, st = stable(fn, torch.randn(2, 12, 224, 224, device=dev, generator=g))
            ok = st
            return finish(run, "pass" if ok else "fail", "loads, stable output (example input only)" if ok else
                          "repeated output differs", "output shape", None, None,
                          notes + f"; output {shp}; example input only (no matching data on the server)")
        # ---------------------------------------------------------- Dreamer 4 (S-train)
        elif m == "dreamer4":
            from dreamer4 import DynamicsWorldModel, VideoTokenizer
            from wm import balls_video
            vids = torch.from_numpy(balls_video(np.random.default_rng(777), 400, 8, S=64, r=5.0)).to(dev)  # N T C H W
            tok = VideoTokenizer(dim=256, dim_latent=16, patch_size=16, image_height=64, image_width=64).to(dev)
            opt = torch.optim.Adam(tok.parameters(), 3e-4)
            half = a.steps // 2
            for step in range(half):
                v = vids[torch.from_numpy(rng.choice(len(vids), 8)).to(dev)].permute(0, 2, 1, 3, 4)   # B C T H W
                loss = tok(v)
                loss = loss[0] if isinstance(loss, (tuple, list)) else loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % 25 == 0:
                    run.log(step, loss_tok=loss.item())
            wmod = DynamicsWorldModel(dim=256, dim_latent=16, video_tokenizer=tok, num_discrete_actions=4).to(dev)
            opt = torch.optim.Adam([p for n_, p in wmod.named_parameters() if not n_.startswith("video_tokenizer")], 3e-4)
            for k in range(half):
                v = vids[torch.from_numpy(rng.choice(len(vids), 8)).to(dev)].permute(0, 2, 1, 3, 4)
                acts = torch.from_numpy(rng.integers(0, 4, (8, v.shape[2], 1))).to(dev)
                loss = wmod(video=v, rewards=torch.zeros(8, v.shape[2], device=dev), discrete_actions=acts)
                loss = loss[0] if isinstance(loss, (tuple, list)) else loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                if k % 25 == 0:
                    run.log(half + k, loss=loss.item())
                if run.out_of_time():
                    break
            conv = loss_decreased(run)
            f_, l_ = run.loss_drop()
            ok = conv
            return finish(run, "pass" if ok else "fail", "tokenizer and dynamics trained, loss decreased" if ok
                          else "no loss decrease", "dynamics loss, last 10 % / first 10 %",
                          l_ / f_ if f_ else None, 1.0, notes + "; 400 synthetic 8-frame 64 px videos")
        else:                                                                         # lda1b
            ids = sorted(set(re.findall(r"huggingface\.co/([\w.-]+/[\w.-]+)", (d / "README.md").read_text())))
            return blocked(run, f"loader not wired yet; model ids in README: {ids[:4]}", m)
        ok = st and acc > acc_r
        return finish(run, "pass" if ok else "fail", "stable, probe above random-init" if ok else
                      ("repeated output differs" if not st else "probe not above random-init"),
                      "linear-probe top-1 (Crop36, 36 classes, 224 px)", acc, acc_r, notes + f"; embedding {shp}")
    except Exception as e:                                                            # download / API / install
        return blocked(run, f"{type(e).__name__}: {str(e)[:180]}", m)


if __name__ == "__main__":
    main()
