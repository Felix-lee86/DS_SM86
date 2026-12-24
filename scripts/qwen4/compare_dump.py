import numpy as np, json, sys, os
a, b = sys.argv[1], sys.argv[2]   # a=HF 기준선 dir, b=Rust dir
names = ["emb", "ple"] + [f"L{i}" for i in range(40)] + ["final"]
base = np.load(os.path.join(a, "ckpt.npz"))
print(f"{'ckpt':8} {'cosine':>12} {'max_abs':>10} {'rel_l2':>10}")
worst = (1.0, "")
for n in names:
    key = n
    if key not in base.files: continue
    x = base[key].astype(np.float64)
    p = os.path.join(b, n + ".npy")
    if not os.path.exists(p): continue
    y = np.load(p).astype(np.float64)
    cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
    mx = float(np.abs(x - y).max())
    rel = float(np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-30))
    if n in ("emb","ple","L0","L1","L3","L39","final") or cos < 0.9999:
        print(f"{n:8} {cos:12.8f} {mx:10.4g} {rel:10.4g}")
    worst = min(worst, (cos, n))
print("worst", worst)
lx = np.load(os.path.join(a, "logits.npy")).astype(np.float64); ly = np.load(os.path.join(b, "logits.npy")).astype(np.float64)
cos = float(lx @ ly / (np.linalg.norm(lx) * np.linalg.norm(ly)))
tx = np.argsort(-lx)[:20]; ty = np.argsort(-ly)[:20]
print(f"logits cosine {cos:.8f} max_abs {np.abs(lx-ly).max():.4g}")
print("top1 equal:", tx[0] == ty[0], " top10 set equal:", set(tx[:10]) == set(ty[:10]), " top10 order equal:", list(tx[:10]) == list(ty[:10]), " top20 set overlap:", len(set(tx) & set(ty)))
print("HF  top5:", [(int(i), round(float(lx[i]), 3)) for i in tx[:5]])
print("RS  top5:", [(int(i), round(float(ly[i]), 3)) for i in ty[:5]])
