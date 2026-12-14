# -*- coding: utf-8 -*-
r"""把驗證過的套件資料夾壓成繳交用的 zip（12/10）。
只放 repro\MANIFEST_A.csv 列出的檔案，壓縮前逐檔比對 SHA-256，因此驗證時產生的 repro_out 等輸出不會混入。
不放主辦單位的影像與標註（9_16_train_set、9_30_test_set）、由官方影像上色的 work\color_val，以及官方分組檔。
  <prefix>_code.zip      程式、設定、偽標籤、分數檔、61 步腳本需要的權重、報告
  <prefix>_weights.zip   重新產生上游輸出所需的模型權重（解壓到同一個資料夾）
用法：python repro\make_zip.py pkg=<套件資料夾> prefix=<輸出路徑與檔名開頭>"""
import csv, hashlib, os, sys, zipfile
o = dict(a.split("=", 1) for a in sys.argv[1:]); P = o["pkg"]; EX = ("9_16_train_set", "9_30_test_set", os.path.join("work", "color_val"), "SolarDefectDataset_supplement"); RAW = (".pt", ".pth", ".safetensors", ".arch", ".npz", ".png", ".jpg", ".zip", ".bin")
sha = lambda f: hashlib.file_digest(open(f, "rb"), "sha256").hexdigest().upper()
rows = list(csv.DictReader(open(os.path.join(P, "repro", "MANIFEST_A.csv"), encoding="utf-8-sig"))); Z = {}; n = {}; skip = 0; bad = []
for k in ("code", "weights"): Z[k] = zipfile.ZipFile(o["prefix"] + "_%s.zip" % k, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True)
for r in rows:
    rel = r["path"]
    if rel.startswith(EX): skip += 1; continue
    f = os.path.join(P, rel)
    if not os.path.isfile(f) or sha(f) != r["sha256"]: bad.append(rel); continue
    k = "weights" if r["group"] == "upweights" else "code"
    Z[k].write(f, rel, compress_type=zipfile.ZIP_STORED if rel.lower().endswith(RAW) else zipfile.ZIP_DEFLATED); n[k] = n.get(k, 0) + 1
for f in ("MANIFEST_A.csv", "MANIFEST_upstream.csv"): Z["code"].write(os.path.join(P, "repro", f), os.path.join("repro", f)); n["code"] += 1
for k, z in Z.items():
    z.close(); t = zipfile.ZipFile(z.filename).testzip(); print("%s：%d 檔，%.2f GB，檢查 %s，SHA-256 %s" % (z.filename, n[k], os.path.getsize(z.filename) / 2 ** 30, "正常" if t is None else t, sha(z.filename)))
print("未放入的官方資料 %d 檔；與清單不符 %d 檔 %s" % (skip, len(bad), bad[:20]))
