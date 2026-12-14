# -*- coding: utf-8 -*-
"""把超大的 safetensors 檔拆成多個小檔（就地、從檔尾往前切，磁碟只需要多一個小檔的空間）。

Gemma-4-31B 的 model-00001 有 46 GB；Windows 載入時要一次對應整個檔案，系統可用記憶體（commit）只剩約 30 GB
→ 錯誤 1455（分頁檔太小）。拆成 ~4 GB 的小檔後，每次只對應一個小檔。
做法：讀出原檔的 header（每個張量的位置），依位置由後往前，每 ~4 GB 一組：讀出那段資料、寫成新的小 safetensors 檔、
再把原檔截短（truncate）到那段的開頭 → 磁碟占用幾乎不增加。最後刪掉只剩 header 的原檔、更新 index。
不用 mmap（一般讀檔），所以不會遇到 1455。
用法：python reshard.py <模型資料夾> <大檔名> [gb=4]
"""
import json, os, struct, sys

CHUNK = 64 * 2 ** 20


def main(folder, big, gb=4.0):
    src = os.path.join(folder, big)
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", None)
    base = 8 + n
    items = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
    limit = gb * 2 ** 30
    groups, cur, size = [], [], 0
    for name, info in reversed(items):                       # 從檔尾往前分組
        sz = info["data_offsets"][1] - info["data_offsets"][0]
        if cur and size + sz > limit:
            groups.append(cur); cur, size = [], 0
        cur.append((name, info)); size += sz
    if cur:
        groups.append(cur)
    idx_path = os.path.join(folder, "model.safetensors.index.json")
    index = json.load(open(idx_path, encoding="utf-8"))
    stem = os.path.splitext(big)[0]
    for gi, g in enumerate(groups):
        g = sorted(g, key=lambda kv: kv[1]["data_offsets"][0])
        start = base + g[0][1]["data_offsets"][0]
        end = base + g[-1][1]["data_offsets"][1]
        assert end == os.path.getsize(src), "資料不是從檔尾連續切下（%d vs %d）" % (end, os.path.getsize(src))
        hdr, off = {}, 0
        for name, info in g:
            sz = info["data_offsets"][1] - info["data_offsets"][0]
            hdr[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, off + sz]}
            off += sz
        if meta:
            hdr["__metadata__"] = meta
        hb = json.dumps(hdr, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        out_name = "%s-part%03d.safetensors" % (stem, gi)
        out = os.path.join(folder, out_name)
        with open(src, "rb") as f, open(out, "wb") as o:
            o.write(struct.pack("<Q", len(hb))); o.write(hb)
            f.seek(start)
            left = end - start
            while left:
                buf = f.read(min(CHUNK, left))
                o.write(buf); left -= len(buf)
        assert os.path.getsize(out) == 8 + len(hb) + (end - start)
        for name, _ in g:
            index["weight_map"][name] = out_name
        json.dump(index, open(idx_path, "w", encoding="utf-8"), indent=2)   # 每切一段就更新 index（中斷也能接續判斷）
        os.truncate(src, start)
        print("part %03d：%d 個張量、%.2f GB；原檔剩 %.2f GB" % (gi, len(g), (end - start) / 2 ** 30,
                                                          os.path.getsize(src) / 2 ** 30), flush=True)
    os.remove(src)
    print("完成：%s 拆成 %d 個小檔，原檔已刪除" % (big, len(groups)))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], float(opts.get("gb", 4)))
