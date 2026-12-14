#!/usr/bin/env python3
"""submit_upload.py <URL子串> <本地文件> [note] [--zip]

用于 DrivenData **非 presign** 路径的赛事：把文件 base64 分块注入页面 JS，
在页面里重建 File 对象，再用 multipart POST 提交（等价于网页表单上传，全程不碰鼠标/凭据）。

若 --zip：先把文件压成单文件 zip（页面明确支持 .zip 内含单个 .csv）。
"""
import base64
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Local helper that runs JS in a Safari tab; point SAFARI_JS_TAB at your copy.
SJ = os.environ.get("SAFARI_JS_TAB", "")
CHUNK = 90_000


def js(tab: str, expr: str) -> str:
    r = subprocess.run(["bash", SJ, tab, expr], capture_output=True, text=True)
    return r.stdout.strip()


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        return 2
    if not SJ or not Path(SJ).is_file():
        print("SAFARI_JS_TAB must point at your safari_js_tab.sh helper", file=sys.stderr)
        return 2
    do_zip = "--zip" in sys.argv
    tab, path = args[0], Path(args[1])
    note = args[2] if len(args) > 2 else "拾海 baseline"

    raw = path.read_bytes()
    upload_name = path.name
    if do_zip:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(path.stem + ".csv", raw)
        raw = buf.getvalue()
        upload_name = path.stem + ".zip"
    b64 = base64.b64encode(raw).decode()
    print(f"file={upload_name} raw={len(raw)}B b64={len(b64)}B chunks={-(-len(b64)//CHUNK)}", flush=True)

    info = js(tab, 'JSON.stringify({u:(document.querySelector("#myModal .modal-content")||{dataset:{}}).dataset.submitUrl,'
                   ' p:(document.querySelector("#myModal .modal-content")||{dataset:{}}).dataset.presignUrl,'
                   ' c:!!(document.querySelector("#myModal .modal-content")||{dataset:{}}).dataset.csrfToken})')
    print("page:", info, flush=True)

    # 重置累积缓冲
    js(tab, 'window.__c=[]; "reset"')

    n = 0
    for i in range(0, len(b64), CHUNK):
        part = b64[i:i + CHUNK]
        r = js(tab, f'window.__c.push("{part}"); window.__c.length')
        n += 1
        if str(n) != r.strip():
            print(f"  chunk {n} -> {r!r} (预期 {n})", flush=True)
    print(f"injected {n} chunks", flush=True)

    # 组装 File + multipart POST
    post = (
        'window.__r=null;(async()=>{try{'
        'const mc=document.querySelector("#myModal .modal-content");'
        'const bin=atob(window.__c.join(""));'
        'const u8=new Uint8Array(bin.length);'
        'for(let i=0;i<bin.length;i++){u8[i]=bin.charCodeAt(i);}'
        f'const f=new File([u8],"{upload_name}");'
        'const fd=new FormData();'
        'fd.append("csrfmiddlewaretoken",mc.dataset.csrfToken);'
        f'fd.append("note","{note}");'
        'fd.append("file",f);'
        'const r=await fetch(mc.dataset.submitUrl,{method:"POST",'
        'headers:{"HX-Request":"true","X-CSRFToken":mc.dataset.csrfToken},body:fd});'
        'const t=await r.text();'
        'window.__r=[r.status,t.replace(/[ ]+/g," ").substring(0,900)];'
        '}catch(e){window.__r=[-1,String(e)];}})(); "posted"'
    )
    print("posting...", flush=True)
    js(tab, post)
    for _ in range(12):
        time.sleep(5)
        out = js(tab, 'JSON.stringify(window.__r)')
        if out and out != "null":
            print("RESPONSE:", out[:1200], flush=True)
            break
    else:
        print("no response captured", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
