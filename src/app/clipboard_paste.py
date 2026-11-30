"""Gắn trình nghe phím dán (Ctrl+V) chạy ngầm để dán ảnh sao chép từ web trực tiếp vào khung tải ảnh Streamlit."""

from __future__ import annotations

CLIPBOARD_PASTE_HTML = r"""
<!DOCTYPE html>
<html lang="vi">
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:0;overflow:hidden;">
<script>
(function () {
  const parentWin = window.parent;
  const parentDoc = parentWin && parentWin.document ? parentWin.document : document;

  // Thu gọn khung chứa iframe xuống 0px để không tạo khoảng trống thừa trên giao diện
  try {
    if (window.frameElement) {
      window.frameElement.style.height = "0px";
      window.frameElement.style.display = "block";
      const container = window.frameElement.closest('[data-testid="stElementContainer"]');
      if (container) {
        container.style.height = "0px";
        container.style.minHeight = "0px";
        container.style.margin = "0px";
        container.style.padding = "0px";
        container.style.overflow = "hidden";
      }
    }
  } catch (_) {}

  const SUPPORTED_MIMES = new Set(["image/png", "image/jpeg", "image/webp", "image/bmp"]);
  const MIME_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/bmp": "bmp"
  };

  function getActiveFileInput() {
    const panels = parentDoc.querySelectorAll('[role="tabpanel"]');
    for (const panel of panels) {
      if (!panel.hidden && panel.offsetParent !== null) {
        const input = panel.querySelector('input[type="file"]');
        if (input) return input;
      }
    }
    const fallback = parentDoc.querySelector('[role="tabpanel"]:not([hidden])') || parentDoc;
    return fallback.querySelector('input[type="file"]');
  }

  function makeTimestampName(ext, idx) {
    const d = new Date();
    const pad = (n, w = 2) => String(n).padStart(w, "0");
    const stamp = `${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}_${pad(d.getMilliseconds(), 3)}`;
    return idx > 0 ? `dan_anh_${stamp}_${idx}.${ext}` : `dan_anh_${stamp}.${ext}`;
  }

  async function normalizeImageBlobToFile(blob, idx) {
    const rawType = (blob.type || "").toLowerCase().split(";")[0].trim();
    if (SUPPORTED_MIMES.has(rawType)) {
      const ext = MIME_EXT[rawType] || "png";
      return new File([blob], makeTimestampName(ext, idx), { type: rawType });
    }
    const bitmap = await createImageBitmap(blob);
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const pngBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!pngBlob) return null;
    return new File([pngBlob], makeTimestampName("png", idx), { type: "image/png" });
  }

  function injectFilesIntoActiveUploader(files) {
    const valid = files.filter(Boolean);
    if (!valid.length) return false;
    const input = getActiveFileInput();
    if (!input) return false;
    const dt = new DataTransfer();
    const toSend = input.multiple ? valid : valid.slice(0, 1);
    for (const f of toSend) {
      dt.items.add(f);
    }
    const setter = Object.getOwnPropertyDescriptor(
      parentWin.HTMLInputElement.prototype,
      "files"
    ).set;
    setter.call(input, dt.files);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    return true;
  }

  function dataUriToBlob(uri) {
    const commaIdx = uri.indexOf(",");
    if (commaIdx === -1) return null;
    const header = uri.slice(0, commaIdx);
    const data = uri.slice(commaIdx + 1);
    const mimeMatch = header.match(/data:([^;]+)/i);
    const mime = mimeMatch ? mimeMatch[1].toLowerCase() : "image/png";
    if (!mime.startsWith("image/")) return null;
    const bin = atob(data.trim());
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return new Blob([arr], { type: mime });
  }

  function extractImageSrcFromHtml(html) {
    if (!html) return "";
    const match = html.match(/<img[^>]+src=["']([^"']+)["']/i);
    return match ? match[1].replace(/&amp;/g, "&").trim() : "";
  }

  async function tryPasteUrlOrDataUri(raw) {
    const trimmed = (raw || "").trim();
    if (!trimmed) return false;
    if (/^data:image\//i.test(trimmed)) {
      const blob = dataUriToBlob(trimmed);
      if (!blob) return false;
      const file = await normalizeImageBlobToFile(blob, 0);
      return injectFilesIntoActiveUploader([file]);
    }
    if (/^https?:\/\//i.test(trimmed)) {
      try {
        const res = await fetch(trimmed, { mode: "cors" });
        if (res.ok && (res.headers.get("content-type") || "").toLowerCase().startsWith("image/")) {
          const blob = await res.blob();
          const file = await normalizeImageBlobToFile(blob, 0);
          return injectFilesIntoActiveUploader([file]);
        }
      } catch (_) {}
    }
    return false;
  }

  async function onPasteEvent(event) {
    const cd = event.clipboardData;
    if (!cd) return;

    const imageBlobs = [];
    if (cd.items && cd.items.length) {
      for (const item of cd.items) {
        if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) imageBlobs.push(f);
        }
      }
    }
    if (!imageBlobs.length && cd.files && cd.files.length) {
      for (const f of cd.files) {
        if (f.type && f.type.startsWith("image/")) {
          imageBlobs.push(f);
        }
      }
    }

    if (imageBlobs.length) {
      event.preventDefault();
      try {
        const normalized = [];
        for (let i = 0; i < imageBlobs.length; i++) {
          normalized.push(await normalizeImageBlobToFile(imageBlobs[i], i));
        }
        injectFilesIntoActiveUploader(normalized);
      } catch (_) {}
      return;
    }

    const htmlSrc = extractImageSrcFromHtml(cd.getData("text/html") || "");
    if (htmlSrc) {
      event.preventDefault();
      await tryPasteUrlOrDataUri(htmlSrc);
      return;
    }

    const plainText = (cd.getData("text/plain") || "").trim();
    if (/^(data:image\/|https?:\/\/)/i.test(plainText)) {
      await tryPasteUrlOrDataUri(plainText);
    }
  }

  if (typeof parentWin.__wastePasteCleanup === "function") {
    try { parentWin.__wastePasteCleanup(); } catch (_) {}
  }
  parentDoc.addEventListener("paste", onPasteEvent, true);
  document.addEventListener("paste", onPasteEvent, true);
  parentWin.__wastePasteCleanup = () => {
    parentDoc.removeEventListener("paste", onPasteEvent, true);
    document.removeEventListener("paste", onPasteEvent, true);
  };
})();
</script>
</body>
</html>
"""
