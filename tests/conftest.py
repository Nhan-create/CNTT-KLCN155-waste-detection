import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


@pytest.fixture(autouse=True)
def _isolate_gemini_disk_cache(tmp_path, monkeypatch):
    import src.detection.gemini_detector as gd

    monkeypatch.setattr(gd, "OFFLINE_CACHE_PATH", tmp_path / "gemini_offline_cache.json")
    gd._RESPONSE_CACHE.clear()
    gd.clear_box_class_cache(clear_disk=False)
    gd.clear_model_cooldowns()
