import numpy as np

from mrweb import labels, rle


def test_rle_roundtrip_random():
    rng = np.random.default_rng(0)
    for _ in range(30):
        h, w = rng.integers(1, 60, 2)
        m = rng.random((h, w)) > 0.6
        s = rle.encode(m)
        back = rle.decode(s, int(h), int(w))
        assert back.flags["C_CONTIGUOUS"]
        assert np.array_equal(back, m)


def test_rle_known_value():
    # 열 우선: (0,0)=0 (1,0)=1 (0,1)=1 (1,1)=0 → counts [1, 2, 1]
    m = np.array([[0, 1], [1, 0]], bool)
    assert rle.mask_to_counts(m) == [1, 2, 1]
    assert np.array_equal(rle.counts_to_mask([1, 2, 1], 2, 2), m)


def test_pack_local_tight_box():
    m = np.zeros((40, 50), bool)
    m[10:20, 5:15] = True
    d = rle.pack_local(m[8:22, 3:17], 3, 8)
    assert (d["x"], d["y"], d["w"], d["h"]) == (5, 10, 10, 10)
    assert d["area"] == 100
    assert rle.decode(d["rle"], d["h"], d["w"]).all()


def test_label_roundtrip_with_hole():
    W, H = 120, 90
    full = np.zeros((H, W), bool)
    full[10:70, 20:100] = True
    full[30:45, 40:60] = False          # 구멍
    inst = {"cls": 3, **rle.pack_local(full, 0, 0)}
    text = labels.to_text([inst], W, H, keep_holes=True, eps=0.7, min_area=16)
    back = labels.parse_local(text, W, H)
    assert len(back) == 1 and back[0]["cls"] == 3
    m2 = labels.full_mask(back[0], W, H)
    inter = (m2 & full).sum()
    union = (m2 | full).sum()
    assert inter / union > 0.97
    assert not m2[37, 50]               # 구멍이 살아 있다


def test_tiny_instances_dropped():
    W, H = 50, 50
    m = np.zeros((H, W), bool)
    m[5:7, 5:7] = True                  # 4px < min_area
    text = labels.to_text([{"cls": 0, **rle.pack_local(m, 0, 0)}], W, H, keep_holes=True, eps=0.7, min_area=16)
    assert text.strip() == ""
