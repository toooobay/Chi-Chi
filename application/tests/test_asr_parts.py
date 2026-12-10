import numpy as np

from backend.asr_worker import LocalAgreement
from backend.capture import RingBuffer


def test_local_agreement_confirms_common_prefix():
    la = LocalAgreement()
    c, prov = la.update(["Hello", "every"])
    assert c == [] and prov == ["Hello", "every"]
    c, prov = la.update(["Hello,", "everyone", "today"])
    assert c == ["Hello,"] and prov == ["everyone", "today"]
    c, prov = la.update(["Hello", "everyone", "today", "we"])
    assert c == ["Hello,", "everyone", "today"] and prov == ["we"]
    # confirmed words are never taken back, even if the hypothesis changes
    c, prov = la.update(["Yellow", "everyone"])
    assert c == ["Hello,", "everyone", "today"]


def test_ring_buffer_wraps():
    rb = RingBuffer(10)
    rb.write(np.arange(7, dtype=np.float32))
    rb.write(np.arange(7, 13, dtype=np.float32))
    assert rb.total == 13
    assert rb.read(5, 13).tolist() == list(range(5, 13))
    assert rb.read(0, 13).tolist() == list(range(3, 13))   # oldest samples are gone
