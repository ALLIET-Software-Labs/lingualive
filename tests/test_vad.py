import numpy as np

from lingualive.pipeline.vad import EnergyVad


def test_vad_endpoints_once_after_silence():
    vad = EnergyVad(calib_s=0, hangover_s=0.2, attack_s=0.04, min_rms=0.01)
    count = int(0.3 * vad.sample_rate)
    time = np.linspace(0, 0.3, count, endpoint=False)
    speech = (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    vad.update(speech)
    assert vad.is_speech
    assert not vad.consume_endpoint()
    vad.update(np.zeros(int(0.1 * vad.sample_rate), dtype=np.float32))
    assert vad.is_speech
    vad.update(np.zeros(int(0.2 * vad.sample_rate), dtype=np.float32))
    assert not vad.is_speech
    assert vad.consume_endpoint()
    assert not vad.consume_endpoint()


def test_vad_hears_speech_again_after_the_floor_is_poisoned():
    vad = EnergyVad(calib_s=0, hangover_s=0.4, min_rms=0.005)
    vad.noise = 0.2
    count = int(0.45 * vad.sample_rate)
    time = np.linspace(0, 0.45, count, endpoint=False)
    speech = (0.08 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    vad.update(speech)
    assert vad.is_speech
    assert vad.noise < 0.05
