"""Mel-LLM continuous log-Mel audio front-end — connector + feature-extractor
shapes and the splice invariant.

The audio front-end is: raw 16kHz waveform -> fixed log-Mel + per-utterance MVN
(data side, load_audio_frames) -> light strided conv time-reduction + linear
(model side, MelPatchConnector). The mel transform is fixed/zero-parameter; only
the conv + linear are learned. This test pins:

  * the feature extractor emits (T, n_mels) log-Mel + MVN frames (MVN-normalized);
  * the connector maps one clip's (T, n_mels) -> (ceil(T/r), text_hidden) — one
    continuous audio soft token per reduced frame — for r>1 and r==1;
  * a 1-frame dummy is accepted (zero-padded to r) so the connector still runs
    on modality-absent rows (the DeepSpeed/DDP unused-parameter guard);
  * the splice invariant — the number of <audio> sentinels equals the number of
    audio feature tensors (one per clip) — that prepare_inputs_labels_for_
    multimodal relies on; and the reduced-row bucketing count.

Pure-CPU, no model download (the heavier end-to-end load_model + forward/backward
proof is the local CPU smoke train documented in src/vlm/config/pretrain-audio.yaml)."""

import io
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")

try:
    from vlm.data.data_arguments import DataArguments
    from vlm.data.dataset import load_audio_frames, make_dummy_audio_frames
    from vlm.data.energon_dataset import effective_sample_length
    from vlm.models.connectors import MelPatchConnector, connector_map
except ModuleNotFoundError as e:  # pragma: no cover - slim envs
    pytest.skip(f"vlm package not importable here: {e}", allow_module_level=True)

SR = 16000
N_MELS = 80
R = 4
AUD = -201


def _mel_args(**kw):
    base = dict(
        audio_enabled=True,
        audio_type="mel_patch",
        audio_n_mels=N_MELS,
        audio_win_length=400,
        audio_hop_length=160,
        audio_time_reduction=R,
        audio_sampling_rate=SR,
        max_audio_tokens=750,
    )
    base.update(kw)
    return DataArguments(**base)


def _flac_clip(seconds: float, seed: int = 0) -> io.BytesIO:
    wav = (0.1 * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, wav, SR, format="FLAC")
    buf.seek(0)
    return buf


def _connector(text_hidden: int, r: int = R) -> MelPatchConnector:
    cfg = SimpleNamespace(name="mel_patch", time_reduction=r, mel_conv_channels=0)
    return MelPatchConnector(cfg, image_hidden_size=N_MELS, text_hidden_size=text_hidden)


def test_mel_patch_registered():
    assert connector_map["mel_patch"] is MelPatchConnector


def test_feature_extractor_shape_and_mvn():
    mel = load_audio_frames(_flac_clip(1.5), _mel_args())
    t, n_mels = mel.shape
    assert n_mels == N_MELS
    assert t > 1 and mel.dtype == torch.float32
    # per-utterance MVN: per-channel mean ~0, std ~1 over time.
    assert mel.mean().abs().item() < 1e-4
    assert abs(mel.std().item() - 1.0) < 0.1


def test_raw_waveform_path_unchanged():
    # audio_type default "raw_waveform" still yields (T, samples_per_token) frames.
    da = DataArguments(audio_enabled=True, audio_samples_per_token=640, max_audio_tokens=750)
    frames = load_audio_frames(_flac_clip(1.0), da)
    assert frames.shape[1] == 640


def test_connector_reduces_time_by_r():
    mel = load_audio_frames(_flac_clip(1.2), _mel_args())
    t = mel.shape[0]
    conn = _connector(text_hidden=256)
    out = conn(mel)
    assert out.shape == (math.ceil(t / R), 256)
    assert conn.per_audio is True


def test_connector_r1_is_per_frame_linear():
    mel = load_audio_frames(_flac_clip(1.0), _mel_args(audio_time_reduction=1))
    conn = _connector(text_hidden=128, r=1)
    out = conn(mel)
    assert out.shape == (mel.shape[0], 128)  # one token per frame, no conv


def test_dummy_frame_accepted_and_zero_width_ready():
    da = _mel_args()
    dummy = make_dummy_audio_frames(da)
    assert dummy.shape == (1, N_MELS)  # feature width matches the mel path
    conn = _connector(text_hidden=64)
    out = conn(dummy)  # 1 frame zero-padded up to r -> 1 reduced row
    assert out.shape == (1, 64)


def test_connector_gradients_flow():
    mel = load_audio_frames(_flac_clip(1.0), _mel_args())
    conn = _connector(text_hidden=64)
    conn(mel).sum().backward()
    emb = conn.projection_layer
    assert emb.projection.weight.grad.abs().sum().item() > 0
    assert emb.conv.weight.grad.abs().sum().item() > 0


def test_max_audio_tokens_caps_reduced_length():
    # A clip longer than the 30s cap head-truncates so the reduced token count
    # stays ~max_audio_tokens (small +1 slack from the centered STFT frame).
    da = _mel_args(max_audio_tokens=50)
    mel = load_audio_frames(_flac_clip(30.0), da)
    reduced = math.ceil(mel.shape[0] / R)
    assert reduced <= 50 + 2


def test_splice_invariant_sentinels_equal_feature_tensors():
    # The model splice consumes one audio feature tensor per <audio> sentinel
    # (prepare_inputs_labels_for_multimodal). Two clips -> two tensors -> the
    # text must carry exactly two <audio> sentinels.
    da = _mel_args()
    mel0 = load_audio_frames(_flac_clip(1.0, seed=1), da)
    mel1 = load_audio_frames(_flac_clip(0.7, seed=2), da)
    audios = [mel0, mel1]
    conn = _connector(text_hidden=32)
    feats = [conn(a) for a in audios]  # what encode_raw_audio returns for per_audio
    input_ids = torch.tensor([40, AUD, 41, AUD, 42])
    n_sentinels = int((input_ids == AUD).sum())
    assert n_sentinels == len(feats) == len(audios)
    # each sentinel expands to its clip's reduced-frame count
    for a, f in zip(audios, feats, strict=True):
        assert f.shape[0] == math.ceil(a.shape[0] / R)


def test_effective_sample_length_counts_reduced_rows():
    # bucketing must count ceil(T/r) reduced tokens per clip, not the T raw frames.
    da = _mel_args()
    t = 40
    dd = {
        "input_ids": torch.tensor([1, 2, AUD, 3], dtype=torch.long),
        "audio": [torch.zeros(t, N_MELS)],
    }
    # 4 tokens - 1 audio sentinel + ceil(40/4)=10 reduced rows = 13
    assert effective_sample_length(dd, da) == 4 - 1 + math.ceil(t / R)
