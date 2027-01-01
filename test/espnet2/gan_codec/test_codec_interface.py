"""The encode / decode contract that every codec follows."""

import argparse
import io
from contextlib import ExitStack
from test.espnet2.gan_codec.test_funcodec import make_generator_args
from test.espnet2.gan_codec.test_wavervq_codec import RecordingDiscriminator
from test.espnet2.gan_codec.test_wavervq_generator import generator_args
from unittest.mock import patch

import pytest
import torch

from espnet2.bin.gan_codec_inference import AudioCoding
from espnet2.gan_codec.dac.dac import DAC
from espnet2.gan_codec.encodec.encodec import Encodec
from espnet2.gan_codec.espnet_model import ESPnetGANCodecModel
from espnet2.gan_codec.funcodec.funcodec import FunCodec
from espnet2.gan_codec.hificodec.hificodec import HiFiCodec
from espnet2.gan_codec.soundstream.soundstream import SoundStream
from espnet2.gan_codec.wavervq.wavervq_soundstream import WaveRVQSoundStream

DISCRIMINATORS = [
    "soundstream.soundstream.SoundStreamDiscriminator",
    "encodec.encodec.EncodecDiscriminator",
    "dac.dac.DACDiscriminator",
    "hificodec.hificodec.HiFiCodecDiscriminator",
    "funcodec.funcodec.FunCodecDiscriminator",
    "wavervq.wavervq_soundstream.SoundStreamDiscriminator",
]
FS = 120


def seanet_args(**kwargs):
    args = generator_args()
    for key in ("sample_rate", "quantizer_n_iter", "quantizer_codebook_dim"):
        args.pop(key)
    return {**args, **kwargs}


def funcodec_args(**kwargs):
    args = make_generator_args(quantizer_kmeans_init=False, **kwargs)
    args.pop("sample_rate")
    return args


ORACLE_PHASE = dict(
    encdec_channels=1, codec_domain=["mag_oracle_phase", "mag_oracle_phase"]
)
CODECS = {
    "soundstream": (SoundStream, seanet_args()),
    "encodec": (Encodec, seanet_args()),
    "dac": (DAC, seanet_args(codebook_dim=2)),
    "hificodec": (
        HiFiCodec,
        dict(
            hidden_dim=256,
            resblock_num="1",
            resblock_kernel_sizes=[3],
            resblock_dilation_sizes=[[1, 3, 5]],
            upsample_rates=[2, 2, 1, 1],
            upsample_kernel_sizes=[4, 4, 3, 3],
            upsample_initial_channel=16,
            quantizer_n_q=4,
            quantizer_bins=8,
            quantizer_kmeans_init=False,
            quantizer_target_bandwidth=[0.2, 1000],
        ),
    ),
    "wavervq": (
        WaveRVQSoundStream,
        {k: v for k, v in generator_args().items() if k != "sample_rate"},
    ),
    "funcodec": (FunCodec, funcodec_args()),
    "funcodec_normalize": (FunCodec, funcodec_args(audio_normalize=True)),
    # Downsampling in time, as in egs2/libritts/codec1
    "funcodec_normalize_time": (
        FunCodec,
        funcodec_args(audio_normalize=True, encdec_ratios=[(4, 2), (2, 1)]),
    ),
    "funcodec_oracle_phase": (
        FunCodec,
        funcodec_args(audio_normalize=True, **ORACLE_PHASE),
    ),
}
NORMALIZING = [name for name in CODECS if "normalize" in name]
NEEDS_SIDE_INFO = ["funcodec_oracle_phase"]
CODES_ONLY = [name for name in CODECS if name not in NEEDS_SIDE_INFO]


def make_codec(name, **generator_kwargs):
    cls, params = CODECS[name]
    torch.manual_seed(3)
    with ExitStack() as stack:
        for target in DISCRIMINATORS:
            stack.enter_context(
                patch("espnet2.gan_codec." + target, RecordingDiscriminator)
            )
        return cls(
            sampling_rate=FS,
            generator_params={**params, **generator_kwargs},
            use_mel_loss=False,
            use_dual_decoder=False,
        ).eval()


@pytest.mark.parametrize("length", [128, 129, 131, 137])
@pytest.mark.parametrize("name", CODECS)
@torch.no_grad()
def test_shapes_and_length(name, length):
    codec = make_codec(name)
    audio = torch.randn(2, 1, length)
    codes, side_info = codec.encode(audio, return_side_info=True)
    assert codes.dim() == 3 and codes.size(1) == 2
    info = codec.meta_info()
    full = codec.encode(audio, target_bw=1000)
    assert full.size(0) == info["num_streams"] == len(info["code_size_per_stream"])
    assert side_info["length"] == length
    assert codec.decode(codes, side_info).shape == audio.shape
    # encode() without the option returns the same codes alone
    torch.testing.assert_close(codec.encode(audio), codes)
    if name in CODES_ONLY:
        # No sample of the input is lost
        decoded_length = codec.decode(codes).size(-1)
        assert decoded_length >= length
        # A centered STFT has one frame more than the audio has hops
        assert 0 <= codes.size(-1) * info["frame_shift"] - decoded_length <= 4


@pytest.mark.parametrize("name", CODECS)
@torch.no_grad()
def test_matches_training_generator(name):
    # One bandwidth, because forward() picks one of them at random
    codec = make_codec(name, quantizer_target_bandwidth=[1000])
    audio = 0.1 * torch.randn(2, 1, 128)
    decoded = codec.decode(*codec.encode(audio, return_side_info=True))
    torch.testing.assert_close(decoded, codec.generator(audio)[0])


@pytest.mark.parametrize("name", CODECS)
@torch.no_grad()
def test_saved_side_info_gives_the_same_audio(name):
    codec = make_codec(name)
    encoded = codec.encode(torch.randn(1, 1, 131), return_side_info=True)
    stream = io.BytesIO()
    torch.save(encoded, stream)
    stream.seek(0)
    codes, side_info = torch.load(stream, weights_only=True)
    torch.testing.assert_close(codec.decode(codes, side_info), codec.decode(*encoded))


@pytest.mark.parametrize("name", CODECS)
@torch.no_grad()
def test_options(name):
    codec = make_codec(name)
    audio = torch.randn(1, 1, 128)
    with pytest.raises(TypeError, match="unknown_option"):
        codec.encode(audio, unknown_option=1)
    if name != "wavervq":
        with pytest.raises(TypeError, match="target_iter"):
            codec.encode(audio, target_iter=1)
    # A low bandwidth keeps one stream (per iteration in WaveRVQ)
    low = codec.encode(audio, target_bw=1e-6)
    assert low.size(0) < codec.encode(audio, target_bw=1000).size(0)
    for bad in (audio[0], audio[..., :0]):
        with pytest.raises(ValueError, match="nonempty"):
            codec.encode(bad)


@pytest.mark.parametrize("name", CODECS)
@torch.no_grad()
def test_inference_is_deprecated(name):
    codec = make_codec(name)
    audio = torch.randn(1, 1, 131)
    with pytest.warns(FutureWarning, match="encode"):
        output = codec.inference(audio)
    codes, side_info = codec.encode(audio, return_side_info=True)
    torch.testing.assert_close(output["codec"], codes)
    torch.testing.assert_close(output["wav"], codec.decode(codes, side_info))


@pytest.mark.parametrize("name", NORMALIZING)
@torch.no_grad()
def test_level_of_normalizing_codecs(name):
    codec = make_codec(name)
    audio = torch.randn(2, 1, 128)
    gains = torch.tensor([1.0, 0.01]).view(2, 1, 1)
    codes, side_info = codec.encode(audio, return_side_info=True)
    quiet_codes, quiet_side_info = codec.encode(audio * gains, return_side_info=True)
    # The level is in side_info, for each utterance, and not in the codes
    torch.testing.assert_close(quiet_codes, codes)
    expected = codec.decode(codes, side_info) * gains
    torch.testing.assert_close(codec.decode(quiet_codes, quiet_side_info), expected)

    # default_level replaces the input level when only the codes are available
    with_level = make_codec(name, default_level=0.05)
    with_level.load_state_dict(codec.state_dict())
    torch.testing.assert_close(with_level.decode(codes), codec.decode(codes) * 0.05)
    torch.testing.assert_close(
        with_level.decode(codes, side_info), codec.decode(codes, side_info)
    )


def test_default_level_needs_audio_normalize():
    with pytest.raises(ValueError, match="audio_normalize"):
        make_codec("funcodec", default_level=0.05)


@torch.no_grad()
def test_oracle_phase_needs_side_info():
    codec = make_codec("funcodec_oracle_phase")
    codes = codec.encode(torch.randn(1, 1, 128))
    with pytest.raises(ValueError, match="side_info"):
        codec.decode(codes)


@pytest.mark.parametrize("name", CODECS)
def test_audio_coding(name):
    model = ESPnetGANCodecModel(make_codec(name)).eval()
    audio = torch.randn(131)
    with patch(
        "espnet2.bin.gan_codec_inference.GANCodecTask.build_model_from_file",
        return_value=(model, argparse.Namespace(use_preprocessor=False)),
    ):
        coding = AudioCoding(target_bandwidth=1000)
        codes_only = AudioCoding(target_bandwidth=1000, use_side_info=False)
        if name != "wavervq":
            with pytest.raises(ValueError, match="non-iterative"):
                AudioCoding(target_iter=2)
    output = coding(audio)
    assert output["resyn_audio"].shape == audio.shape
    encoded = coding(audio, encode_only=True)
    assert set(encoded) == {"codes", "side_info"}
    decoded = coding.decode(**encoded)["resyn_audio"]
    torch.testing.assert_close(decoded.view(-1), output["resyn_audio"])
    if name in CODES_ONLY:
        with torch.no_grad():
            expected = model.decode(encoded["codes"]).view(-1)
        torch.testing.assert_close(codes_only(audio)["resyn_audio"], expected)


def test_funcodec_bandwidth_uses_the_rate_of_code_frames():
    # 120 Hz / (hop 4 x time ratio 2) = 15 frames/s, and 2 bits per code
    codec = make_codec("funcodec_normalize_time")
    assert codec.generator.frame_rate == 15
    audio = torch.randn(1, 1, 128)
    for num_streams in (1, 2):
        codes = codec.encode(audio, target_bw=0.03 * num_streams + 0.001)
        assert codes.size(0) == num_streams


@pytest.mark.parametrize("dropout", [True, False])
@pytest.mark.parametrize("name", ["dac", "funcodec_normalize_time"])
def test_training_with_and_without_quantizer_dropout(name, dropout):
    codec = make_codec(name, quantizer_dropout=dropout).train()
    for forward_generator in (True, False):
        output = codec(torch.randn(2, 128), forward_generator=forward_generator)
        assert torch.isfinite(output["loss"])
        output["loss"].backward()
    grads = [p.grad for p in codec.generator.encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
