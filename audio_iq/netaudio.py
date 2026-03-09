from io import BytesIO
from typing import BinaryIO, Dict, Tuple
import torch
import torchaudio
from torchcodec.decoders import AudioDecoder
from torchcodec.encoders import AudioEncoder
import struct

# RECVD: b'\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00isommp42\x00\x00\x0cwfree\x00\x00\x00\x00\x00\x00\x00\x00'
# also check if incoming audio is actually single channel
def detect_sample_rate(packet: bytearray) -> int | None:
    """Detect sample rate from audio packet."""
    print(f"RECVD: {bytes(packet[:40])}")
    if packet[:4] == b"RIFF" and packet[8:12] == b"WAVE":
        if packet[12:16] == b"JUNK":
            fmt_pos = packet.find(b"fmt ", 12)
            packet[12:] = packet[fmt_pos:]
        sample_rate = struct.unpack("<I", packet[24:28])[0]
        num_channels = struct.unpack("<H", packet[22:24])[0]
        bits_per_sample = struct.unpack("<H", packet[34:36])[0]

        print(f"Format: WAV, {num_channels} channels, @ {sample_rate} Hz, {bits_per_sample} bits/sample")
        return sample_rate

    return None

resamplers: Dict[int, torchaudio.transforms.Resample] = {}


def convert_buffer_to_waveform(
    buf: BinaryIO | bytes, sample_rate: int | None = None, out_channels: int | None = None
) -> Tuple[torch.Tensor, int]:
    """Converts given bytes/readable buffer to a waveform and resamples it to 16kHz"""
    decoded_samples = AudioDecoder(buf, num_channels=out_channels).get_all_samples()  # pyright: ignore
    if sample_rate:
        assert decoded_samples.sample_rate == sample_rate
    sample_rate = decoded_samples.sample_rate
    if sample_rate not in resamplers:
        resamplers[sample_rate] = torchaudio.transforms.Resample(sample_rate, 16000)
    resampled_waveform = resamplers[sample_rate](decoded_samples.data.squeeze(0))
    return resampled_waveform, sample_rate

def convert_waveform_to_buffer(
    wv: torch.Tensor, sample_rate: int | None = None
) -> bytes:
    """Converts given waveform in 16kHz to a readable buffer"""
    encoded_samples = AudioEncoder(wv, sample_rate=16000)

    with BytesIO() as buf:
        encoded_samples.to_file_like(buf, format='wav', sample_rate=sample_rate)
        res = buf.getvalue()

    return res
