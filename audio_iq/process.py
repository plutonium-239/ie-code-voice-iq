import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import opensmile
import orjson
import pandas as pd
from loguru import logger
from netaudio import convert_buffer_to_waveform
from analyze import analyze_conversation

from audio_defs import ConversationFeatures, SpeakerFeatures, UtteranceFeatures, AcousticFeatures, AcousticLLD, TranscribedSegment, PauseFeatures
from visualize import generate_dashboard

# =============================================================================
# Feature Extraction
# =============================================================================

class FeatureExtractor:
    """Extract acoustic features using OpenSMILE."""

    def __init__(self, acoustic_features_file: Path, sample_rate: int = 16000):
        self.sample_rate = sample_rate

        # Use eGeMAPSv02 - standard feature set for speech analysis
        # Includes F0, loudness, jitter, shimmer, HNR, spectral features
        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
        self.smile_functionals = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )

        with open(acoustic_features_file) as f:
            self.lld_features: List[AcousticLLD] = orjson.loads(f.read())
        self.feature_map = {
            "F0semitoneFrom27.5Hz_sma3nz_amean": "pitch_mean",
            "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": "pitch_std",
            "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": "pitch_min",
            "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": "pitch_max",
            "loudness_sma3_amean": "loudness_mean",
            "loudness_sma3_stddevNorm": "loudness_std",
            "jitterLocal_sma3nz_amean": "jitter",
            "shimmerLocaldB_sma3nz_amean": "shimmer",
            "HNRdBACF_sma3nz_amean": "hnr",
            "spectralFlux_sma3_amean": "spectral_flux",
        }

    def extract(
        self,
        audio: np.ndarray,
    ) -> Optional[pd.DataFrame]:
        """Extract features from a segment of audio."""

        if len(audio) < self.sample_rate * 0.1:  # Less than 100ms
            return None

        try:
            features = self.smile.process_signal(audio, self.sample_rate)[[k['openSMILE Name'] for k in self.lld_features]]
            features['mean_time'] = pd.Series(np.mean(features.index.levels, axis=0)).dt.total_seconds().values
            return features
        except Exception as e:
            logger.warning(f"Feature extraction failed for audio : {e}")
            return None

    def make_acoustic_segment(self, features: pd.DataFrame) -> AcousticFeatures:
        segment_features = {
            "F0semitoneFrom27.5Hz_sma3nz_amean": features['F0semitoneFrom27.5Hz_sma3nz'].mean(),
            "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": features['F0semitoneFrom27.5Hz_sma3nz'].std(),
            "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": features['F0semitoneFrom27.5Hz_sma3nz'].quantile(0.2),
            "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": features['F0semitoneFrom27.5Hz_sma3nz'].quantile(0.8),
            "loudness_sma3_amean": features['Loudness_sma3'].mean(),
            "loudness_sma3_stddevNorm": features['Loudness_sma3'].std(),
            "jitterLocal_sma3nz_amean": features['jitterLocal_sma3nz'].mean(),
            "shimmerLocaldB_sma3nz_amean": features['shimmerLocaldB_sma3nz'].mean(),
            "HNRdBACF_sma3nz_amean": features['HNRdBACF_sma3nz'].mean(),
            "spectralFlux_sma3_amean": features['spectralFlux_sma3'].mean(),
        }
        zero_invalid = {
            "pitch_mean", "pitch_std", "pitch_min", "pitch_max",
            "jitter", "shimmer", "hnr",
        }
        
        result = {}
        for smile_name, our_name in self.feature_map.items():
            val = segment_features[smile_name].item()
            # Treat NaN or invalid 0 as None
            if np.isnan(val):
                result[our_name] = None
            elif val == 0 and our_name in zero_invalid:
                result[our_name] = None
            else:
                result[our_name] = float(val)

        return AcousticFeatures(**result)

# =============================================================================
# Processing Pipeline
# =============================================================================

def load_transcript(path: Path) -> list[TranscribedSegment]:
    """Load and normalize transcript segments."""
    with open(path) as f:
        data = json.load(f)

    segments = []
    for item in data:
        # Speaker is a tuple of (SPEAKER_A/SPEAKER_B, utterance_id)
        speaker_raw = item.get("speaker")
        if isinstance(speaker_raw, list) and len(speaker_raw) == 2:
            speaker = (speaker_raw[0], speaker_raw[1])
        else:
            speaker = None

        segments.append(TranscribedSegment(
            start=item["start"],
            end=item["end"],
            text=item["text"].strip(),
            speaker=speaker,
        ))

    return segments


def compute_pauses(
    segments: list[TranscribedSegment],
    same_speaker_only: bool = False,
) -> PauseFeatures:
    """Compute pause features from segment gaps."""
    if len(segments) < 2:
        return PauseFeatures()

    pause_durations = []

    for i in range(1, len(segments)):
        prev, curr = segments[i-1], segments[i]

        if same_speaker_only:
            prev_spk = prev.speaker[0] if prev.speaker else None
            curr_spk = curr.speaker[0] if curr.speaker else None
            if prev_spk != curr_spk:
                continue

        gap = curr.start - prev.end
        if gap > 0.1:  # Only count gaps > 100ms as pauses
            pause_durations.append(gap)

    if not pause_durations:
        return PauseFeatures()

    return PauseFeatures(
        count=len(pause_durations),
        total_duration=sum(pause_durations),
        mean_duration=float(np.mean(pause_durations)),
        max_duration=max(pause_durations),
    )


def process_conversation(
    audio_path: Path,
    transcript_path: Path,
    features_path: Path,
) -> ConversationFeatures:
    """Process a full conversation and extract all features."""

    # Load audio
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    waveform, _ = convert_buffer_to_waveform(audio_bytes)

    # Load transcript
    segments = load_transcript(transcript_path)

    # Initialize extractor
    extractor = FeatureExtractor(features_path, sample_rate=16000)

    # Group segments by speaker
    speaker_segments: dict[str, list[TranscribedSegment]] = {}
    for seg in segments:
        speaker_id = seg.speaker[0] if seg.speaker else "UNKNOWN"
        if speaker_id not in speaker_segments:
            speaker_segments[speaker_id] = []
        speaker_segments[speaker_id].append(seg)
    print(speaker_segments.keys())

    # Process each segment and collect by speaker
    speaker_features: dict[str, SpeakerFeatures] = {}
    low_level_features = []

    for i, (speaker_id, segs) in enumerate(speaker_segments.items()):
        speaker_features[speaker_id] = SpeakerFeatures(speaker_id=speaker_id)
        audio = waveform[i].numpy()

        features = extractor.extract(audio)
        assert features is not None, f"Failed to extract features for speaker {speaker_id}"
        features['speaker'] = speaker_id
        low_level_features.append(features)

        for seg in segs:
            segment_features: pd.DataFrame = features[(features['mean_time'] > seg.start) & (features['mean_time'] < seg.end)]
            if len(segment_features) == 0:
                continue
            acoustic = extractor.make_acoustic_segment(segment_features)
            utt = UtteranceFeatures(
                segment=seg,
                acoustic=acoustic,
                speech_rate_wpm=(seg.word_count / seg.duration * 60) if seg.duration > 0 else None,
            )

            speaker_features[speaker_id].utterances.append(utt)

    # Compute speaker baselines and normalize
    for speaker_id, sf_obj in speaker_features.items():
        pitches = [u.acoustic.pitch_mean for u in sf_obj.utterances if u.acoustic.pitch_mean]
        loudnesses = [u.acoustic.loudness_mean for u in sf_obj.utterances if u.acoustic.loudness_mean]
        jitters = [u.acoustic.jitter for u in sf_obj.utterances if u.acoustic.jitter]
        shimmers = [u.acoustic.shimmer for u in sf_obj.utterances if u.acoustic.shimmer]
        hnrs = [u.acoustic.hnr for u in sf_obj.utterances if u.acoustic.hnr]

        if pitches:
            sf_obj.pitch_baseline = float(np.mean(pitches))
            sf_obj.pitch_std = float(np.std(pitches)) if len(pitches) > 1 else 1.0

        if loudnesses:
            sf_obj.loudness_baseline = float(np.mean(loudnesses))
            sf_obj.loudness_std = float(np.std(loudnesses)) if len(loudnesses) > 1 else 1.0

        if jitters:
            sf_obj.mean_jitter = float(np.mean(jitters))
        if shimmers:
            sf_obj.mean_shimmer = float(np.mean(shimmers))
        if hnrs:
            sf_obj.mean_hnr = float(np.mean(hnrs))

        # Normalize utterances
        for utt in sf_obj.utterances:
            if utt.acoustic.pitch_mean and sf_obj.pitch_baseline and sf_obj.pitch_std:
                utt.pitch_norm = (utt.acoustic.pitch_mean - sf_obj.pitch_baseline) / sf_obj.pitch_std
            if utt.acoustic.loudness_mean and sf_obj.loudness_baseline and sf_obj.loudness_std:
                utt.loudness_norm = (utt.acoustic.loudness_mean - sf_obj.loudness_baseline) / sf_obj.loudness_std

        # Compute speaker-level pause features
        sf_obj.pauses = compute_pauses(
            sorted([u.segment for u in sf_obj.utterances], key=lambda s: s.start),
            same_speaker_only=True,
        )

        # Totals
        sf_obj.total_speech_duration = sum(u.segment.duration for u in sf_obj.utterances)
        sf_obj.total_words = sum(u.segment.word_count for u in sf_obj.utterances)
        if sf_obj.total_speech_duration > 0:
            sf_obj.mean_speech_rate = (sf_obj.total_words / sf_obj.total_speech_duration) * 60

    # Conversation-level features
    all_segments_sorted = sorted(segments, key=lambda s: s.start)

    conv = ConversationFeatures(
        speakers=speaker_features,
        low_level_features=low_level_features,
        total_turns=len(segments),
        mean_turn_duration=float(np.mean([s.duration for s in segments])),
        inter_speaker_pauses=compute_pauses(all_segments_sorted, same_speaker_only=False),
        total_duration=max(s.end for s in segments) if segments else 0.0,
    )

    return conv


# =============================================================================
# Output
# =============================================================================

def to_utterance_df(conv: ConversationFeatures) -> pd.DataFrame:
    """Convert utterance-level features to DataFrame."""
    rows = []
    for speaker_id, sf_obj in conv.speakers.items():
        for utt in sf_obj.utterances:
            rows.append({
                "speaker": speaker_id,
                "start": utt.segment.start,
                "end": utt.segment.end,
                "duration": utt.segment.duration,
                "text": utt.segment.text,
                "word_count": utt.segment.word_count,
                "speech_rate_wpm": utt.speech_rate_wpm,
                # Acoustic features
                "pitch_mean": utt.acoustic.pitch_mean,
                "pitch_std": utt.acoustic.pitch_std,
                "pitch_min": utt.acoustic.pitch_min,
                "pitch_max": utt.acoustic.pitch_max,
                "loudness_mean": utt.acoustic.loudness_mean,
                "loudness_std": utt.acoustic.loudness_std,
                "jitter": utt.acoustic.jitter,
                "shimmer": utt.acoustic.shimmer,
                "hnr": utt.acoustic.hnr,
                "spectral_flux": utt.acoustic.spectral_flux,
                # Normalized features
                "pitch_norm": utt.pitch_norm,
                "loudness_norm": utt.loudness_norm,
            })
    return pd.DataFrame(rows)


def to_speaker_df(conv: ConversationFeatures) -> pd.DataFrame:
    """Convert speaker-level features to DataFrame."""
    rows = []
    for speaker_id, sf_obj in conv.speakers.items():
        rows.append({
            "speaker": speaker_id,
            "total_speech_duration": sf_obj.total_speech_duration,
            "total_words": sf_obj.total_words,
            "mean_speech_rate": sf_obj.mean_speech_rate,
            "utterance_count": len(sf_obj.utterances),
            # Baselines
            "pitch_baseline": sf_obj.pitch_baseline,
            "pitch_std": sf_obj.pitch_std,
            "loudness_baseline": sf_obj.loudness_baseline,
            "loudness_std": sf_obj.loudness_std,
            # Voice quality
            "mean_jitter": sf_obj.mean_jitter,
            "mean_shimmer": sf_obj.mean_shimmer,
            "mean_hnr": sf_obj.mean_hnr,
            # Pauses
            "pause_count": sf_obj.pauses.count,
            "pause_total_duration": sf_obj.pauses.total_duration,
            "pause_mean_duration": sf_obj.pauses.mean_duration,
            "pause_max_duration": sf_obj.pauses.max_duration,
        })
    return pd.DataFrame(rows)


def to_conversation_df(conv: ConversationFeatures) -> pd.DataFrame:
    """Convert conversation-level features to DataFrame."""
    return pd.DataFrame([{
        "total_duration": conv.total_duration,
        "total_turns": conv.total_turns,
        "mean_turn_duration": conv.mean_turn_duration,
        "inter_speaker_pause_count": conv.inter_speaker_pauses.count,
        "inter_speaker_pause_total": conv.inter_speaker_pauses.total_duration,
        "inter_speaker_pause_mean": conv.inter_speaker_pauses.mean_duration,
        "inter_speaker_pause_max": conv.inter_speaker_pauses.max_duration,
    }])


# =============================================================================
# Main
# =============================================================================

def main(args):
    audio_path = Path(args.audio)
    transcript_path = Path(args.transcript)
    output_dir = Path(args.output)
    features_path = Path(args.acoustic_features)
    with open(args.acoustic_features) as f:
        features: List[AcousticLLD] = orjson.loads(f.read())

    logger.info(f"Processing audio: {audio_path}")
    logger.info(f"Transcript: {transcript_path}")

    conv = process_conversation(audio_path, transcript_path, features_path)

    logger.info(f"Extracted features for {conv.total_turns} turns, "
                f"{len(conv.speakers)} speakers, "
                f"{conv.total_duration:.1f}s total duration")

    # Create output directory if needed
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write CSVs
    utterance_df = to_utterance_df(conv)
    speaker_df = to_speaker_df(conv)
    conversation_df = to_conversation_df(conv)

    utterance_path = output_dir / "utterances.csv"
    speaker_path = output_dir / "speakers.csv"
    conversation_path = output_dir / "conversation.csv"
    lld_path = output_dir / "lld.parquet"
    analysis_path = output_dir / "analysis.html"

    utterance_df.to_csv(utterance_path, index=False)
    speaker_df.to_csv(speaker_path, index=False)
    conversation_df.to_csv(conversation_path, index=False)
    lld_df = pd.concat(conv.low_level_features)
    lld_df.to_parquet(lld_path)

    logger.info(f"Wrote {len(utterance_df)} utterances to {utterance_path}")
    logger.info(f"Wrote {len(speaker_df)} speakers to {speaker_path}")
    logger.info(f"Wrote conversation summary to {conversation_path}")
    logger.info(f"Wrote low level descriptors to {lld_path}")

    if not args.skip_analyze:
        # Run analysis
        with open(output_dir / "speaker_semantic_map.json") as f:
            roles = orjson.loads(f.read())
        analysis_html = analyze_conversation(conv, lld_df, utterance_df, roles)
        df = utterance_df[utterance_df.word_count >= 3]

        dashboard_html = generate_dashboard(lld_df, df, roles, features)
        with open(analysis_path, "w") as f:
            f.write(analysis_html + "\n\n" + dashboard_html)
        logger.info(f"Wrote conversation and audio analysis to {analysis_path}")
    return conv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract speech features from audio + transcript")
    parser.add_argument("audio", type=str, help="Path to audio file")
    parser.add_argument("transcript", type=str, help="Path to transcript JSON")
    parser.add_argument("acoustic_features", type=str, help="Path to the acoustic features JSON")
    parser.add_argument("-o", "--output", type=str, default="./output", help="Output directory")
    parser.add_argument("--skip_analyze", action=argparse.BooleanOptionalAction, help="Skip analysis")
    args = parser.parse_args()

    main(args)