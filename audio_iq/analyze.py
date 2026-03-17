from dataclasses import dataclass
from typing import Dict, List, Literal

from audinterface.core import segment
import numpy as np
from loguru import logger
from scipy import stats
import pandas as pd

from audio_defs import ConversationFeatures, SpeakerFeatures, UtteranceFeatures
from anomalies_cc import main as detect_anomalies

# =============================================================================
# Configuration
# =============================================================================

ANOMALY_THRESHOLD = 2.0  # Standard deviations
INTERRUPTION_THRESHOLD = 0.1  # Seconds - gaps below this are interruptions
ESCALATION_SLOPE_THRESHOLD = 0.2  # σ per minute


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class UtteranceAnomaly:
    """Anomaly record for a single utterance."""
    start_time: float
    end_time: float
    speaker_id: str
    interpretation: str
    severity: float

@dataclass
class SpeakerTrend:
    """Temporal trend for a speaker's features."""
    pitch_slope: float | None = None  # σ per minute
    loudness_slope: float | None = None
    trend_label: str = "stable"


@dataclass
class SpeakerSummary:
    """Aggregated analysis for a speaker."""
    speaker_id: str
    talk_time: float
    talk_ratio: float
    utterance_count: int
    speech_rate: float | None
    jitter: float | None
    shimmer: float | None
    hnr: float | None
    voice_quality_label: str
    trend: SpeakerTrend


@dataclass
class DynamicsSummary:
    """Conversation-level dynamics."""
    mean_turn_latency: float
    min_turn_latency: float
    max_turn_latency: float
    interruption_count: int
    interruption_rate: float
    interruptions_by_speaker: dict[str, int]
    accommodation_r: float | None
    accommodation_label: str
    anomaly_count: int


# =============================================================================
# Anomaly Detection
# =============================================================================

def compute_speaker_baselines(sf: SpeakerFeatures) -> dict[str, tuple[float, float]]:
    """Compute mean and std for each feature across a speaker's utterances."""
    features = {
        "pitch": [
            u.acoustic.pitch_mean for u in sf.utterances
            if u.acoustic.pitch_mean is not None
        ],
        "loudness": [
            u.acoustic.loudness_mean for u in sf.utterances
            if u.acoustic.loudness_mean is not None
        ],
        "jitter": [
            u.acoustic.jitter for u in sf.utterances
            if u.acoustic.jitter is not None
        ],
        "shimmer": [
            u.acoustic.shimmer for u in sf.utterances
            if u.acoustic.shimmer is not None
        ],
        "hnr": [
            u.acoustic.hnr for u in sf.utterances
            if u.acoustic.hnr is not None
        ],
        "speech_rate": [
            u.speech_rate_wpm for u in sf.utterances
            if u.speech_rate_wpm is not None
        ],
    }

    baselines = {}
    for name, values in features.items():
        if len(values) >= 2:
            baselines[name] = (float(np.mean(values)), float(np.std(values)))

    return baselines


# =============================================================================
# Temporal Dynamics
# =============================================================================

def compute_feature_slope(
    utterances: list[UtteranceFeatures],
    feature: Literal["pitch", "loudness"],
    baseline_mean: float,
    baseline_std: float,
) -> float | None:
    """Compute slope of normalized feature over time (σ per minute)."""
    times = []
    values = []

    for utt in utterances:
        if feature == "pitch":
            val = utt.acoustic.pitch_mean
        else:
            val = utt.acoustic.loudness_mean

        if val is not None:
            times.append(utt.segment.start)
            norm_val = (val - baseline_mean) / baseline_std if baseline_std > 1e-6 else 0
            values.append(norm_val)

    if len(times) < 3:
        return None

    # Convert to minutes
    times_min = [t / 60 for t in times]

    slope, _, _, _, _ = stats.linregress(times_min, values)
    return float(slope)


def compute_speaker_trend(sf: SpeakerFeatures) -> SpeakerTrend:
    """Compute temporal trends for a speaker."""
    trend = SpeakerTrend()

    # Get baselines
    pitches = [
        u.acoustic.pitch_mean for u in sf.utterances
        if u.acoustic.pitch_mean is not None
    ]
    loudnesses = [
        u.acoustic.loudness_mean for u in sf.utterances
        if u.acoustic.loudness_mean is not None
    ]

    if len(pitches) >= 3:
        pitch_mean, pitch_std = np.mean(pitches), np.std(pitches)
        if pitch_std > 1e-6:
            trend.pitch_slope = compute_feature_slope(
                sf.utterances, "pitch", pitch_mean, pitch_std,
            )

    if len(loudnesses) >= 3:
        loud_mean, loud_std = np.mean(loudnesses), np.std(loudnesses)
        if loud_std > 1e-6:
            trend.loudness_slope = compute_feature_slope(
                sf.utterances, "loudness", loud_mean, loud_std,
            )

    # Determine trend label
    pitch_escalating = (
        trend.pitch_slope is not None
        and trend.pitch_slope > ESCALATION_SLOPE_THRESHOLD
    )
    loud_escalating = (
        trend.loudness_slope is not None
        and trend.loudness_slope > ESCALATION_SLOPE_THRESHOLD
    )
    pitch_deescalating = (
        trend.pitch_slope is not None
        and trend.pitch_slope < -ESCALATION_SLOPE_THRESHOLD
    )
    loud_deescalating = (
        trend.loudness_slope is not None
        and trend.loudness_slope < -ESCALATION_SLOPE_THRESHOLD
    )

    escalating = pitch_escalating or loud_escalating
    de_escalating = pitch_deescalating or loud_deescalating

    if escalating and de_escalating:
        trend.trend_label = "mixed"
    elif escalating:
        trend.trend_label = "escalating"
    elif de_escalating:
        trend.trend_label = "de-escalating"
    else:
        trend.trend_label = "stable"

    return trend


# =============================================================================
# Speaker Comparison
# =============================================================================

@dataclass
class TurnTransition:
    """Information about a turn transition."""
    latency: float
    prev_speaker: str
    curr_speaker: str

    @property
    def is_interruption(self) -> bool:
        return self.latency < INTERRUPTION_THRESHOLD


def compute_turn_transitions(conv: ConversationFeatures) -> list[TurnTransition]:
    """Compute turn transitions with speaker info."""
    # Collect all utterances with speaker IDs
    all_utterances: list[tuple[str, object]] = []
    for speaker_id, sf in conv.speakers.items():
        for utt in sf.utterances:
            all_utterances.append((speaker_id, utt))

    all_utterances.sort(key=lambda x: x[1].segment.start)

    transitions = []
    for i in range(1, len(all_utterances)):
        prev_speaker, prev_utt = all_utterances[i - 1]
        curr_speaker, curr_utt = all_utterances[i]
        gap = curr_utt.segment.start - prev_utt.segment.end

        transitions.append(TurnTransition(
            latency=gap,
            prev_speaker=prev_speaker,
            curr_speaker=curr_speaker,
        ))

    return transitions


def compute_accommodation(conv: ConversationFeatures) -> float | None:
    """
    Compute accommodation as correlation between speakers' pitch trajectories.
    Uses time-aligned comparison.
    """
    speakers = list(conv.speakers.keys())
    if len(speakers) != 2:
        return None

    # Get all utterances with timestamps and pitch
    speaker_data: dict[str, list[tuple[float, float]]] = {s: [] for s in speakers}

    for speaker_id, sf in conv.speakers.items():
        for utt in sf.utterances:
            if utt.acoustic.pitch_mean is not None:
                speaker_data[speaker_id].append(
                    (utt.segment.start, utt.acoustic.pitch_mean)
                )

    # Need enough data points
    if any(len(v) < 3 for v in speaker_data.values()):
        return None

    # Compute mean pitch in time windows and correlate
    # Simple approach: correlate sequential means
    s1, s2 = speakers
    pitches_1 = [p for _, p in sorted(speaker_data[s1])]
    pitches_2 = [p for _, p in sorted(speaker_data[s2])]

    # Normalize each speaker's pitches
    p1_norm = (np.array(pitches_1) - np.mean(pitches_1)) / (np.std(pitches_1) + 1e-6)
    p2_norm = (np.array(pitches_2) - np.mean(pitches_2)) / (np.std(pitches_2) + 1e-6)

    # Resample to same length for correlation
    min_len = min(len(p1_norm), len(p2_norm))
    if min_len < 3:
        return None

    # Use linear interpolation to align
    p1_resampled = np.interp(
        np.linspace(0, 1, min_len),
        np.linspace(0, 1, len(p1_norm)),
        p1_norm,
    )
    p2_resampled = np.interp(
        np.linspace(0, 1, min_len),
        np.linspace(0, 1, len(p2_norm)),
        p2_norm,
    )

    r, _ = stats.pearsonr(p1_resampled, p2_resampled)
    return float(r)


def get_accommodation_label(r: float | None) -> str:
    """Interpret accommodation correlation."""
    if r is None:
        return "insufficient data"
    if r > 0.5:
        return "high — speakers converging"
    if r > 0.2:
        return "moderate"
    if r > -0.2:
        return "low — speakers independent"
    return "negative — speakers diverging"


# =============================================================================
# Voice Quality Assessment
# =============================================================================

def assess_voice_quality(sf: SpeakerFeatures) -> str:
    """Assess overall voice quality from jitter, shimmer, HNR."""
    issues = []

    # Typical healthy ranges
    if sf.mean_jitter is not None and sf.mean_jitter > 1.5:
        issues.append("elevated jitter")
    if sf.mean_shimmer is not None and sf.mean_shimmer > 4.0:
        issues.append("elevated shimmer")
    if sf.mean_hnr is not None and sf.mean_hnr < 7:
        issues.append("low HNR")

    if not issues:
        return "healthy"
    if len(issues) == 1:
        return issues[0]
    if len(issues) >= 2:
        return f"strained ({', '.join(issues)})"

    return "unknown"


# =============================================================================
# Main Analysis
# =============================================================================

def analyze_conversation(conv: ConversationFeatures, lld: pd.DataFrame, udf: pd.DataFrame, roles: Dict[str,str]) -> str:
    """
    Analyze conversation and log findings.
    Returns total anomaly count.
    """
    all_anomalies: Dict[str, List[UtteranceAnomaly]] = {}
    speaker_summaries: list[SpeakerSummary] = []

    transcript_starts = udf.groupby('speaker')['start'].min() + 10
    lld_latestart = lld[lld['mean_time'] > lld['speaker'].map(transcript_starts)]
    raw_anomalies = detect_anomalies(lld_latestart)
    # Per-speaker analysis
    def softmax(x: np.ndarray):
        z = np.exp(x - x.max(axis=-1, keepdims=True))
        return z/z.sum(axis=-1, keepdims=True)
    for speaker_id, sf in conv.speakers.items():
        anomalies: pd.DataFrame = raw_anomalies[speaker_id]
        anomalies['priority'] = softmax(anomalies['severity_index (ASI)'].values) * anomalies['duration_sec']
        anomalies = anomalies.sort_values('priority')

        # print(anomalies[['speaker', 'start_mmss', 'end_mmss', 'duration_sec', 'severity_index (ASI)', 'priority', 'type']].to_string())
        # TODO: this is very very heuristic
        anomalies = anomalies[anomalies['priority'] > 0.5].sort_values('start')

        for _,a in anomalies.iterrows():
            # anomaly_str = ", ".join(str(a) for a in anomalies)
            utt = UtteranceAnomaly(
                start_time=a['start_mmss'],
                end_time=a['end_mmss'],
                speaker_id=speaker_id,
                severity=a['priority'],
                interpretation=a['type']
            )
            all_anomalies[speaker_id].append(utt)
            logger.warning(
                f"[ANOMALY] {utt.start_time} - {utt.end_time} {speaker_id} [{roles[speaker_id]}]: "
                f"{utt.severity} — {utt.interpretation}"
            )

        # Compute trend
        trend = compute_speaker_trend(sf)

        talk_ratio = (
            sf.total_speech_duration / conv.total_duration
            if conv.total_duration > 0 else 0
        )

        # Build summary
        speaker_summaries.append(SpeakerSummary(
            speaker_id=speaker_id,
            talk_time=sf.total_speech_duration,
            talk_ratio=talk_ratio,
            utterance_count=len(sf.utterances),
            speech_rate=sf.mean_speech_rate,
            jitter=sf.mean_jitter,
            shimmer=sf.mean_shimmer,
            hnr=sf.mean_hnr,
            voice_quality_label=assess_voice_quality(sf),
            trend=trend,
        ))

    # Conversation dynamics
    transitions = compute_turn_transitions(conv)
    latencies = [t.latency for t in transitions]

    # Count interruptions per speaker (interrupter is curr_speaker)
    interruptions_by_speaker: dict[str, int] = {}
    for t in transitions:
        if t.is_interruption:
            interruptions_by_speaker[t.curr_speaker] = (
                interruptions_by_speaker.get(t.curr_speaker, 0) + 1
            )

    total_interruptions = sum(interruptions_by_speaker.values())
    accommodation_r = compute_accommodation(conv)

    dynamics = DynamicsSummary(
        mean_turn_latency=float(np.mean(latencies)) if latencies else 0,
        min_turn_latency=float(np.min(latencies)) if latencies else 0,
        max_turn_latency=float(np.max(latencies)) if latencies else 0,
        interruption_count=total_interruptions,
        interruption_rate=total_interruptions / len(latencies) if latencies else 0,
        interruptions_by_speaker=interruptions_by_speaker,
        accommodation_r=accommodation_r,
        accommodation_label=get_accommodation_label(accommodation_r),
        anomaly_count=len(all_anomalies),
    )

    # Log summary
    _log_summary(conv, speaker_summaries, dynamics)

    return _html_summary(conv, speaker_summaries, dynamics, all_anomalies, roles)


def _log_summary(
    conv: ConversationFeatures,
    speakers: list[SpeakerSummary],
    dynamics: DynamicsSummary,
) -> list[str]:
    """Log the conversation summary."""
    divider = "═" * 70

    lines = [
        "",
        divider,
        "CONVERSATION ANALYSIS",
        divider,
        f"Duration: {conv.total_duration:.1f}s | Turns: {conv.total_turns} | "
        f"Speakers: {len(speakers)}",
        "",
    ]

    # Speaker summaries
    for s in speakers:
        lines.append(s.speaker_id)
        lines.append(
            f"  Talk time: {s.talk_time:.1f}s ({s.talk_ratio * 100:.0f}%) | "
            f"Utterances: {s.utterance_count} | "
            f"Speech rate: {s.speech_rate:.0f} WPM" if s.speech_rate else
            f"  Talk time: {s.talk_time:.1f}s ({s.talk_ratio * 100:.0f}%) | "
            f"Utterances: {s.utterance_count} | "
            f"Speech rate: N/A"
        )

        # Voice quality line
        if s.jitter is not None and s.shimmer is not None and s.hnr is not None:
            lines.append(
                f"  Voice quality: Jitter {s.jitter:.1f}%, Shimmer {s.shimmer:.1f} dB, "
                f"HNR {s.hnr:.1f} dB — {s.voice_quality_label}"
            )
        else:
            lines.append("  Voice quality: insufficient data")

        # Trend line
        trend_detail = ""
        if s.trend.pitch_slope is not None:
            trend_detail += f"pitch {s.trend.pitch_slope:+.2f}σ/min"
        if s.trend.loudness_slope is not None:
            if trend_detail:
                trend_detail += ", "
            trend_detail += f"loudness {s.trend.loudness_slope:+.2f}σ/min"

        if trend_detail:
            trend_str = f"  Trend: {s.trend.trend_label.capitalize()} ({trend_detail})"
            lines.append(trend_str)
        else:
            lines.append(f"  Trend: {s.trend.trend_label.capitalize()}")

        lines.append("")

    # Dynamics section
    lines.append("DYNAMICS")
    lines.append(
        f"  Turn latency: {dynamics.mean_turn_latency:.2f}s mean "
        f"(range: {dynamics.min_turn_latency:.2f}s – {dynamics.max_turn_latency:.2f}s)"
    )

    # Interruptions with per-speaker breakdown
    interruption_line = (
        f"  Interruptions: {dynamics.interruption_count} of {conv.total_turns} turns "
        f"({dynamics.interruption_rate * 100:.1f}%)"
    )
    if dynamics.interruptions_by_speaker:
        breakdown = ", ".join(
            f"{spk}: {count}"
            for spk, count in sorted(dynamics.interruptions_by_speaker.items())
        )
        interruption_line += f" — {breakdown}"
    lines.append(interruption_line)

    lines.append(f"  Accommodation: {dynamics.accommodation_label}")
    if dynamics.accommodation_r is not None:
        lines[-1] += f" (r={dynamics.accommodation_r:.2f})"
    lines.append(f"  Anomalies detected: {dynamics.anomaly_count}")
    lines.append(divider)

    # Log as single block
    logger.info("\n".join(lines))
    return lines

import html
from typing import List

def _html_summary(
    conv: ConversationFeatures,
    speakers: List[SpeakerSummary],
    dynamics: DynamicsSummary,
    anomalies: Dict[str, UtteranceAnomaly],
    roles: Dict[str, str]
) -> str:
    """
    Generates a standalone HTML dashboard visualizing the conversation analysis.
    Matches the 'SaaS Dashboard' aesthetic (Slate/Rose palette).
    """

    # --- 1. CSS Styles ---
    # Defines the grid layout, cards, typography, and badges.
    css = """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        .qa-container {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #f8fafc; /* Slate 50 */
            color: #0f172a; /* Slate 900 */
            padding: 2rem;
            max-width: 1000px;
            margin: 0 auto;
            box-sizing: border-box;
            line-height: 1.5;
        }
        
        .qa-container * { box-sizing: border-box; }

        /* Grids */
        .qa-grid-overview { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
        .qa-grid-speakers { display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.5rem; margin-bottom: 2rem; }
        .qa-grid-dynamics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1rem; }

        /* Typography */
        .qa-section-header {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 700;
            color: #64748b; /* Slate 500 */
            margin-bottom: 0.75rem;
        }

        .qa-card-label {
            font-size: 0.7rem;
            text-transform: uppercase;
            font-weight: 600;
            color: #64748b;
            margin-bottom: 0.25rem;
        }

        .qa-metric-large { font-size: 1.5rem; font-weight: 600; color: #0f172a; }
        .qa-metric-text { font-size: 1.125rem; font-weight: 600; color: #0f172a; }

        /* Cards */
        .qa-card {
            background: #ffffff;
            border: 1px solid #e2e8f0; /* Slate 200 */
            border-radius: 8px;
            padding: 1.25rem;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
            display: flex;
            flex-direction: column;
            justify-content: center;
        }

        /* Speaker Card Specifics */
        .qa-speaker-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 1.5rem;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
        }

        .qa-speaker-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #f1f5f9;
        }

        .qa-speaker-name { font-size: 1rem; font-weight: 700; color: #0f172a; }
        
        .qa-badge-role {
            font-size: 0.7rem;
            background: #f1f5f9;
            color: #475569;
            padding: 2px 8px;
            border-radius: 12px;
            font-weight: 500;
        }

        .qa-stat-row {
            display: flex;
            justify-content: space-between;
            margin-bottom: 0.75rem;
            font-size: 0.875rem;
        }
        .qa-stat-row:last-child { margin-bottom: 0; }
        
        .qa-stat-label { color: #64748b; }
        .qa-stat-value { font-weight: 600; color: #334155; text-align: right; max-width: 60%; }
        
        /* Helpers for values */
        .text-trend-up { color: #d97706; } /* Amber 600 */
        .text-trend-stable { color: #059669; } /* Emerald 600 */
        .text-trend-down { color: #2563eb; } /* Blue 600 */

        /* Anomalies Table */
        .qa-table-wrapper {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
        }

        .qa-table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
        
        .qa-table th {
            text-align: left;
            padding: 0.75rem 1.5rem;
            font-size: 0.7rem;
            text-transform: uppercase;
            font-weight: 600;
            color: #64748b;
            background: #f8fafc;
            border-bottom: 1px solid #e2e8f0;
        }
        
        .qa-table td {
            padding: 1rem 1.5rem;
            border-bottom: 1px solid #f1f5f9;
            color: #334155;
            vertical-align: top;
        }
        .qa-table tr:last-child td { border-bottom: none; }

        .qa-time { font-family: monospace; color: #2563eb; font-weight: 600; }
        
        /* Anomaly Flags (Pills) */
        .qa-flag-list { display: flex; gap: 0.5rem; flex-wrap: wrap; }
        
        .qa-flag {
            display: inline-flex;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: #ffe4e6; /* Rose 100 */
            color: #e11d48; /* Rose 600 */
            border: 1px solid #fecdd3;
            white-space: nowrap;
        }
        
        @media (max-width: 768px) {
            .qa-grid-overview, .qa-grid-speakers, .qa-grid-dynamics { grid-template-columns: 1fr; }
        }
    </style>
    """

    # --- 2. Top Overview Cards ---
    overview_html = f"""
    <div class="qa-section-header">Conversation Overview</div>
    <div class="qa-grid-overview">
        <div class="qa-card">
            <div class="qa-card-label">Duration</div>
            <div class="qa-metric-large">{conv.total_duration:.1f}s</div>
        </div>
        <div class="qa-card">
            <div class="qa-card-label">Turns</div>
            <div class="qa-metric-large">{conv.total_turns}</div>
        </div>
        <div class="qa-card">
            <div class="qa-card-label">Speakers</div>
            <div class="qa-metric-large">{len(speakers)}</div>
        </div>
        <div class="qa-card">
            <div class="qa-card-label">Anomalies</div>
            <div class="qa-metric-large" style="color: #e11d48;">{len(anomalies)} Found</div>
        </div>
    </div>
    """

    # --- 3. Speaker Analysis Cards ---
    speaker_cards = []
    
    # Heuristic: Assign roles based on order if not present in ID
    # 0 -> Customer, 1 -> Agent is a common convention, or generic "Participant"

    for spk in speakers:
        # Determine Role Label
        role_label = roles[spk.speaker_id]
        
        # Format Trend String: "Escalating (pitch +0.18σ/min...)"
        trend_details = []
        if spk.trend.pitch_slope is not None:
            trend_details.append(f"pitch {spk.trend.pitch_slope:+.2f}σ")
        if spk.trend.loudness_slope is not None:
            trend_details.append(f"loudness {spk.trend.loudness_slope:+.2f}σ")
        
        trend_detail_str = f"({', '.join(trend_details)})" if trend_details else ""
        full_trend_str = f"{spk.trend.trend_label.capitalize()} {trend_detail_str}"
        
        # Trend Color Logic
        trend_cls = "text-trend-stable"
        if "escalating" in spk.trend.trend_label.lower():
            trend_cls = "text-trend-up"
        
        # Format Voice Quality String
        vq_parts = []
        if spk.jitter is not None: vq_parts.append(f"Jitter {spk.jitter:.1f}%")
        if spk.shimmer is not None: vq_parts.append(f"Shimmer {spk.shimmer:.1f}dB")
        if spk.hnr is not None: vq_parts.append(f"HNR {spk.hnr:.1f}dB")
        
        vq_detail = ", ".join(vq_parts)
        vq_full = f"{vq_detail} — <em style='background:#fffbeb; color:#b45309; padding:0 4px; border-radius:4px; font-style:normal;'>{spk.voice_quality_label}</em>"

        card = f"""
        <div class="qa-speaker-card">
            <div class="qa-speaker-header">
                <div class="qa-speaker-name">{html.escape(role_label)}</div>
                <div class="qa-badge-role">{html.escape(spk.speaker_id)}</div>
            </div>
            
            <div class="qa-stat-row">
                <span class="qa-stat-label">Talk Time</span>
                <span class="qa-stat-value">{spk.talk_time:.1f}s ({spk.talk_ratio:.0%})</span>
            </div>
            <div class="qa-stat-row">
                <span class="qa-stat-label">Utterances</span>
                <span class="qa-stat-value">{spk.utterance_count}</span>
            </div>
            <div class="qa-stat-row">
                <span class="qa-stat-label">Speech Rate</span>
                <span class="qa-stat-value">{spk.speech_rate:.0f} WPM</span>
            </div>
            <div class="qa-stat-row">
                <span class="qa-stat-label">Voice Quality</span>
                <span class="qa-stat-value" style="font-weight:400; font-size:0.8rem;">{vq_full}</span>
            </div>
            <div class="qa-stat-row">
                <span class="qa-stat-label">Trend</span>
                <span class="qa-stat-value {trend_cls}">{html.escape(full_trend_str)}</span>
            </div>
        </div>
        """
        speaker_cards.append(card)

    speakers_section = f"""
    <div class="qa-section-header">Speaker Analysis</div>
    <div class="qa-grid-speakers">
        {''.join(speaker_cards)}
    </div>
    """

    # --- 4. Dynamics & Anomalies Section ---
    
    # Dynamics Cards
    dynamics_html = f"""
    <div class="qa-section-header">Dynamics & Anomalies</div>
    <div class="qa-grid-dynamics">
        <div class="qa-card">
            <div class="qa-card-label">Turn Latency</div>
            <div class="qa-metric-large">{dynamics.mean_turn_latency:.2f}s</div>
        </div>
        <div class="qa-card">
            <div class="qa-card-label">Interruptions</div>
            <div class="qa-metric-large">{dynamics.interruption_rate:.1%}</div>
        </div>
        <div class="qa-card">
            <div class="qa-card-label">Accommodation</div>
            <div class="qa-metric-text">
                {html.escape(dynamics.accommodation_label)}
                <span style="color:#64748b; font-weight:400; font-size:0.9rem;">(r={dynamics.accommodation_r:.2f})</span>
            </div>
        </div>
    </div>
    """

    # Anomalies Table
    table_rows = []
    for anomaly in anomalies:
        text = f"{anomaly.interpretation}"
        flags_html = f'<span class="qa-flag">{html.escape(text)}</span>'
        
        row = f"""
        <tr>
            <td class="qa-time">{anomaly.start_time} - {anomaly.end_time}</td>
            <td>{html.escape(roles[anomaly.speaker_id])}</td>
            <td><div class="qa-flag-list">{flags_html}</div></td>
            <td>{html.escape(f"{anomaly.severity:.2f}")}</td>
        </tr>
        """
        table_rows.append(row)

    anomalies_table = f"""
    <div class="qa-table-wrapper">
        <table class="qa-table">
            <thead>
                <tr>
                    <th style="width: 100px;">Time</th>
                    <th style="width: 150px;">Speaker</th>
                    <th>Detected Emotion</th>
                    <th style="width: 250px;">Severity</th>
                </tr>
            </thead>
            <tbody>
                {''.join(table_rows)}
            </tbody>
        </table>
    </div>
    """

    # --- 5. Assemble Final HTML ---
    return f"""
    <div class="qa-container">
        {css}
        {overview_html}
        {speakers_section}
        {dynamics_html}
        {anomalies_table}
    </div>
    """