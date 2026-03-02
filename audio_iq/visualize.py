import argparse
import re
from pathlib import Path
from typing import Dict, List
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly._subplots import _build_subplot_title_annotations
import plotly.express as px

import pandas as pd
import numpy as np
import orjson

from audio_defs import AcousticLLD

ANOMALY_THRESHOLD = 2.0


# def interleave(a, b):
#     c = np.empty((a.size + b.size,), dtype=a.dtype)
#     c[0::2] = a
#     c[1::2] = b
#     return c

class MetricDisplaySpecs:
    name: str
    color: str
    col_name: str


def interleave(*args):
    return np.ravel(np.column_stack(args))

def create_pitch_plot(df: pd.DataFrame, speaker: str) -> str:
    """Create pitch plot with jitter on secondary y-axis, showing full utterance segments."""

    speaker_df = df[df["speaker"] == speaker].sort_values("start")

    # Create segment data (start and end points for each utterance)
    pitch_x, pitch_y = [], []
    jitter_x, jitter_y = [], []

    for _, row in speaker_df.iterrows():
        if pd.notna(row["pitch_mean"]):
            pitch_x.extend([row["start"], row["end"], None])
            pitch_y.extend([row["pitch_mean"], row["pitch_mean"], None])
        if pd.notna(row["jitter"]):
            jitter_x.extend([row["start"], row["end"], None])
            jitter_y.extend([row["jitter"], row["jitter"], None])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=pitch_x,
            y=pitch_y,
            mode="lines",
            name="Pitch (st)",
            line={"color": "#636EFA", "width": 2},
            connectgaps=True,
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=jitter_x,
            y=jitter_y,
            mode="lines",
            name="Jitter (%)",
            line={"color": "#EF553B", "width": 2, "dash": "dot"},
            connectgaps=True,
        ),
        secondary_y=True,
    )

    fig.update_layout(
        margin={"l": 50, "r": 50, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
    )

    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Pitch (st)", secondary_y=False)
    fig.update_yaxes(title_text="Jitter (%)", secondary_y=True, showgrid=False)

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})

def create_metric_plot(df: pd.DataFrame, speaker: str, metric: MetricDisplaySpecs):
    return

def create_loudness_plot(df: pd.DataFrame, speaker: str) -> str:
    """Create loudness plot with shimmer on secondary y-axis, showing full utterance segments."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    speaker_df = df[df["speaker"] == speaker].sort_values("start")

    # Create segment data

    l = speaker_df.dropna(subset=['loudness_mean'])
    loudness_x = interleave(l.start, l.end)
    loudness_y = interleave(l.loudness_mean, l.loudness_mean)

    s = speaker_df.dropna(subset=['shimmer'])
    shimmer_x = interleave(s.start, s.end)
    shimmer_y = interleave(s.shimmer, s.shimmer)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    loudness = px.line(
        x=loudness_x, y=loudness_y, labels={"x": "Time (s)", "y": "Loudness"},
        markers=True, color_discrete_sequence=['#00CC96'], line_shape='spline'
    )
    shimmer = px.line(
        x=shimmer_x, y=shimmer_y, labels={"x": "Time (s)", "y": "Shimmer (dB)"},
        markers=True, color_discrete_sequence=['#FFA15A'], line_shape='spline', line_dash_sequence=['dot']
    )
    shimmer.update_traces(yaxis="y2")
    fig.add_traces(loudness.data + shimmer.data)
    fig.update_traces(line_width=2)

    fig.update_layout(
        margin={"l": 50, "r": 50, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
    )

    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Loudness", secondary_y=False)
    fig.update_yaxes(title_text="Shimmer (dB)", secondary_y=True, showgrid=False)

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})


def create_wpm_plot(df: pd.DataFrame, speaker: str) -> str:
    """Create WPM plot with area fill, showing full utterance segments."""
    import plotly.graph_objects as go

    speaker_df = df[df["speaker"] == speaker].sort_values("start")

    # Create segment data
    wpm_x, wpm_y = [], []
    for _, row in speaker_df.iterrows():
        if pd.notna(row["speech_rate_wpm"]):
            wpm_x.extend([row["start"], row["end"], None])
            wpm_y.extend([row["speech_rate_wpm"], row["speech_rate_wpm"], None])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=wpm_x,
            y=wpm_y,
            mode="lines",
            name="WPM",
            line={"color": "purple", "width": 2},
            fill="tozeroy",
            fillcolor="rgba(128, 0, 128, 0.2)",
            connectgaps=True,
        )
    )

    fig.update_layout(
        margin={"l": 50, "r": 20, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        autosize=True,
        xaxis_title="Time (s)",
        yaxis_title="WPM",
    )

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})


def create_anomalies_plot(df: pd.DataFrame, speaker: str) -> str:
    """Create normalized features with anomaly markers, showing full utterance segments."""
    import plotly.graph_objects as go

    speaker_df = df[df["speaker"] == speaker].sort_values("start").copy()

    # Consistent colors matching pitch and loudness plots
    PITCH_COLOR = "#636EFA"
    LOUDNESS_COLOR = "#00CC96"

    # Create segment data
    pitch_x, pitch_y = [], []
    loudness_x, loudness_y = [], []

    for _, row in speaker_df.iterrows():
        if pd.notna(row["pitch_norm"]):
            pitch_x.extend([row["start"], row["end"], None])
            pitch_y.extend([row["pitch_norm"], row["pitch_norm"], None])
        if pd.notna(row["loudness_norm"]):
            loudness_x.extend([row["start"], row["end"], None])
            loudness_y.extend([row["loudness_norm"], row["loudness_norm"], None])

    fig = go.Figure()

    # Pitch normalized
    fig.add_trace(
        go.Scatter(
            x=pitch_x,
            y=pitch_y,
            mode="lines",
            name="Pitch (σ)",
            line={"color": PITCH_COLOR, "width": 2},
            connectgaps=True,
        )
    )

    # Loudness normalized
    fig.add_trace(
        go.Scatter(
            x=loudness_x,
            y=loudness_y,
            mode="lines",
            name="Loudness (σ)",
            line={"color": LOUDNESS_COLOR, "width": 2},
            connectgaps=True,
        )
    )

    # Add threshold lines
    fig.add_hline(y=ANOMALY_THRESHOLD, line_dash="dash", line_color="red", opacity=0.5)
    fig.add_hline(y=-ANOMALY_THRESHOLD, line_dash="dash", line_color="red", opacity=0.5)

    # Mark pitch anomalies (at segment midpoints for visibility)
    pitch_anomalies = speaker_df[speaker_df["pitch_norm"].abs() > ANOMALY_THRESHOLD]
    if not pitch_anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=(pitch_anomalies["start"] + pitch_anomalies["end"]) / 2,
                y=pitch_anomalies["pitch_norm"],
                mode="markers",
                marker={"color": "red", "size": 14, "symbol": "x"},
                name="Anomaly",
                showlegend=True,
            )
        )

    # Mark loudness anomalies
    loudness_anomalies = speaker_df[speaker_df["loudness_norm"].abs() > ANOMALY_THRESHOLD]
    if not loudness_anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=(loudness_anomalies["start"] + loudness_anomalies["end"]) / 2,
                y=loudness_anomalies["loudness_norm"],
                mode="markers",
                marker={"color": "red", "size": 14, "symbol": "x"},
                name="Anomaly",
                showlegend=False,
            )
        )

    fig.update_layout(
        margin={"l": 50, "r": 20, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
        xaxis_title="Time (s)",
        yaxis_title="σ from baseline",
    )

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})


def create_comparison_pitch_plot(df: pd.DataFrame) -> str:
    """Create pitch comparison across speakers with full utterance segments."""
    import plotly.graph_objects as go

    fig = go.Figure()

    # Color palette for speakers
    colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

    for i, speaker in enumerate(sorted(df["speaker"].unique())):
        speaker_df = df[df["speaker"] == speaker].sort_values("start")
        color = colors[i % len(colors)]

        # Create segment data
        x_vals, y_vals = [], []
        for _, row in speaker_df.iterrows():
            if pd.notna(row["pitch_norm"]):
                x_vals.extend([row["start"], row["end"], None])
                y_vals.extend([row["pitch_norm"], row["pitch_norm"], None])

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=speaker,
                line={"color": color, "width": 2},
                connectgaps=True,
            )
        )

    fig.update_layout(
        margin={"l": 50, "r": 20, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
        xaxis_title="Time (s)",
        yaxis_title="Pitch (σ)",
    )

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})


def create_comparison_loudness_plot(df: pd.DataFrame) -> str:
    """Create loudness comparison across speakers with full utterance segments."""
    import plotly.graph_objects as go

    fig = go.Figure()

    colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

    for i, speaker in enumerate(sorted(df["speaker"].unique())):
        speaker_df = df[df["speaker"] == speaker].sort_values("start")
        color = colors[i % len(colors)]

        x_vals, y_vals = [], []
        for _, row in speaker_df.iterrows():
            if pd.notna(row["loudness_norm"]):
                x_vals.extend([row["start"], row["end"], None])
                y_vals.extend([row["loudness_norm"], row["loudness_norm"], None])

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=speaker,
                line={"color": color, "width": 2},
                connectgaps=True,
            )
        )

    fig.update_layout(
        margin={"l": 50, "r": 20, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
        xaxis_title="Time (s)",
        yaxis_title="Loudness (σ)",
    )

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})


def create_comparison_wpm_plot(df: pd.DataFrame) -> str:
    """Create WPM comparison across speakers with full utterance segments."""
    import plotly.graph_objects as go

    fig = go.Figure()

    colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

    for i, speaker in enumerate(sorted(df["speaker"].unique())):
        speaker_df = df[df["speaker"] == speaker].sort_values("start")
        color = colors[i % len(colors)]

        x_vals, y_vals = [], []
        for _, row in speaker_df.iterrows():
            if pd.notna(row["speech_rate_wpm"]):
                x_vals.extend([row["start"], row["end"], None])
                y_vals.extend([row["speech_rate_wpm"], row["speech_rate_wpm"], None])

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name=speaker,
                line={"color": color, "width": 2},
                connectgaps=True,
            )
        )

    fig.update_layout(
        margin={"l": 50, "r": 20, "t": 10, "b": 40},
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(31,41,55,0.5)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
        },
        autosize=True,
        xaxis_title="Time (s)",
        yaxis_title="WPM",
    )

    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"responsive": True})


def generate_dashboard_old(df: pd.DataFrame, template_path: Path, output_path: Path) -> None:
    """Generate complete dashboard HTML by injecting plots into template."""
    speakers = sorted(df["speaker"].unique())

    if len(speakers) < 2:
        print(f"Warning: Expected 2 speakers, found {len(speakers)}")
        speakers = (speakers + ["SPEAKER_A", "SPEAKER_B"])[:2]

    s1, s2 = speakers[0], speakers[1]

    # Generate all plot fragments
    plots = {
        "s1-pitch": create_pitch_plot(df, s1),
        "s1-loudness": create_loudness_plot(df, s1),
        "s1-wpm": create_wpm_plot(df, s1),
        "s1-anomalies": create_anomalies_plot(df, s1),
        "s2-pitch": create_pitch_plot(df, s2),
        "s2-loudness": create_loudness_plot(df, s2),
        "s2-wpm": create_wpm_plot(df, s2),
        "s2-anomalies": create_anomalies_plot(df, s2),
        "comp-plot-1": create_comparison_pitch_plot(df),
        "comp-plot-2": create_comparison_loudness_plot(df),
        "comp-plot-3": create_comparison_wpm_plot(df),
    }

    # Load template
    with open(template_path) as f:
        html = f.read()

    # Inject plots into their target divs
    for plot_id, plot_html in plots.items():
        # Find the injection target div and replace its contents
        # Use a function to avoid regex escape issues with backslashes in plot_html
        pattern = rf'(<div[^>]*id="{plot_id}"[^>]*>)(.*?)(</div>)'

        def replacer(match, content=plot_html):
            return match.group(1) + content + match.group(3)

        html = re.sub(pattern, replacer, html, flags=re.DOTALL)

    # Update speaker tab names
    html = html.replace(">Speaker 1<", f">{s1}<")
    html = html.replace(">Speaker 2<", f">{s2}<")
    html = html.replace("Speaker 1 Metrics", f"{s1} Metrics")
    html = html.replace("Speaker 2 Metrics", f"{s2} Metrics")

    # Write output
    with open(output_path, "w") as f:
        f.write(html)

    print(f"Dashboard saved to: {output_path}")


def generate_dashboard(lld_df: pd.DataFrame, df: pd.DataFrame, roles: Dict[str, str], features: List[AcousticLLD]) -> str:
    # with open(template_path) as f:
    #     html = f.read()

    transcript_starts = df.groupby('speaker')['start'].min()
    f0_nz = lld_df[(lld_df['F0semitoneFrom27.5Hz_sma3nz'] != 0) & (lld_df['mean_time'] >= lld_df['speaker'].map(transcript_starts))]

    families = {}
    for f in features:
        if f['Family'] not in families:
            families[f['Family']] = []
        families[f['Family']].append(f['openSMILE Name'])

    html = ""
    # for family,feats_in_family in families.items():
    #     y_range = f0_nz[::20, feats_in_family].quantile([0.25,0.75])
    #     fig = px.scatter(f0_nz[::20], x='mean_time', y=feats_in_family, trendline='ewm', trendline_options=dict(halflife=250), opacity=0.2, template='plotly_dark'
    #         , facet_col='speaker', title=f"Audio Analysis // {family} Family")
    #     fig.update_traces(marker=dict(size=2), selector=dict(type='scatter'))
    #     # fig.add_hrect()
    #     html += fig.to_html(full_html=False, include_plotlyjs="cdn") + "\n"

    def transform_facet_label(label):
        text = label.text.split("=")[-1]
        if text in ['SPEAKER_A', 'SPEAKER_B']:
            return f"{roles[text]} ({text})"


    colors = px.colors.qualitative.Dark24
    for i,f in enumerate(features):
        y_range = f0_nz[f['openSMILE Name']].quantile([0.05,0.95])
        fig = px.scatter(f0_nz[::10], x='mean_time', y=f['openSMILE Name'], opacity=0.2, range_y=y_range.values.tolist(),
            # trendline='ewm', trendline_options=dict(halflife=25),
            trendline='ewm', trendline_options=dict(halflife=15),
            # trendline='rolling', trendline_options=dict(window=10, function='median'),
            # trendline='rolling', trendline_options=dict(window=25),
            # trendline='rolling', trendline_options=dict(window=50, function='median'),
            # trendline='rolling', trendline_options=dict(window=25, win_type="gaussian", function_args=dict(std=3)),
            # trendline='lowess', trendline_options=dict(frac=0.1),
            # trendline='ols', trendline_options=dict(),
            template='plotly_white', facet_col='speaker', height=500, title=f['Feature'], subtitle=f['Physical & Perceptual Meaning'], color_discrete_sequence=[colors[i]],
            labels={'mean_time': 'Elapsed Time (s)'}
        )
        # fig.update_traces(marker=dict(size=3), selector=dict(type='scatter'))
        fig.update_layout(showlegend=False)
        fig.for_each_annotation(lambda a: a.update(text=transform_facet_label(a)))
        # fig.add_hrect()
        html += fig.to_html(full_html=False, include_plotlyjs="cdn") + "\n"




    # colors = px.colors.qualitative.Dark24
    # f0_melted = f0_nz[::20].melt(id_vars=['mean_time', 'speaker'], value_vars=[f['openSMILE Name'] for f in features[:10]], var_name='feature', value_name='value' )
    # fig = px.scatter(f0_melted, x='mean_time', y='value', trendline='ewm', trendline_options=dict(halflife=250), opacity=0.2, 
    #     template='plotly_white', facet_col='speaker', facet_row='feature', height=2000, color_discrete_sequence=colors, color='feature')
    # # fig.update_traces(marker=dict(size=2), selector=dict(type='scatter'))
    # fig.update_layout(showlegend=False)
    # # fig.for_each_annotation(lambda a: a.update(text=""))
    # fig.for_each_annotation(lambda a: a.update(text="") if a.x > 0.9 else a)
    # num_rows = len(f0_melted['feature'].unique())
    # num_cols = 2
    # fig.update_xaxes(showticklabels=True)

    # fig.update_yaxes(matches=None)
    # for r in range(num_rows):
    #     # Determine the 'master' axis for this row (the first column's axis)
    #     # Plotly rows are 1-indexed from bottom to top
    #     row_idx = r + 1
    #     master_axis_id = f"y{(row_idx - 1) * num_cols + 1}"
    #     if master_axis_id == "y1": 
    #         master_axis_id = "y"
        
    #     # Force all columns in this row to match the master axis of this row
    #     fig.update_yaxes(title_text=features[-row_idx]['Feature'], matches=master_axis_id, row=row_idx)
    #     fig.update_yaxes(title_text='', col=2, row=row_idx)
    #     fig.layout[f'yaxis{master_axis_id[1:]}'].title.text = features[-row_idx]['Feature']
    #     import ipdb; ipdb.set_trace()
    #     # fig.update_layout(title=features[-row_idx]['Feature'], row=row_idx)
    #     # fig.update_layout(**{f'yaxis{r}_title': ''})
    # # fig.add_hrect()
    # html += fig.to_html(full_html=False, include_plotlyjs="cdn") + "\n"



    return html



def main(args):
    data_dir = Path(args.data_dir)
    template_path = Path(args.template)
    output_path = data_dir / (args.outfile_name or "dashboard.html")
    with open(args.acoustic_features) as f:
        features: List[AcousticLLD] = orjson.loads(f.read())

    # Load data
    df = pd.read_csv(data_dir / "utterances.csv")
    df = df[df.word_count >= 3]
    lld_df = pd.read_parquet(data_dir / "lld.parquet")

    with open(data_dir / "speaker_semantic_map.json") as f:
        roles = orjson.loads(f.read())

    speakers = df["speaker"].unique()
    print(f"Found {len(speakers)} speakers: {', '.join(speakers)}")

    html = generate_dashboard(lld_df, df, roles, features)
    with open(output_path, 'w') as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate speech analysis dashboard")
    parser.add_argument(
        "data_dir",
        type=str,
        help="Directory containing utterances.csv",
    )
    parser.add_argument(
        "-t", "--template",
        type=str,
        default="template.html",
        help="Path to HTML template file",
    )
    parser.add_argument(
        "-f", "--acoustic_features",
        type=str,
        default="acoustic_features.json",
        help="Path to acoustic_features JSON",
    )
    parser.add_argument(
        "-o", "--outfile_name",
        type=str,
        help="Path to HTML output file",
    )
    args = parser.parse_args()

    main(args)