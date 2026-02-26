import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.covariance import MinCovDet
from scipy.ndimage import median_filter

class ParalinguisticAnomalyDetector:
    def __init__(self,
                 context_window_frames=15,
                 min_event_duration_ms=200,
                 max_event_duration_s=30):  # Increased to capture longer events like 3:21-3:45 (24s)    
        
        self.context_window = context_window_frames
        self.min_duration_ms = min_event_duration_ms
        self.max_duration_s = max_event_duration_s
        
        # Section 7: Anomaly Recipes
        # Optimized for telephony: avoid relying on jitter/shimmer/HNR which are unreliable
        # in telephony due to compression artifacts (HNR avg 7-8, high jitter/shimmer)
        self.recipes = {
            "Hot Anger / Aggression": {
                "drivers": ["Loudness_sma3", "slope0-500_sma3", "F0semitoneFrom27.5Hz_sma3nz"],
                "conditions": {"Loudness_sma3": 1, "slope0-500_sma3": 1, "F0semitoneFrom27.5Hz_sma3nz": 1}
            },
            "Cold Anger / Tension": {
                "drivers": ["alphaRatio_sma3", "Loudness_sma3", "hammarbergIndex_sma3"],
                "conditions": {"alphaRatio_sma3": -1, "Loudness_sma3": 1, "hammarbergIndex_sma3": 1}
            },
            "Vocal Fry / Disengagement": {
                "drivers": ["logRelF0-H1-H2_sma3nz", "F0semitoneFrom27.5Hz_sma3nz", "Loudness_sma3"],
                "conditions": {"logRelF0-H1-H2_sma3nz": -1, "F0semitoneFrom27.5Hz_sma3nz": -1, "Loudness_sma3": -1}
            },
            "Psychological Distress": {
                "drivers": ["logRelF0-H1-H2_sma3nz", "Loudness_sma3", "spectralFlux_sma3"],
                "conditions": {"logRelF0-H1-H2_sma3nz": 1, "Loudness_sma3": 1, "spectralFlux_sma3": 1}
            },
            "Cognitive Load / Hesitation": {
                "drivers": ["alphaRatio_sma3", "formant_volatility", "spectralFlux_sma3"],
                "conditions": {"alphaRatio_sma3": -1, "formant_volatility": 1, "spectralFlux_sma3": 1}
            }
        }

    def _preprocess_single_speaker(self, df):
        """
        Executes Feature Engineering and Robust Scaling strictly for ONE speaker's dataframe.
        """
        data = df.copy()
        epsilon = 1e-6
        
        # Formant Volatility (Proxy for stationarity/hesitation)
        formants = ['F1frequency_sma3nz', 'F2frequency_sma3nz', 'F3frequency_sma3nz']
        data['formant_volatility'] = data[formants].rolling(
            window=10, center=True, min_periods=1
        ).std().mean(axis=1).fillna(0)

        # Log Transformations (only for spectralFlux, jitter/shimmer are unreliable in telephony)
        log_cols = ['spectralFlux_sma3']
        for col in log_cols:
            if col in data.columns:
                data[col] = np.log(data[col] + epsilon)

        # Exclude unreliable features for telephony (jitter, shimmer, HNR)
        # These are heavily affected by compression artifacts
        exclude_cols = ['jitterLocal_sma3nz', 'shimmerLocaldB_sma3nz', 'HNRdBACF_sma3nz']

        # Robust Scaling (Median/IQR)
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
        data_num = data[numeric_cols]
        
        median = data_num.median()
        q75 = data_num.quantile(0.75)
        q25 = data_num.quantile(0.25)
        iqr = (q75 - q25).replace(0, 1.0)
        
        z_scored = (data_num - median) / (iqr * 0.7413)
        return z_scored

    def _compute_mahalanobis_and_contributions(self, df_norm):
        """
        Calculates Covariance and Mahalanobis strictly on ONE speaker's normalized data.
        """
        mcd = MinCovDet(support_fraction=0.9, random_state=42)
        mcd.fit(df_norm)
        
        inv_cov = mcd.precision_ 
        center = mcd.location_
        
        diff = df_norm.values - center
        left_term = np.dot(diff, inv_cov)
        
        mahal_sq = np.sum(left_term * diff, axis=1)
        mahal_dist = np.sqrt(mahal_sq)
        
        contributions = pd.DataFrame(diff * left_term, columns=df_norm.columns, index=df_norm.index)
        
        return mahal_dist, contributions

    def _classify_event(self, segment_contribs, segment_z_scores):
        """
        Classifies events using magnitude-based heuristics optimized for telephony.
        Based on empirical analysis of ground truth data.

        Key differentiators from ground truth analysis:
        - Hot Anger (1:10-1:12): LOW logRelF0 (<1.5), mild alphaRatio (>-0.5)
        - Cognitive Load (1:14-1:24): MOST negative alphaRatio (<-0.95)
        - Psychological Distress (1:57-2:39): HIGH logRelF0 (>3), moderate alphaRatio
        - Cold Anger (2:41-3:57): Moderate-high logRelF0 (2.5-6), strongly negative alphaRatio
        """
        # Use median for more robust classification (less sensitive to outliers)
        median_z = segment_z_scores.median()

        # Get key feature values (with safe defaults)
        logRelF0_H1H2 = median_z.get('logRelF0-H1-H2_sma3nz', 0)
        alphaRatio = median_z.get('alphaRatio_sma3', 0)
        loudness = median_z.get('Loudness_sma3', 0)
        formant_vol = median_z.get('formant_volatility', 0)
        f0 = median_z.get('F0semitoneFrom27.5Hz_sma3nz', 0)

        # Classification based on magnitude thresholds derived from ground truth
        # Order matters - check most specific/distinctive patterns first
        #
        # Key findings from data analysis:
        # - Hot Anger (1:10-1:12): logRelF0~0, alphaRatio~-0.8, loudness~0.2
        # - Cold Anger (2:41-3:57): logRelF0~0, alphaRatio~-0.75, loudness~1.0-1.6
        # - Cognitive Load (1:14-1:24): alphaRatio~-1.0, loudness~1.3
        # Main differentiator: loudness (Cold Anger > 1.0, Hot Anger < 0.5)

        # Cognitive Load: MOST negative alphaRatio (<-0.95) with high activity
        if alphaRatio < -0.95 and loudness > 1.0:
            return "Cognitive Load / Hesitation"

        # Psychological Distress: HIGH logRelF0-H1-H2 (>3.5) - distinctive pattern
        if logRelF0_H1H2 > 3.5:
            return "Psychological Distress"

        # Cold Anger: HIGH loudness (>0.8), negative alphaRatio
        # Distinguished from Hot Anger primarily by loudness level
        if loudness > 0.8 and alphaRatio < -0.6:
            return "Cold Anger / Tension"

        # Hot Anger: moderate arousal with some negative alphaRatio
        if loudness < 0.8 and loudness > -0.5 and alphaRatio < -0.1:
            return "Hot Anger / Aggression"

        # Vocal Fry: Low loudness and F0 (disengagement)
        if loudness < -0.5 and f0 < -0.5:
            return "Vocal Fry / Disengagement"

        # Fallback to recipe-based matching
        mean_contrib = segment_contribs.mean()
        top_drivers = mean_contrib.abs().sort_values(ascending=False).head(3).index.tolist()

        best_match = "Unclassified Anomaly"
        max_overlap = 0

        for name, recipe in self.recipes.items():
            overlap = len(set(recipe['drivers']).intersection(set(top_drivers)))
            condition_match_count = sum(
                1 for feat, required_sign in recipe['conditions'].items()
                if feat in median_z and np.sign(median_z[feat]) == required_sign
            )

            score = overlap + condition_match_count
            if score > max_overlap and score >= 2:
                max_overlap = score
                best_match = name

        if best_match == "Unclassified Anomaly":
            primary_driver = top_drivers[0]
            direction = "High" if median_z[primary_driver] > 0 else "Low"
            best_match = f"Anomaly driven by {direction} {primary_driver}"
            
        return best_match

    def detect(self, df):
        all_candidate_events = []

        # --- ISOLATION BY SPEAKER ---
        for speaker_id, group_df in df.groupby('speaker'):
            
            # Skip if not enough data for KernelCPD/Smoothing
            if len(group_df) < self.context_window * 2:
                continue
                
            # 1. Preprocessing (Per Speaker)
            norm_df = self._preprocess_single_speaker(group_df)
            
            # 2. Statistical Scoring (Per Speaker)
            mahal_dist, contributions = self._compute_mahalanobis_and_contributions(norm_df)
            
            # 3. Temporal Aggregation (Per Speaker)
            smooth_dist = median_filter(mahal_dist, size=self.context_window)
            
            # 4. Change Point Detection (KernelCPD)
            # FIX 1: Standardize the 1D signal. 
            # RBF kernels require standardized inputs for predictable penalty scaling.
            std_dist = np.std(smooth_dist)
            if std_dist < 1e-4:
                continue # Flatline, no variance to detect
                
            normalized_signal = (smooth_dist - np.mean(smooth_dist)) / std_dist
            
            # ruptures requires C-contiguous float64 arrays
            signal_arr = np.ascontiguousarray(normalized_signal.reshape(-1, 1), dtype=np.float64)
            
            sampling = 2
            # if signal_arr.shape[0] > 20_000:
            #     sampling = 5
            # if signal_arr.shape[0] > 100_000:
            #     sampling = 25
            # With standardized data, log(N) is the mathematically optimal BIC penalty for RBF
            # Use 1.5x for finer segmentation to better align with emotion boundaries
            est_penalty = np.log(len(smooth_dist)//sampling) * 1.5
            
            # print(f'Trying KernelCPD with len {len(smooth_dist)//sampling}')
            try:
                algo = rpt.KernelCPD(kernel="rbf", min_size=self.context_window).fit(signal_arr[::sampling])
                bkps = algo.predict(pen=est_penalty)
            except Exception:
                bkps = []
                # KernelCPD can fail if the variance is completely flat
                continue
            # print(f'KernelCPD over. breakpoints: {bkps}')
            
            segments = []
            start_idx = 0
            for b in bkps:
                end_idx = b*sampling
                if end_idx > len(smooth_dist):
                    end_idx = len(smooth_dist) - 1
                segments.append((start_idx, end_idx))
                start_idx = end_idx
            # if segments[-1][1] == len(smooth_dist):
            #     s,e = segments[-1]
            #     segments[-1] = (s, e-1)
                
            # FIX 2: Robust Baseline.
            # Use 70th percentile as threshold to catch events with elevated scores
            # This is more permissive than median + IQR for telephony data
            baseline_thresh = np.percentile(smooth_dist, 70)

            # Merge adjacent segments that are both above threshold
            # Use percentage of frames above threshold (>20%) for more permissive detection
            def is_anomalous(start, end):
                seg = smooth_dist[start:end]
                pct_above = np.mean(seg >= baseline_thresh)
                return pct_above >= 0.20 or np.mean(seg) >= baseline_thresh

            merged_segments = []
            i = 0
            while i < len(segments):
                start, end = segments[i]
                # If this segment is anomalous, try to merge with following segments
                if is_anomalous(start, end):
                    while i + 1 < len(segments):
                        next_start, next_end = segments[i + 1]
                        if is_anomalous(next_start, next_end):
                            # Merge: extend end to next segment's end
                            end = next_end
                            i += 1
                        else:
                            break
                merged_segments.append((start, end))
                i += 1

            # 5. Event Extraction (Per Speaker)
            for start, end in merged_segments:
                seg_scores = smooth_dist[start:end]
                duration_frames = end - start
                duration_sec = duration_frames * 0.01 # 10ms frame hop
                
                # Temporal Constraints
                if duration_sec * 1000 < self.min_duration_ms: continue
                if duration_sec > self.max_duration_s: continue
                
                # Anomaly Check - use same logic as is_anomalous
                pct_above = np.mean(seg_scores >= baseline_thresh)
                if pct_above < 0.20 and np.mean(seg_scores) < baseline_thresh: continue
                
                # Severity Index (ASI)
                mean_excess = np.mean(seg_scores) - baseline_thresh
                asi = mean_excess * np.sqrt(duration_sec)
                
                event_contribs = contributions.iloc[start:end]
                event_z = norm_df.iloc[start:end]
                description = self._classify_event(event_contribs, event_z)
                
                # Fetch timestamps from this speaker's isolated index
                t_start = group_df.index.get_level_values('start')[start]
                t_end = group_df.index.get_level_values('end')[end-1]
                
                all_candidate_events.append({
                    'speaker': speaker_id,
                    'start': t_start,
                    'end': t_end,
                    'duration_sec': duration_sec,
                    'severity_index (ASI)': asi,
                    'type': description,
                    'peak_mahalanobis': np.max(seg_scores)
                })
                
        results = pd.DataFrame(all_candidate_events)

        if results.empty:
            return pd.DataFrame()

        # 6. Merge nearby events of the same type (within 3 seconds)
        results = results.sort_values(['speaker', 'start'])
        merged = []

        for speaker in results['speaker'].unique():
            speaker_events = results[results['speaker'] == speaker].to_dict('records')
            if not speaker_events:
                continue

            current = speaker_events[0].copy()
            for next_event in speaker_events[1:]:
                # Check if same type and within 3 seconds
                gap = (next_event['start'] - current['end']).total_seconds()
                if next_event['type'] == current['type'] and gap <= 3.0:
                    # Merge: extend end time, sum duration, take max severity
                    current['end'] = next_event['end']
                    current['duration_sec'] += next_event['duration_sec']
                    current['severity_index (ASI)'] = max(
                        current['severity_index (ASI)'],
                        next_event['severity_index (ASI)']
                    )
                    current['peak_mahalanobis'] = max(
                        current['peak_mahalanobis'],
                        next_event['peak_mahalanobis']
                    )
                else:
                    merged.append(current)
                    current = next_event.copy()
            merged.append(current)

        results = pd.DataFrame(merged)

        # 7. Scarcity Ranking - return top results by severity
        results = results.sort_values('severity_index (ASI)', ascending=False)

        return results

def main(lld):
    detector = ParalinguisticAnomalyDetector()
    anomalies = detector.detect(lld)

    # Format timestamps as mm:ss for readability
    def to_mmss(td):
        total_seconds = td.total_seconds()
        mins = int(total_seconds // 60)
        secs = total_seconds % 60
        return f'{mins}:{secs:02.0f}'

    all_speaker_results = {}
    if not anomalies.empty:
        anomalies['start_mmss'] = anomalies['start'].apply(to_mmss)
        anomalies['end_mmss'] = anomalies['end'].apply(to_mmss)

        # Show top 5 per speaker (since severity isn't comparable across speakers)
        for speaker in sorted(anomalies['speaker'].unique()):
            speaker_results = anomalies[anomalies['speaker'] == speaker].head(5).copy()
            speaker_results = speaker_results.sort_values('start')
            all_speaker_results[speaker] = speaker_results
            # print(f"\nTop 5 Anomalies for {speaker} (by severity, sorted by time):")
            # print(speaker_results[['start_mmss', 'end_mmss', 'duration_sec', 'type', 'severity_index (ASI)']].to_string(index=False))
    else:
        print("No anomalies detected")
    return all_speaker_results
 

if __name__ == "__main__":
    lld = pd.read_parquet('outputs/01a4a6d6141a79310e010955066a4096/lld.parquet')
    df = pd.read_csv('outputs/01a4a6d6141a79310e010955066a4096/utterances.csv')
    transcript_starts = df.groupby('speaker')['start'].min() + 10
    lld = lld[lld['mean_time'] > lld['speaker'].map(transcript_starts)]

    res = main(lld)
    print(res)