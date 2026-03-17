import argparse
import pandas as pd
import numpy as np
import os
import glob
from pandas.errors import SettingWithCopyWarning
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis
import bisect

from sqlalchemy import over

import warnings
warnings.simplefilter(action='ignore', category=SettingWithCopyWarning)

# --- CONFIGURATION ---
DATA_ROOT = 'outputs'  # Where your call_id folders are
ACOUSTIC_COLS = [
	'F0semitoneFrom27.5Hz_sma3nz', 'Loudness_sma3', 'mfcc1_sma3',
	'mfcc2_sma3', 'logRelF0-H1-H2_sma3nz', 'alphaRatio_sma3',
	'hammarbergIndex_sma3', 'HNRdBACF_sma3nz', 'jitterLocal_sma3nz',
	'shimmerLocaldB_sma3nz', 'F1frequency_sma3nz', 'F2frequency_sma3nz',
	'F3frequency_sma3nz', 'slope0-500_sma3', 'spectralFlux_sma3'
]

def process_evaluationsmd():
	with open('../anomalies-gemini/evaluations.md') as f:
		evals = f.read().split('# ')
	for e in evals:
		if e.strip() == '':
			continue
		es = e.strip().split('\n', maxsplit=1)
		os.makedirs(f'{DATA_ROOT}/{es[0]}', exist_ok=True)
		gt_path = f'{DATA_ROOT}/{es[0]}/GT_eval.csv'
		if os.path.exists(gt_path):
			continue
		print(f'{es[0]} - {len(es[1].split('\n')) - 1} GT anomalies')
		with open(gt_path, 'w') as f:
			f.write(es[1])


# --- HELPER FUNCTIONS ---

def parse_timestamp(ts):
	"""
	Handles formats like '1:08' (minutes:seconds) or raw seconds.
	Returns float seconds.
	"""
	if isinstance(ts, (int, float)):
		return float(ts)
	if ':' in str(ts):
		parts = str(ts).strip().split(':')
		if len(parts) == 2:
			return int(parts[0]) * 60 + float(parts[1])
		elif len(parts) == 3: # H:M:S
			return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
	return float(ts)

def extract_features(segment_df):
	"""
	Turns a variable-length time series dataframe into a fixed-length feature vector.
	"""
	features = {}
	
	# If segment is too short (e.g., < 10 frames), skip or pad. 
	# Returning None filters it out later.
	if len(segment_df) < 10: 
		return None

	for col in ACOUSTIC_COLS:
		series = segment_df[col].values
		
		# 1. Distribution Stats
		features[f'{col}_mean'] = series.mean()
		features[f'{col}_std'] = series.std()
		features[f'{col}_p05'], features[f'{col}_p95'] = np.percentile(series, [5, 95])
		features[f'{col}_range'] = features[f'{col}_p95'] - features[f'{col}_p05']
		
		# 2. Shape/Morphology (Crucial for anomalies)
		features[f'{col}_skew'] = skew(series)
		features[f'{col}_kurtosis'] = kurtosis(series)
		
		# 3. Dynamics (Derivatives)
		# How fast is the feature changing? (e.g. rapid loudness shifts)
		velocity = np.diff(series)
		features[f'{col}_velocity_mean'] = np.abs(velocity).mean()
		features[f'{col}_velocity_std'] = velocity.std()
		
		# 4. Peak Analysis
		# We look for peaks that stand out from the local noise
		peaks, props = find_peaks(series, prominence=(series.std(), 5*series.std()))
		features[f'{col}_num_peaks'] = len(peaks)
		if len(peaks) > 0:
			features[f'{col}_avg_peak_prominence'] = props['prominences'].mean()
			top3_peak_idx = props['prominences'].argsort()[:-4:-1]
			widths_peak = (props['right_bases'] - props['left_bases'])[top3_peak_idx].tolist() + [None]*2
			prominences_peak = props['prominences'][top3_peak_idx].tolist() + [None]*2
			features[f'{col}_peak_prominence_1'] = prominences_peak[0]
			features[f'{col}_peak_width_1'] = widths_peak[0]
			features[f'{col}_peak_prominence_2'] = prominences_peak[1] or 0
			features[f'{col}_peak_width_2'] = widths_peak[1] or np.nan
			features[f'{col}_peak_prominence_3'] = prominences_peak[2] or 0
			features[f'{col}_peak_width_3'] = widths_peak[2] or np.nan
		else:
			features[f'{col}_avg_peak_prominence'] = 0.0
			features[f'{col}_peak_prominence_1'], features[f'{col}_peak_prominence_2'], features[f'{col}_peak_prominence_3'] = [0]*3
			features[f'{col}_peak_width_1'], features[f'{col}_peak_width_2'], features[f'{col}_peak_width_3'] = [np.nan]*3
		# import ipdb; ipdb.set_trace()

	return features

# --- MAIN LOGIC ---

def build_dataset(labels_csv: str):
	all_samples = []
	
	# Iterate over every call folder in outputs/
	# call_folders = [f.path for f in os.scandir(DATA_ROOT) if f.is_dir()]
	all_labels = pd.read_csv(labels_csv, index_col=0)
	
	# for folder in call_folders:
		# call_id = os.path.basename(folder)
		# utterance_path = os.path.join(folder, 'utterances.csv')
		# gt_path = os.path.join(folder, 'GT_eval.csv')
		# if not os.path.exists(utterance_path) or not os.path.exists(gt_path):
	for call_id, df_gt in all_labels.groupby('call_id'):
		call_id_clean = call_id.split('@')[0]
		
		utterance_path = os.path.join(DATA_ROOT, call_id_clean, 'utterances.csv')
		# print(utterance_path)
		
		if not os.path.exists(utterance_path):
			print(f"Skipping {call_id} - missing utterances.csv")
			continue
			
		df_utterances = pd.read_csv(utterance_path)
		# df_gt = pd.read_csv(gt_path, header=None, names=['Timestamp', 'Speaker ID', 'Emotion', 'Text'])

		lld = pd.read_parquet(f"{DATA_ROOT}/{call_id_clean}/lld.parquet")
		lld = lld[lld['F0semitoneFrom27.5Hz_sma3nz'] != 0]
		
		print(f"Processing {call_id}...")

		# Pre-process GT for faster lookup
		# We store GT segments as a list of (start, end, emotion) tuples
		gt_segments = []
		
		# ! replace timestamps with utterance timestamps
		# counted_column = df_utterances.columns.to_list().index('counted')
		df_utterances['counted'] = False
		for _, row in df_gt.iterrows():
			speaker_mask = df_utterances['speaker'] == row['speaker']
			df_utt_spk = df_utterances[speaker_mask]
			df_utt_spk['counted'] = False
			# df_utt: |----|   |-|    |----|   |---|    |----|  |--|
			# row   :   |----|                |---|       |------|    
			# the following should be true:
			# df_utt[start_utt].start <= row_start < row_end <= df_utt[end_utt].end
			start_utt = bisect.bisect_right(df_utt_spk['end'].values, row['start_time'])
			end_utt = bisect.bisect_right(df_utt_spk['start'].values, row['end_time'])

			if not (
				start_utt == len(df_utt_spk) and row['start_time'] > df_utt_spk['end'].max()
			) or not (
				end_utt == 0 and row['end_time'] < df_utt_spk['start'].min()
			):
				for i in range(start_utt, end_utt):
					indx = df_utt_spk.iloc[i].name
					overlap = min(df_utt_spk.loc[indx, 'end'], row['end_time']) - max(df_utt_spk.loc[indx, 'start'], row['start_time'])
					if overlap > 0.2*(row['end_time'] - row['start_time']):
						df_utt_spk.loc[indx, 'counted'] = True

			# import ipdb; ipdb.set_trace()
			# 2. Slice Raw Data
			# Using 'mean_time' as per your raw dataframe structure
			mask = (lld['mean_time'] >= row['start_time']) & \
				   (lld['mean_time'] <= row['end_time']) & \
				   (lld['speaker'] == row['speaker'])
			
			segment_data = lld[mask]
			
			# 3. Extract Features
			feats = extract_features(segment_data)
			
			if feats:
				# Add metadata
				feats['call_id'] = call_id
				feats['start'] = row['start_time']
				feats['end'] = row['end_time']
				feats['is_anomaly'] = True
				feats['emotion'] = row['emotion']
				
				all_samples.append(feats)
			df_utterances.loc[speaker_mask, 'counted'] = df_utt_spk['counted']

		# Process each utterance
		for _, utt in df_utterances.iterrows():
			# Assume utterances.csv has 'start', 'end', 'speaker' columns
			# You might need to adapt column names based on your actual utterances.csv
			if utt['counted']:
				continue
			u_start = parse_timestamp(utt['start'])
			u_end = parse_timestamp(utt['end'])
			u_speaker = utt['speaker']
			
			# 1. Determine Label (Overlap Check)
			is_anomaly = False
			emotion_label = 0
			
			# and the utterance ending right after u_end
			for gt in gt_segments:
				if abs(u_start - gt['start']) < 1.0 and abs(u_end - gt['end']) < 1.0:
					is_anomaly = True
					emotion_label = gt['emotion']
					break

			# if not is_anomaly:
			# 	# drop ~50%
			# 	if np.random.rand() > 0.5:
			# 		continue
			
			# 2. Slice Raw Data
			# Using 'mean_time' as per your raw dataframe structure
			mask = (lld['mean_time'] >= u_start) & \
				   (lld['mean_time'] <= u_end) & \
				   (lld['speaker'] == u_speaker)
			
			segment_data = lld[mask]
			
			# 3. Extract Features
			feats = extract_features(segment_data)
			
			if feats:
				# Add metadata
				feats['call_id'] = call_id
				feats['start'] = u_start
				feats['end'] = u_end
				feats['is_anomaly'] = is_anomaly
				feats['emotion'] = emotion_label
				
				all_samples.append(feats)

	# Convert to DataFrame
	final_df = pd.DataFrame(all_samples)
	num_pos = final_df['is_anomaly'].sum()
	# sample num_pos negative samples
	final_df = pd.concat([
		final_df[final_df['is_anomaly']], 
		final_df[~final_df['is_anomaly']].sample(n=num_pos, random_state=42)
	])

	return final_df

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('labels_csv', type=str, help='The CSV containing per-segment labels (db export format) from which dataset will be made.')
	args = parser.parse_args()

	# process_evaluationsmd()
	train_df = build_dataset(args.labels_csv)
	print(f"Dataset created with {len(train_df)} samples.")
	print(train_df['emotion'].value_counts())
	print(train_df['is_anomaly'].value_counts())
	import ptpython; ptpython.embed(globals(), locals())