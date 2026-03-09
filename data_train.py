import pandas as pd
import numpy as np
import os
import glob
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis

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
		features[f'{col}_mean'] = np.mean(series)
		features[f'{col}_std'] = np.std(series)
		features[f'{col}_p95'] = np.percentile(series, 95)
		features[f'{col}_p05'] = np.percentile(series, 5)
		features[f'{col}_range'] = features[f'{col}_p95'] - features[f'{col}_p05']
		
		# 2. Shape/Morphology (Crucial for anomalies)
		features[f'{col}_skew'] = skew(series)
		features[f'{col}_kurtosis'] = kurtosis(series)
		
		# 3. Dynamics (Derivatives)
		# How fast is the feature changing? (e.g. rapid loudness shifts)
		velocity = np.diff(series)
		features[f'{col}_velocity_mean'] = np.mean(np.abs(velocity))
		features[f'{col}_velocity_std'] = np.std(velocity)
		
		# 4. Peak Analysis
		# We look for peaks that stand out from the local noise
		peaks, props = find_peaks(series, prominence=np.std(series))
		features[f'{col}_num_peaks'] = len(peaks)
		if len(peaks) > 0:
			features[f'{col}_avg_peak_prominence'] = np.mean(props['prominences'])
		else:
			features[f'{col}_avg_peak_prominence'] = 0.0

	return features

# --- MAIN LOGIC ---

def build_dataset():
	all_samples = []
	
	# Iterate over every call folder in outputs/
	# call_folders = [f.path for f in os.scandir(DATA_ROOT) if f.is_dir()]
	all_labels = pd.read_csv('all_labels.csv', index_col=0)
	
	# for folder in call_folders:
		# call_id = os.path.basename(folder)
		# utterance_path = os.path.join(folder, 'utterances.csv')
		# gt_path = os.path.join(folder, 'GT_eval.csv')
		# if not os.path.exists(utterance_path) or not os.path.exists(gt_path):
	for call_id, df_gt in all_labels.groupby('call_id'):
		call_id_clean = call_id.split('@')[0]
		
		utterance_path = os.path.join(DATA_ROOT, call_id_clean, 'utterances.csv')
		print(utterance_path)
		
		if not os.path.exists(utterance_path):
			continue
			
		df_utterances = pd.read_csv(utterance_path)
		# df_gt = pd.read_csv(gt_path, header=None, names=['Timestamp', 'Speaker ID', 'Emotion', 'Text'])

		lld = pd.read_parquet(f"{DATA_ROOT}/{call_id_clean}/lld.parquet")
		lld = lld[lld['F0semitoneFrom27.5Hz_sma3nz'] != 0]
		
		print(f"Processing {call_id}...")

		# Pre-process GT for faster lookup
		# We store GT segments as a list of (start, end, emotion) tuples
		gt_segments = []
		# for _, row in df_gt.iterrows():
		# 	# Handle possible varied timestamp formats
		# 	try:
		# 		if '-' in str(row['Timestamp']):
		# 			s, e = row['Timestamp'].split('-')
		# 		else:
		# 			continue # Skip malformed
				
		# 		gt_segments.append({
		# 			'start': parse_timestamp(s),
		# 			'end': parse_timestamp(e),
		# 			'emotion': row['Emotion']
		# 		})
		# 	except Exception as e:
		# 		print(f"Error parsing GT timestamp for {call_id}: {e}")

		for _, row in df_gt.iterrows():
			gt_segments.append({
				'start': row['start_time'],
				'end': row['end_time'],
				'emotion': row['emotion']
			})

		# Process each utterance
		for _, utt in df_utterances.iterrows():
			# Assume utterances.csv has 'start', 'end', 'speaker' columns
			# You might need to adapt column names based on your actual utterances.csv
			u_start = parse_timestamp(utt['start'])
			u_end = parse_timestamp(utt['end'])
			u_speaker = utt['speaker']
			
			# 1. Determine Label (Overlap Check)
			is_anomaly = False
			emotion_label = 0
			
			for gt in gt_segments:
				# Check for significant overlap or near-exact match
				# Using a 0.5s tolerance to account for slight misalignment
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

# Run it
process_evaluationsmd()
train_df = build_dataset()
print(f"Dataset created with {len(train_df)} samples.")
print(train_df['emotion'].value_counts())
print(train_df['is_anomaly'].value_counts())
import ptpython; ptpython.embed(globals(), locals())