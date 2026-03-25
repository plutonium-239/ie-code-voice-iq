import argparse
from time import perf_counter, strftime
import pandas as pd
import numpy as np
import os
import glob
from pandas.errors import SettingWithCopyWarning
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis
import bisect
import datasets
from sqlalchemy import over

import warnings

from audio_iq.netaudio import convert_buffer_to_waveform
warnings.simplefilter(action='ignore', category=SettingWithCopyWarning)

# --- CONFIGURATION ---
DATA_ROOT = 'outputs'  # Where your call_id folders are
ACOUSTIC_COLS = [
	'F0semitoneFrom27.5Hz_sma3nz', 'Loudness_sma3', 'mfcc1_sma3',
	'mfcc2_sma3', 'logRelF0-H1-H2_sma3nz', 'alphaRatio_sma3',
	'hammarbergIndex_sma3', 'HNRdBACF_sma3nz', 'jitterLocal_sma3nz',
	'shimmerLocaldB_sma3nz', 'F1frequency_sma3nz', 'F2frequency_sma3nz',
	'F3frequency_sma3nz', 'slope0-500_sma3', 'spectralFlux_sma3',
	'F3bandwidth_sma3nz', 'F2bandwidth_sma3nz', 'F2amplitudeLogRelF0_sma3nz', 
	'F1amplitudeLogRelF0_sma3nz', 'logRelF0-H1-A3_sma3nz', 'F3amplitudeLogRelF0_sma3nz',
	'mfcc3_sma3', 'F1bandwidth_sma3nz', 'slope500-1500_sma3', 'mfcc4_sma3',
]
class_map = {
	0: 'Neutral',
	1: 'Cognitive Load / Hesitation',
	2: 'Cold Anger / Tension',
	3: 'Hot Anger / Aggression',
	4: 'Psychological Distress',
	5: 'Vocal Fry / Disengagement',
}
speaker_channel_map = {'SPEAKER_A': 0, 'SPEAKER_B': 1}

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

def ts2si(ts: float, sr=16_000) -> int:
	"""Converts a float timestamp into a sample index using the given sample rate"""
	return int(ts*sr)

def extract_features(segment_df):
	"""
	Turns a variable-length time series dataframe into a fixed-length feature vector.
	"""
	features = {}
	
	# If segment is too short (e.g., < 10 frames), skip or pad. 
	# Returning None filters it out later.
	if len(segment_df) < 10: 
		return None

	

	return features

# --- MAIN LOGIC ---

def build_dataset(labels_csv: str):
	pos_samples, neg_samples = [], []
	
	all_labels = pd.read_csv(labels_csv, index_col=0)
	features = datasets.Features({
		'call_id': datasets.Value('string'),
		'start': datasets.Value('float'),
		'end': datasets.Value('float'),
		'emotion': datasets.ClassLabel(len(class_map), names=list(class_map.values())),
		'speaker': datasets.Value('string'),
		# the +1 after len(ACOUSTIC_COLS) is for `mean_time` column
		'lld': datasets.Array2D(shape=(None, len(ACOUSTIC_COLS) + 1), dtype='float32'),
		'audio': datasets.List(datasets.Value('float32')),
	})

	for call_id, df_gt in all_labels.groupby('call_id'):
		call_id_clean = call_id.split('@')[0]
		
		utterance_path = os.path.join(DATA_ROOT, call_id_clean, 'utterances.csv')
		# print(utterance_path)
		
		if not os.path.exists(utterance_path):
			print(f"Skipping {call_id} - missing utterances.csv")
			continue
			
		df_utterances = pd.read_csv(utterance_path)

		lld = pd.read_parquet(f"{DATA_ROOT}/{call_id_clean}/lld.parquet")
		# lld = lld[lld['F0semitoneFrom27.5Hz_sma3nz'] != 0]

		with open(f's3_bulk_data/{call_id}.wav', 'rb') as f:
			wv, _ = convert_buffer_to_waveform(f.read())
		
		print(f"Processing {call_id}...")
		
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
			mask = (lld['mean_time'] >= row['start_time']) & \
				   (lld['mean_time'] <= row['end_time']) & \
				   (lld['speaker'] == row['speaker'])
			
			segment_data = lld[mask]
			if len(segment_data) < 10:
				import ipdb; ipdb.set_trace()
			elif len(segment_data) < 100:
				row['start_time'] = min(row['start_time'] - 0.5, df_gt['start_time'][df_gt['speaker'] == row['speaker']].min())
				row['end_time'] = max(row['end_time'] + 0.5, df_gt['end_time'][df_gt['speaker'] == row['speaker']].max())
				mask = (lld['mean_time'] >= row['start_time']) & \
					   (lld['mean_time'] <= row['end_time']) & \
					   (lld['speaker'] == row['speaker'])
				segment_data = lld[mask]

			feats = {
				'call_id': call_id,
				'start': row['start_time'],
				'end': row['end_time'],
				'emotion': row['emotion'],
				'speaker': row['speaker'],
				'lld': segment_data.drop(columns=['speaker']).values,
				'audio': wv[speaker_channel_map[row['speaker']], ts2si(row['start_time']) : ts2si(row['end_time'])],
			}

			pos_samples.append(feats)
			df_utterances.loc[speaker_mask, 'counted'] = df_utt_spk['counted']

		for _, utt in df_utterances.iterrows():
			if utt['counted']:
				continue
			u_start = parse_timestamp(utt['start'])
			u_end = parse_timestamp(utt['end'])
			u_speaker : str = utt['speaker']
				
			mask = (lld['mean_time'] >= u_start) & \
				   (lld['mean_time'] <= u_end) & \
				   (lld['speaker'] == u_speaker)
			
			segment_data = lld[mask]
			if len(segment_data) < 100:
				continue
			
			feats = {
				'call_id': call_id,
				'start': u_start,
				'end': u_end,
				'emotion': 0,
				'speaker': u_speaker,
				'lld': segment_data.drop(columns=['speaker']).values,
				'audio': wv[speaker_channel_map[u_speaker], ts2si(u_start) : ts2si(u_end)],
			}
			
			neg_samples.append(feats)

	# Convert to DataFrame
	# final_df = pd.DataFrame(all_samples)
	# final_df['is_anomaly'] = final_df['emotion'] != 0
	# num_pos = final_df['is_anomaly'].sum()
	# # sample num_pos negative samples
	# final_df = pd.concat([
	# 	final_df[final_df['is_anomaly']], 
	# 	final_df[~final_df['is_anomaly']].sample(n=num_pos, random_state=42)
	# ])
	
	
	start = perf_counter()
	# ds = datasets.Dataset.from_list(all_samples, features=features)
	# ds = ds.add_column('is_anomaly', np.stack(ds['emotion']) != 0)
	# pos_ds = ds.filter(lambda x: x['is_anomaly'], batched=True, num_proc=4)
	# neg_ds = ds.filter(lambda x:  x['is_anomaly'], num_proc=4)
	# num_pos = len(pos_ds)
	# sampled_neg_ds = neg_ds.shuffle(seed=42).select(range(num_pos))
	# balanced_ds = datasets.concatenate_datasets([pos_ds, sampled_neg_ds])
	# # balanced_ds = balanced_ds.shuffle(seed=42)
	# balanced_ds = balanced_ds.with_format('torch')

	num_pos = len(pos_samples)
	rng = np.random.default_rng(seed=42)
	shuffled_negidx = rng.permutation(len(neg_samples))[:num_pos]
	# index python list neg_samples with shuffled_negidx
	neg_samples_select = [neg_samples[i] for i in shuffled_negidx]
	ds = datasets.Dataset.from_list(pos_samples + neg_samples_select, features=features)
	ds = ds.add_column('is_anomaly', np.stack(ds['emotion']) != 0)
	end = perf_counter()
	print(f"Dataset creation and balancing took {end - start:.2f} seconds.")

	return ds

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('labels_csv', type=str, help='The CSV containing per-segment labels (db export format) from which dataset will be made.')
	args = parser.parse_args()

	# process_evaluationsmd()
	train_df = build_dataset(args.labels_csv)
	print(f"Dataset created with {len(train_df)} samples.")
	train_df.save_to_disk(f"dataset/{strftime('%d%b%yT%H%M')}")
	# print(train_df['emotion'].value_counts())
	# print(train_df['is_anomaly'].value_counts())
	import ptpython; ptpython.embed(globals(), locals())
